#include "../../include/ParticlesGPU.h"
#include <thrust/transform_reduce.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <thrust/functional.h>

// Set USE_FAST_ENERGY to switch between:
//   0 = O(N²) exact pairwise   (matches serial, slow)
//   1 = O(N)  shell model approx (fast, matches MPI fast mode)
// Toggle via CMake: cmake .. -DUSE_FAST_ENERGY=0 && make

#ifndef USE_FAST_ENERGY
#define USE_FAST_ENERGY 1  // Default: O(N)
#endif

struct KineticEnergyFunctor {
    double iqom;
    KineticEnergyFunctor(double _iqom) : iqom(_iqom) {}

    __host__ __device__
    double operator()(const thrust::tuple<double, double, double, double>& t) const {
        double q  = thrust::get<0>(t);
        double vx = thrust::get<1>(t);
        double vy = thrust::get<2>(t);
        double vz = thrust::get<3>(t);

        double v2 = vx * vx + vy * vy + vz * vz;
        return 0.5 * fabs(iqom * q) * v2;
    }
};

double computeKineticEnergyCUDA(const ParticlesGPU& ps) {
    auto begin = thrust::make_zip_iterator(thrust::make_tuple(
        ps.q.begin(), ps.vx.begin(), ps.vy.begin(), ps.vz.begin()
    ));

    return thrust::transform_reduce(begin,
        begin + ps.n_particles,
        KineticEnergyFunctor(ps.iqom),
        0.0,
        thrust::plus<double>()
    );
}

#if USE_FAST_ENERGY

struct ShellEnergyFunctor {
    double iqom;
    ShellEnergyFunctor(double _iqom) : iqom(_iqom) {}

    __host__ __device__
    double operator()(const thrust::tuple<double, double, double, double, double, double, double>& t) const {
        double q     = thrust::get<0>(t);
        double vx    = thrust::get<1>(t);
        double vy    = thrust::get<2>(t);
        double vz    = thrust::get<3>(t);
        double q_enc = thrust::get<4>(t);
        double r2    = thrust::get<5>(t);
        double qi    = thrust::get<6>(t);

        double ke = 0.5 * fabs(iqom * q) * (vx*vx + vy*vy + vz*vz);

        double r = sqrt(r2);
        double pe = 0.0;
        if (r > 1e-15) {
            double q_inner = q_enc - qi;
            pe = q * q_inner / r; // pot. energy (shell)
        }

        return ke + pe;
    }
};

double computeEnergyCUDA(const ParticlesGPU& ps) {
    auto begin = thrust::make_zip_iterator(thrust::make_tuple(
        ps.q.begin(), ps.vx.begin(), ps.vy.begin(), ps.vz.begin(),
        ps.q_enc.begin(), ps.r2.begin(), ps.q.begin()
    ));

    return thrust::transform_reduce(begin,
        begin + ps.n_particles,
        ShellEnergyFunctor(ps.iqom),
        0.0,
        thrust::plus<double>()
    );
}

#else // USE_FAST_ENERGY == 0 → O(N²) exact pairwise for potential energy
      //  Each thread handles one particle i, loops over all j.

__global__ void computePairwisePEKernel(
    const double* __restrict__ x,
    const double* __restrict__ y,
    const double* __restrict__ z,
    const double* __restrict__ q,
    double* __restrict__ pe_partial,
    int N) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
    double pe_i = 0.0;

    for (int j = 0; j < N; j++) {
        if (i != j) {
            double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            double rij = sqrt(dx * dx + dy * dy + dz * dz);
            if (rij > 1e-15) {
                pe_i += qi * q[j] / rij;
            }
        }
    }

    // Factor 0.5 to account for double counting
    pe_partial[i] = 0.5 * pe_i;
}


double computeEnergyCUDA(const ParticlesGPU& ps) {
    int N = ps.n_particles;

    double ke = computeKineticEnergyCUDA(ps);
    thrust::device_vector<double> pe_partial(N); // pairwise (O(N²) PE)

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;

    computePairwisePEKernel<<<numBlocks, blockSize>>>(
        thrust::raw_pointer_cast(ps.x.data()),
        thrust::raw_pointer_cast(ps.y.data()),
        thrust::raw_pointer_cast(ps.z.data()),
        thrust::raw_pointer_cast(ps.q.data()),
        thrust::raw_pointer_cast(pe_partial.data()),
        N
    );

    double pe = thrust::reduce(pe_partial.begin(), pe_partial.end(), 0.0, thrust::plus<double>());
    return ke + pe;
}

#endif // USE_FAST_ENERGY
