#include "../../include/ParticlesGPU.h"
#include <thrust/transform.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

// Constructor
// Equivalent to: ParticleSystem::ParticleSystem() in serial
ParticlesGPU::ParticlesGPU(int n, const std::string& species_name, double inv_qom)
    : n_particles(n),  name(species_name),  iqom(inv_qom),
      x(n), y(n), z(n),
      vx(n, 0.0), vy(n, 0.0), vz(n, 0.0),
      q(n), Er(n), r2(n), q_enc(n) {}

struct R2Functor {
    __host__ __device__
    double operator()(const thrust::tuple<double, double, double>& pos) const {
        double px = thrust::get<0>(pos);
        double py = thrust::get<1>(pos);
        double pz = thrust::get<2>(pos);
        return px * px + py * py + pz * pz;
    }
};

// Zip iter. lets the functor access the three x,y.z arrays as a single array of 3-tupels
void ParticlesGPU::computeR2() {
    auto begin = thrust::make_zip_iterator(
        thrust::make_tuple(x.begin(), y.begin(), z.begin())
    );
    thrust::transform(begin, begin + n_particles, r2.begin(), R2Functor());
}
