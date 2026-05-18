#include "../../include/ParticlesGPU.h"
#include <thrust/scan.h>

__global__ void electric_field_kernel(const double* __restrict__ q_enc,
                                      const double* __restrict__ r2,
                                      double* __restrict__ Er, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        double radius_sq = r2[i];
        // Er=0 when particle is at center to prevent problems
        if (radius_sq > 1e-30) {
            Er[i] = q_enc[i] / radius_sq;
        } else {
            Er[i] = 0.0;
        }
    }
}

void updateElectricFieldCUDA(ParticlesGPU& ps) {

    // since r^2 is already populated inclusive_scan computes the enclosed charge up to i
    thrust::inclusive_scan(ps.q.begin(), ps.q.end(), ps.q_enc.begin());

    // now we compute Er = Q_enclosed / r² (element-wise kernel)
    int threads = 256;
    int blocks = (ps.n_particles + threads - 1) / threads;

    electric_field_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(ps.q_enc.data()),
        thrust::raw_pointer_cast(ps.r2.data()),
        thrust::raw_pointer_cast(ps.Er.data()),
        ps.n_particles
    );
}
