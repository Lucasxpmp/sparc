#include "../../include/ParticlesGPU.h"

__global__ void update_positions_kernel(int N, double dt, double qom,
                                        double* __restrict__ x,
                                        double* __restrict__ y,
                                        double* __restrict__ z,
                                        double* __restrict__ vx,
                                        double* __restrict__ vy,
                                        double* __restrict__ vz,
                                        const double* __restrict__ Er) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // compute r -> new velocity -> new positions (Euler)
    if (i < N) {
        double r = sqrt(x[i] * x[i] + y[i] * y[i] + z[i] * z[i]);
        if (r > 1e-15) { // guard for 0/0 if particle at the origin
            double inv_r = 1.0 / r;
            double accel = qom * Er[i];
            vx[i] += dt * accel * x[i] * inv_r; // here x * inv_r is meant to be the unit radial vector
            vy[i] += dt * accel * y[i] * inv_r;
            vz[i] += dt * accel * z[i] * inv_r;
        }
        x[i] += dt * vx[i];
        y[i] += dt * vy[i];
        z[i] += dt * vz[i];
    }
}

void updatePositionsCUDA(ParticlesGPU& ps, double dt) {
    double qom = 1.0 / ps.iqom;
    int threads = 256;
    int blocks = (ps.n_particles + threads - 1) / threads;

    update_positions_kernel<<<blocks, threads>>>(
        ps.n_particles, dt, qom,
        thrust::raw_pointer_cast(ps.x.data()),
        thrust::raw_pointer_cast(ps.y.data()),
        thrust::raw_pointer_cast(ps.z.data()),
        thrust::raw_pointer_cast(ps.vx.data()),
        thrust::raw_pointer_cast(ps.vy.data()),
        thrust::raw_pointer_cast(ps.vz.data()),
        thrust::raw_pointer_cast(ps.Er.data())
    );
}
