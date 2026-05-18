#ifndef PARTICLES_GPU_H
#define PARTICLES_GPU_H

#include <string>
#include <thrust/device_vector.h>


// All arrays live in GPU memory via thrust::device_vector.
// Used DOUBLE precision to match the serial and MPI implementations.
// Float caused ~27% energy drift over 1000 steps due to accumulated rounding errors
// in the Coulomb force calculation, so we swtich to
// double precision which matches the MPI reference (0.02% drift).


class ParticlesGPU {
public:
    // Species identity (stays on host)
    const std::string name;
    const int n_particles;
    const double iqom;  // inverse of charge-over-mass ratio (m/q)

    // Particle data (double)
    thrust::device_vector<double> x;
    thrust::device_vector<double> y;
    thrust::device_vector<double> z;
    thrust::device_vector<double> vx;
    thrust::device_vector<double> vy;
    thrust::device_vector<double> vz;
    thrust::device_vector<double> q;    // charges
    thrust::device_vector<double> Er;   // radial electric field magnitude

    // Working arrays (computed each step, kept on GPU, avoids allotcation/deallocation) ---
    thrust::device_vector<double> r2;
    thrust::device_vector<double> q_enc; // enclosed charge

    // Constructor (allocates all device-resident particle buffers)
    ParticlesGPU(int n, const std::string& species_name, double inv_qom);

    void computeR2();
};

// Other function declarations

//Sort particles by r^2 (outwards from center)
void sortParticlesCUDA(ParticlesGPU& ps);
//Compute radial E-field
void updateElectricFieldCUDA(ParticlesGPU& ps);
// Advance velocities; positions
void updatePositionsCUDA(ParticlesGPU& ps, double dt);
//Total energy (kinetic + potential)
double computeEnergyCUDA(const ParticlesGPU& ps);
// Save stuff
void saveParticlePositionsCUDA(const std::string& filename, ParticlesGPU& ps, int step);


#endif
