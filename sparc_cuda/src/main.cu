#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <sys/stat.h>

#include "../include/ParticlesGPU.h"
#include "../include/performance.h"
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/reduce.h>

int SAVE_INTERVAL = 100;

struct SpeciesInfo {
    std::string name;
    double iqom;
};

// input parsing
bool parseInput(const std::string& filename,
                long long& N, double& R, double& dt, double& tend,
                std::vector<SpeciesInfo>& species_list) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open input file " << filename << std::endl;
        return false;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;

        size_t start = line.find_first_not_of(" \t");
        if (start == std::string::npos) continue;
        std::string trimmed = line.substr(start);

        if (trimmed.substr(0, 2) == "N " || trimmed.substr(0, 2) == "N=") {
            size_t pos = line.find("=");
            if (pos != std::string::npos) N = std::stoll(line.substr(pos + 1));
        }
        else if (trimmed.substr(0, 2) == "R " || trimmed.substr(0, 2) == "R=") {
            size_t pos = line.find("=");
            if (pos != std::string::npos) R = std::stod(line.substr(pos + 1));
        }
        else if (trimmed.substr(0, 3) == "dt " || trimmed.substr(0, 3) == "dt=") {
            size_t pos = line.find("=");
            if (pos != std::string::npos) dt = std::stod(line.substr(pos + 1));
        }
        else if (trimmed.substr(0, 5) == "tend " || trimmed.substr(0, 5) == "tend=") {
            size_t pos = line.find("=");
            if (pos != std::string::npos) tend = std::stod(line.substr(pos + 1));
        }
        else if (trimmed.substr(0, 13) == "SAVE_INTERVAL") {
            size_t pos = line.find("=");
            if (pos != std::string::npos) SAVE_INTERVAL = std::stoi(line.substr(pos + 1));
        }
        else if (trimmed.substr(0, 7) == "species") {
            std::istringstream iss(line);
            std::string kw, name;
            double iqom_val;
            if (iss >> kw >> name >> iqom_val) {
                species_list.push_back({name, iqom_val});
            }
        }
    }
    file.close();

    if (N <= 0 || R <= 0 || dt <= 0 || tend <= 0 || species_list.empty()) {
        std::cerr << "Error: Invalid or missing parameters in input file." << std::endl;
        return false;
    }
    return true;
}

// helper function for simple random double [0,1) ---
double randDouble() {
    return (double)rand() / RAND_MAX;
}

// intialize particles (rejection sampling)
void initParticlesHost(long long N, double R, double charge_per_particle,
                       thrust::host_vector<double>& h_x,
                       thrust::host_vector<double>& h_y,
                       thrust::host_vector<double>& h_z,
                       thrust::host_vector<double>& h_q) {
    h_x.resize(N);
    h_y.resize(N);
    h_z.resize(N);
    h_q.resize(N);

    long long placed = 0;
    while (placed < N) {
        double x = -R + 2.0 * R * randDouble();
        double y = -R + 2.0 * R * randDouble();
        double z = -R + 2.0 * R * randDouble();
        double r2 = x * x + y * y + z * z;

        if (r2 <= R * R) {
            h_x[placed] = x;
            h_y[placed] = y;
            h_z[placed] = z;
            h_q[placed] = charge_per_particle;
            placed++;
        }
    }
}

// helper to get max r² from GPU (similar to MPI)
double getMaxRadiusSquaredCUDA(ParticlesGPU& ps) {
    return thrust::reduce(ps.r2.begin(), ps.r2.end(), 0.0, thrust::maximum<double>());
}

// helpter to save simulation data to a CSV file
void saveSpeciesDataCUDA(const std::string& filename, double time, double energy,
                          ParticlesGPU& ps, double max_r2,
                          double elapsed_time, long long N, int num_species, int current_step) {
    long long N_local = (long long)ps.x.size();

    std::ofstream file;
    if (time == 0.0) {
        file.open(filename);
        file << "Time(s),   Energy,   MaxR2,  NumParticles,  TotalExecutionTime(s),   Throughput(GFLOPS),  MemoryBandwidth(GB/s)\n";
    } else {
        file.open(filename, std::ios::app);
    }

    if (file.is_open()) {
        // same values as performance.cu
        double gflops = 0.0;
        double bandwidth = 0.0;
        if (elapsed_time > 0.0 && current_step > 0) {
            gflops = (53.0 * N * num_species * current_step) / (elapsed_time * 1e9);
            bandwidth = (492.0 * N * num_species * 4 * current_step) / (elapsed_time * 1e9);
        }

        file << std::fixed << std::setprecision(6) << time << ", "
             << std::scientific << energy << ", "
             << std::scientific << max_r2 << ", "
             << N_local << ", "
             << std::fixed << std::setprecision(6) << elapsed_time << ","
             << std::fixed << std::setprecision(3) << gflops << ","
             << std::fixed << std::setprecision(6) << bandwidth << "\n";
        file.close();
    }
}

// ============================================================
// MAIN
// ============================================================
int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <input_file> [-p] [-s] [-n]\n";
        std::cout << "Options:\n";
        std::cout << "  -p  Save particle positions to binary files\n";
        std::cout << "  -s  Save simulation data to CSV files\n";
        std::cout << "  -n  Do not save any data\n";
        return 1;
    }

    // Parse save flags
    bool save_positions = false;
    bool save_sim_data = true;
    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-p") save_positions = true;
        else if (arg == "-s") save_sim_data = true;
        else if (arg == "-n") save_sim_data = false;
    }

    // Create output directory
    mkdir("output", 0777);

    long long N = 0;
    double R = 0, dt = 0, tend = 0;
    std::vector<SpeciesInfo> species_list;
    if (!parseInput(argv[1], N, R, dt, tend, species_list)) {
        return 1;
    }

    int num_species = (int)species_list.size();
    int Nt = (int)ceil(tend / dt);
    double Q = (4.0 / 3.0) * 3.14159265358979323846 * R * R * R;

    std::cout << "=== SPARC CUDA Implementation ===" << std::endl;
    std::cout << "Particles per species: " << N << std::endl;
    std::cout << "Time steps:            " << Nt << std::endl;
    std::cout << "dt = " << dt << ", R = " << R << ", tend = " << tend << std::endl;
    std::cout << "=================================" << std::endl;


    // seed for reproducibility during validation against serial
    srand(10);

    // output files for each species
    std::vector<std::string> output_files(num_species);
    for (int i = 0; i < num_species; i++) {
        output_files[i] = "output/simulation_output_" + species_list[i].name + ".txt";
    }

    std::vector<ParticlesGPU*> gpu_systems(num_species);
    std::vector<double> initial_energies(num_species, 0.0);
    double total_initial_energy = 0.0;

    for (int s = 0; s < num_species; s++) {
        gpu_systems[s] = new ParticlesGPU(N, species_list[s].name, species_list[s].iqom);

        double charge_per_particle = Q / N;
        thrust::host_vector<double> h_x, h_y, h_z, h_q;
        initParticlesHost(N, R, charge_per_particle, h_x, h_y, h_z, h_q);

        thrust::copy(h_x.begin(), h_x.end(), gpu_systems[s]->x.begin());
        thrust::copy(h_y.begin(), h_y.end(), gpu_systems[s]->y.begin());
        thrust::copy(h_z.begin(), h_z.end(), gpu_systems[s]->z.begin());
        thrust::copy(h_q.begin(), h_q.end(), gpu_systems[s]->q.begin());

        sortParticlesCUDA(*gpu_systems[s]);
        updateElectricFieldCUDA(*gpu_systems[s]);

        initial_energies[s] = computeEnergyCUDA(*gpu_systems[s]);
        total_initial_energy += initial_energies[s];

        // saves initial data
        if (save_sim_data) {
            double max_r2 = getMaxRadiusSquaredCUDA(*gpu_systems[s]);
            saveSpeciesDataCUDA(output_files[s], 0.0, initial_energies[s],
                                *gpu_systems[s], max_r2, 0.0, N, num_species, 0);
        }
    }

    // initial r^2
    double max_r2_global = 0.0;
    for (int s = 0; s < num_species; s++) {
        double mr2 = getMaxRadiusSquaredCUDA(*gpu_systems[s]);
        if (mr2 > max_r2_global) max_r2_global = mr2;
    }

    std::cout << "\nInitial Maximum r^2 value: " << std::scientific << max_r2_global << std::endl;
    std::cout << "Initial energy: " << std::scientific << total_initial_energy << std::endl;

    // Main loop
    //  r  sort -> E-field -> update positions -> energy check

    auto start_wall = std::chrono::high_resolution_clock::now();

    for (int it = 0; it < Nt; it++) {
        double total_current_energy = 0.0;
        for (int s = 0; s < num_species; s++) {
            ParticlesGPU& ps = *gpu_systems[s];

            sortParticlesCUDA(ps);
            updateElectricFieldCUDA(ps);
            updatePositionsCUDA(ps, dt);

            // save positions if -p flag is set
            if (save_positions && it % SAVE_INTERVAL == 0) {
                std::string pos_filename = "output/positions_" + species_list[s].name
                                          + "_step_" + std::to_string(it) + ".bin";
                saveParticlePositionsCUDA(pos_filename, ps, it);
            }

            // energy check
            if (it % SAVE_INTERVAL == 0) {
                sortParticlesCUDA(ps);
                updateElectricFieldCUDA(ps);

                double energy = computeEnergyCUDA(ps);
                total_current_energy += energy;

                // save simulation data if -s flag is set
                if (save_sim_data) {
                    double max_r2 = getMaxRadiusSquaredCUDA(ps);
                    double elapsed = std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - start_wall).count();
                    saveSpeciesDataCUDA(output_files[s], it * dt, energy, ps, max_r2,
                                        elapsed, N, num_species, it);
                }
            }
        }
        if (it % SAVE_INTERVAL == 0) {
            double energy_error = std::abs(total_current_energy - total_initial_energy)
                                / total_initial_energy * 100.0;
            std::cout << "Step " << std::setw(6) << it
                      << " | Time " << std::fixed << std::setprecision(4) << it * dt
                      << " | Energy error: " << std::fixed << std::setprecision(6)
                      << energy_error << " %" << std::endl;
        }
    }

    auto end_wall = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(end_wall - start_wall).count();

    PerformanceMetricsSummary perf = calculatePerformanceMetrics(Nt, N, num_species, total_time);
    printPerformanceSummary(perf);

    for (int s = 0; s < num_species; s++) {
        delete gpu_systems[s];
    }

    return 0;
}
