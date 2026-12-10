#pragma once
#include <cstddef>
#include <string>
#include <vector>

// input parsing, initilisation and uotput writers. Double precision and host only
namespace sparc {

struct SpeciesInfo {
    std::string name;
    double iqom;
};

struct InputParams {
    long long N = 0;
    double R = 0, dt = 0, tend = 0;
    int save_interval = 100;
    std::vector<SpeciesInfo> species;
};

// Returns false (message on stderr) on unreadable file/ invalid values.
bool parse_input(const std::string& filename, InputParams& out);

// should be called  once before the first species, then all species share it
void seed_rng(unsigned seed = 10);

// uniform filling of sphere of radius R
long long init_particles_slice(long long N, double R, double charge, int rank, int size,
                               std::vector<double>& x, std::vector<double>& y,
                               std::vector<double>& z, std::vector<double>& q);

// fresh truncates the file and writes the header, else appends to it
void write_csv_row(const std::string& file, double time, double energy,
                   double max_r2, long long n_particles, double elapsed,
                   double gflops, double bandwidth, bool fresh);

// [int step][int N][double x[N]][double y[N]][double z[N]]
void write_positions(const std::string& file, int step, long long N,
                     const double* x, const double* y, const double* z);

// [int step][int N][double v[N]]
void write_values(const std::string& file, int step, long long N, const double* v);

}
