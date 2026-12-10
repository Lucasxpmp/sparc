#include "sparc/io.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace sparc {

namespace {

std::string clean(std::string s) {
    s = s.substr(0, s.find('#'));
    const char* ws = " \t\r\n";
    const auto b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

double rand01() { return static_cast<double>(std::rand()) / RAND_MAX; }

}


bool parse_input(const std::string& filename, InputParams& p) {
    std::ifstream f(filename);
    if (!f) {
        std::cerr << "Error: cannot open input file " << filename << "\n";
        return false;
    }
    std::string raw;
    while (std::getline(f, raw)) {
        const std::string line = clean(raw);
        if (line.empty()) continue;
        try {
            if (line.rfind("species", 0) == 0) {
                std::istringstream iss(line);
                std::string kw, name;
                double iqom;
                if (iss >> kw >> name >> iqom) p.species.push_back({name, iqom});
                else throw std::invalid_argument("bad species line");
                continue;
            }
            const auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = clean(line.substr(0, eq));
            const std::string val = clean(line.substr(eq + 1));
            if      (key == "N")             p.N = std::stoll(val);
            else if (key == "R")             p.R = std::stod(val);
            else if (key == "dt")            p.dt = std::stod(val);
            else if (key == "tend")          p.tend = std::stod(val);
            else if (key == "SAVE_INTERVAL") p.save_interval = std::stoi(val);

        } catch (const std::exception&) {
            std::cerr << "Error: cannot parse line: " << raw << "\n";
            return false;
        }
    }
    if (p.N <= 0 || p.R <= 0 || p.dt <= 0 || p.tend <= 0 ||
        p.save_interval <= 0 || p.species.empty()) {
        std::cerr << "Error: invalid or missing parameters in " << filename << "\n";
        return false;
    }
    return true;
}

void seed_rng(unsigned seed) { std::srand(seed); }

long long init_particles_slice(long long N, double R, double charge, int rank, int size,
                               std::vector<double>& x, std::vector<double>& y,
                               std::vector<double>& z, std::vector<double>& q) {
    const long long lo = N * rank / size, hi = N * (rank + 1) / size;
    x.resize(hi - lo); y.resize(hi - lo); z.resize(hi - lo); q.resize(hi - lo);
    long long placed = 0;
    while (placed < N) {
        const double px = -R + 2.0 * R * rand01();
        const double py = -R + 2.0 * R * rand01();
        const double pz = -R + 2.0 * R * rand01();
        if (px * px + py * py + pz * pz <= R * R) {
            if (placed >= lo && placed < hi) {
                x[placed - lo] = px; y[placed - lo] = py; z[placed - lo] = pz;
                q[placed - lo] = charge;
            }
            ++placed;
        }
    }
    return hi - lo;
}


void write_csv_row(const std::string& file, double time, double energy,
                   double max_r2, long long n_particles, double elapsed,
                   double gflops, double bandwidth, bool fresh) {
    std::ofstream f;
    if (fresh) {
        f.open(file);
        f << "Time(s),   Energy,   MaxR2,  NumParticles,  TotalExecutionTime(s),"
             "   Throughput(GFLOPS),  MemoryBandwidth(GB/s)\n";
    } else {
        f.open(file, std::ios::app);
    }
    if (!f) {
        std::cerr << "Error: cannot write " << file << "\n";
        return;
    }
    f << std::fixed << std::setprecision(6) << time << ", "
      << std::scientific << energy << ", " << max_r2 << ", "
      << n_particles << ", "
      << std::fixed << std::setprecision(6) << elapsed << ","
      << std::setprecision(3) << gflops << ","
      << std::setprecision(6) << bandwidth << "\n";
}

void write_positions(const std::string& file, int step, long long N,
                     const double* x, const double* y, const double* z) {
    FILE* fp = std::fopen(file.c_str(), "wb");
    if (!fp) {
        std::cerr << "Error: cannot write " << file << "\n";
        return;
    }
    const int n = static_cast<int>(N);
    std::fwrite(&step, sizeof(int), 1, fp);
    std::fwrite(&n, sizeof(int), 1, fp);
    std::fwrite(x, sizeof(double), N, fp);
    std::fwrite(y, sizeof(double), N, fp);
    std::fwrite(z, sizeof(double), N, fp);
    std::fclose(fp);
}

void write_values(const std::string& file, int step, long long N, const double* v) {
    FILE* fp = std::fopen(file.c_str(), "wb");
    if (!fp) {
        std::cerr << "Error: cannot write " << file << "\n";
        return;
    }
    const int n = static_cast<int>(N);
    std::fwrite(&step, sizeof(int), 1, fp);
    std::fwrite(&n, sizeof(int), 1, fp);
    std::fwrite(v, sizeof(double), N, fp);
    std::fclose(fp);
}

}
