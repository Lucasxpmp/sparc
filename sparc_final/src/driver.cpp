#include "sparc/driver.hpp"
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "sparc/exec.hpp"
#include "sparc/io.hpp"
#include "sparc/mpi_sort.hpp"
#include "sparc/memory_pool.hpp"
#include "sparc/particles.hpp"
#include "sparc/prof.hpp"
#include "sparc/real.hpp"
#include "sparc/stages.hpp"

namespace sparc {
namespace {

// r2 -> sort -> field
template <class T> void sort_and_field(ParticlesSoA<T>& ps, MemoryPool& pool, Accum accum, const Comm& comm) {
    { Scope s(PH_R2); compute_r2(ps); }
    sort_distributed(ps, pool, comm);   // plain local sort when there is one rank
    { Scope s(PH_FIELD); update_field(ps, pool, accum, comm); }
}

template <class T> double energy(const ParticlesSoA<T>& ps, EnergyMode m, const Comm& comm) {
    return m == EnergyMode::Shell ? energy_shell(ps, comm) : energy_exact(ps);
}

template <class T> double max_r2(const ParticlesSoA<T>& ps, const Comm& comm) {
    const T* r2 = ps.r2;
    const double local = std::transform_reduce(policy, Index(0), Index(ps.n), 0.0,
                                 [](double a, double b) { return a > b ? a : b; },
                                 [r2](std::ptrdiff_t i) { return Real<T>::to_double(r2[i]); });
    return allreduce_max(comm, local);
}

// pool bytes: all species arrays + sort scratch (index array + one T array)
template <class T> std::size_t pool_bytes(std::size_t n, std::size_t n_species, bool with_comp, bool with_vcomp) {
    const std::size_t scratch = n * 4 * sizeof(std::ptrdiff_t) + n * sizeof(T) + 1024;
    return n_species * ParticlesSoA<T>::bytes_needed(n, with_comp, with_vcomp) + scratch + 4096;
}

// got these constants from sparc CUDA should recheck later (nsys?)
double gflops(long long N, int ns, int steps, double t) {
    return t > 0 && steps > 0 ? 53.0 * N * ns * steps / (t * 1e9) : 0.0;
}
double bandwidth(long long N, int ns, int steps, double t) {
    return t > 0 && steps > 0 ? 492.0 * N * ns * 4 * steps / (t * 1e9) : 0.0;
}

template <class T>
void save_positions(const std::string& file, const ParticlesSoA<T>& ps, int step, double length, const Comm& comm) {
    std::vector<double> hx(ps.n), hy(ps.n), hz(ps.n), gx, gy, gz;
    for (std::size_t i = 0; i < ps.n; ++i) {
        hx[i] = length * Real<T>::to_double(ps.x[i]);
        hy[i] = length * Real<T>::to_double(ps.y[i]);
        hz[i] = length * Real<T>::to_double(ps.z[i]);
    }
    gather_to_root(comm, hx, gx);
    gather_to_root(comm, hy, gy);
    gather_to_root(comm, hz, gz);
    if (comm.root()) write_positions(file, step, static_cast<long long>(gx.size()), gx.data(), gy.data(), gz.data());
}

template <class T>
void save_energies(const std::string& file, const ParticlesSoA<T>& ps, int step, double e_scale, const Comm& comm) {
    const double m_unit = std::fabs(ps.iqom * ps.q0);
    std::vector<double> ke(ps.n), all;
    for (std::size_t i = 0; i < ps.n; ++i) {
        const double vx = Real<T>::to_double(ps.vx[i]), vy = Real<T>::to_double(ps.vy[i]), vz = Real<T>::to_double(ps.vz[i]);
        ke[i] = e_scale * 0.5 * m_unit * std::fabs(Real<T>::to_double(ps.q[i])) * (vx * vx + vy * vy + vz * vz);
    }
    gather_to_root(comm, ke, all);
    if (comm.root()) write_values(file, step, static_cast<long long>(all.size()), all.data());
}

}

template <class T> int run(const RunConfig& cfg, const Comm& comm) {
    InputParams in;
    if (!parse_input(cfg.input_file, in)) return 1;
    const bool root = comm.root();
    const bool mpi = comm.size > 1;
    if (mpi && cfg.energy == EnergyMode::Exact) {
        if (root) std::cerr << "--energy=exact is not supported with MPI yet\n";
        return 1;
    }
    const bool save_pos = cfg.save_positions;
    const bool save_en = cfg.save_energy_dist;

    const int ns = static_cast<int>(in.species.size());
    const int Nt = static_cast<int>(std::ceil(in.tend / in.dt));
    const double q_unit = (4.0 / 3.0) * 3.14159265358979323846 / in.N;
    const double len = in.R, len2 = in.R * in.R, e_scale = in.R * in.R * in.R * in.R * in.R;
    const std::size_t n = static_cast<std::size_t>(in.N * (comm.rank + 1) / comm.size -
                                                   in.N * comm.rank / comm.size);
    const std::size_t cap = mpi ? static_cast<std::size_t>(1.25 * in.N / comm.size) + 64 : n;
    const typename Real<T>::compute_t dt = static_cast<typename Real<T>::compute_t>(in.dt);
    const bool with_comp = cfg.accum != Accum::Native;
    const bool with_vcomp = with_comp && Real<T>::vel_comp;

    if (root)
        std::cout << "=== SPARC final ===\n"
                  << "Particles per species: " << in.N << "\n"
                  << "MPI ranks:             " << comm.size << "\n"
                  << "Time steps:            " << Nt << "\n"
                  << "dt = " << in.dt << ", R = " << in.R << ", tend = " << in.tend << "\n"
                  << "=================================\n";

    if (root && (cfg.save_sim_data || save_pos || save_en)) mkdir("output", 0777);

    // pool: one slab for everything, sized up front
    const std::size_t bytes = cfg.pool_mb > 0 ? static_cast<std::size_t>(cfg.pool_mb) << 20
                                              : pool_bytes<T>(cap, ns, with_comp, with_vcomp);
    MemoryPool pool(bytes, cfg.mempool);

    std::vector<std::unique_ptr<ParticlesSoA<T>>> sys;
    std::vector<std::string> csv(ns);
    std::vector<double> e0(ns, 0.0);
    double e0_total = 0.0;

    prof().on = std::getenv("SPARC_PROF") != nullptr;
    seed_rng(10);
    for (int s = 0; s < ns; ++s) {
        sys.push_back(std::make_unique<ParticlesSoA<T>>(pool, n, in.species[s].name,
                                                        in.species[s].iqom, with_comp, cap, with_vcomp));
        ParticlesSoA<T>& ps = *sys[s];
        ps.q0 = q_unit;
        csv[s] = "output/simulation_output_" + in.species[s].name + ".txt";

        std::vector<double> hx, hy, hz, hq;
        init_particles_slice(in.N, 1.0, 1.0, comm.rank, comm.size, hx, hy, hz, hq);
        const T zero = Real<T>::from_double(0.0);
        for (std::size_t i = 0; i < n; ++i) {
            ps.x[i] = Real<T>::from_double(hx[i]);
            ps.y[i] = Real<T>::from_double(hy[i]);
            ps.z[i] = Real<T>::from_double(hz[i]);
            ps.q[i] = Real<T>::from_double(hq[i]);
            ps.vx[i] = ps.vy[i] = ps.vz[i] = zero;   // pool memory is not zeroed
            ps.Er[i] = ps.r2[i] = ps.q_enc[i] = zero;
        }
        sort_and_field(ps, pool, cfg.accum, comm);
        { Scope sc(PH_ENERGY); e0[s] = e_scale * energy(ps, cfg.energy, comm); }
        e0_total += e0[s];
        const double mr2_0 = len2 * max_r2(ps, comm);
        if (cfg.save_sim_data && root)
            write_csv_row(csv[s], 0.0, e0[s], mr2_0, in.N, 0.0, 0.0, 0.0, true);
        if (save_pos)
            save_positions("output/positions_" + in.species[s].name + "_step_0.bin", ps, 0, len, comm);
        if (save_en)
            save_energies("output/energy_" + in.species[s].name + "_step_0.bin", ps, 0, e_scale, comm);
    }

    double mr2 = 0.0;
    for (auto& p : sys) mr2 = std::max(mr2, len2 * max_r2(*p, comm));
    if (root)
        std::cout << "\nInitial Maximum r^2 value: " << std::scientific << mr2 << "\n"
                  << "Initial energy: " << std::scientific << e0_total << std::endl;

    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < Nt; ++it) {
        const int done = it + 1;
        double e_total = 0.0;
        for (int s = 0; s < ns; ++s) {
            ParticlesSoA<T>& ps = *sys[s];
            sort_and_field(ps, pool, cfg.accum, comm);
            { Scope s(PH_ADVANCE); advance(ps, dt, cfg.accum); }

            if (save_pos && (done % in.save_interval == 0 || done == Nt))
                save_positions("output/positions_" + in.species[s].name + "_step_" +
                                   std::to_string(done) + ".bin", ps, done, len, comm);
            if (save_en && (done % in.save_interval == 0 || done == Nt))
                save_energies("output/energy_" + in.species[s].name + "_step_" +
                                  std::to_string(done) + ".bin", ps, done, e_scale, comm);

            if ((done % in.save_interval == 0 || done == Nt)) {
                sort_and_field(ps, pool, cfg.accum, comm);
                double e;
                { Scope sc(PH_ENERGY); e = e_scale * energy(ps, cfg.energy, comm); }
                const double mr2_t = len2 * max_r2(ps, comm);
                e_total += e;
                if (cfg.save_sim_data && root) {
                    const double el = std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - t0).count();
                    write_csv_row(csv[s], done * in.dt, e, mr2_t, in.N, el,
                                  gflops(in.N, ns, done, el), bandwidth(in.N, ns, done, el), false);
                }
            }
        }
        if ((done % in.save_interval == 0 || done == Nt) && root) {
            const double err = std::abs(e_total - e0_total) / e0_total * 100.0;
            std::cout << "Step " << std::setw(6) << done << " | Time " << std::fixed
                      << std::setprecision(4) << done * in.dt << " | Energy error: "
                      << std::setprecision(6) << err << " %" << std::endl;
        }
    }
    const double total = allreduce_max(comm, std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count());

    if (root)
        std::cout << "\n================ Performance Summary ================\n"
                  << " Total run time:  " << std::fixed << std::setprecision(3) << total << " seconds\n"
                  << " Throughput: " << gflops(in.N, ns, Nt, total) << " GFLOPS\n"
                  << " Memory Bandwidth:       " << bandwidth(in.N, ns, Nt, total) << " GB/s\n"
                  << " Pool: " << (pool.enabled() ? "on" : "off") << ", peak "
                  << pool.peak() / (1 << 20) << " MB, allocations " << pool.alloc_calls() << "\n"
                  << "=====================================================\n";
    if (prof().on) {
        static const char* names[PH_COUNT] = {"r2", "range", "hist", "place", "exchange", "sort", "field", "advance", "energy"};
        if (root) std::cout << "\n=== phase times per rank (s) ===\n" << std::setw(10) << "phase" << std::setw(10) << "min"
                            << std::setw(10) << "avg" << std::setw(10) << "max" << "\n";
        for (int k = 0; k < PH_COUNT; ++k) {
            const double v = prof().t[k];
            const double mn = allreduce_min(comm, v), mx = allreduce_max(comm, v), sm = allreduce_sum(comm, v);
            if (root) std::cout << std::setw(10) << names[k] << std::fixed << std::setprecision(3) << std::setw(10) << mn
                                << std::setw(10) << sm / comm.size << std::setw(10) << mx << "\n";
        }
        const double mxn = allreduce_max(comm, prof().max_n);
        if (root && mpi) std::cout << "max particles on a rank: " << static_cast<long long>(mxn) << " (N/P = "
                                   << in.N / comm.size << ")\n";
    }
    return 0;
}

template int run<double>(const RunConfig&, const Comm&);
template int run<float>(const RunConfig&, const Comm&);
template int run<bf16>(const RunConfig&, const Comm&);
}
