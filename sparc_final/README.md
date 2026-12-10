# SPARC final

Coulomb explosion of a spherical plasma, written in ISO C++17 with the standard parallel algorithms. One source tree builds a serial, a multicore or a GPU executable; the CPU builds can also use MPI. Precision (fp64, fp32, bf16) and accumulation (native, Kahan, double-float) are chosen at run time.

Based on https://github.com/thenitinshukla/sparc.

## Method

With spherical symmetry, the field on a particle depends only on the charge inside its radius. Each time step, per species:

1. **r2**: compute r² of every particle.
2. **sort**: order the particles by r².
3. **field**: a prefix sum of the charge gives the enclosed charge; the field is E = q0 (Q_enc − q_i) / r².
4. **advance**: velocity kick, then position drift (symplectic Euler).
5. **energy**: every `SAVE_INTERVAL` steps, from the shell model (O(N)) or by pairs (O(N²), `--energy=exact`).

The cost is O(N log N) per step instead of O(N²). The code is memory-bandwidth bound and the sort is the largest phase.

The field excludes the particle's own charge (Q_enc − q_i). The earlier SPARC versions include it, which adds a self-force and breaks energy conservation at the level of 1/N. Here the energy error comes only from the integrator: it is independent of N and first order in dt.

Lengths are in units of R and charges in units of Q/N, so the numerics do not depend on R; outputs are converted back to physical units.

## Layout

```
sparc_final/
├── CMakeLists.txt
├── input_file.txt, input_100k.txt, input_1m.txt, input_10m.txt   example inputs (N = 1e4 to 1e7)
├── include/sparc/
│   ├── macros.hpp        host/device portability macros
│   ├── exec.hpp          execution policy (serial / multicore / gpu)
│   ├── config.hpp        command-line options
│   ├── comm.hpp          MPI wrapper (no-op without MPI)
│   ├── prof.hpp          per-phase timers (SPARC_PROF=1)
│   ├── bf16.hpp          bfloat16 type
│   ├── real.hpp          storage type -> compute type
│   ├── accum.hpp         Kahan and double-float arithmetic
│   ├── memory_pool.hpp   slab allocator
│   ├── particles.hpp     particle arrays (structure of arrays)
│   ├── ops.hpp           per-particle functors (r2, field, advance, energy)
│   ├── stages.hpp        stage interfaces
│   ├── mpi_sort.hpp      distributed sort interface
│   ├── io.hpp            input / output interface
│   └── driver.hpp        run<T> interface
├── src/
│   ├── main.cpp          entry point, picks the storage type
│   ├── driver.cpp        set-up, time loop, reports
│   ├── stages.cpp        the five stages
│   ├── mpi_sort.cpp      distributed sort (MPI)
│   └── io.cpp            input, initial condition, output
├── bench/                study.sh, make_data.py, plot.py
└── viz/                  visualize.py
```

## Requirements

- CMake ≥ 3.18 and a C++17 compiler.
- Multicore: g++ with TBB, or `nvc++` (NVHPC).
- GPU: `nvc++` (NVHPC).
- MPI (optional, CPU builds only): any MPI implementation.
- Benchmarks and visualization: Python 3 with numpy, matplotlib and pillow.

## Build

```
cmake -S . -B build_serial -DSPARC_EXEC=serial    && cmake --build build_serial
cmake -S . -B build_mc     -DSPARC_EXEC=multicore && cmake --build build_mc
cmake -S . -B build_gpu    -DSPARC_EXEC=gpu -DCMAKE_CXX_COMPILER=nvc++ && cmake --build build_gpu
cmake -S . -B build_mpi    -DSPARC_EXEC=serial    -DSPARC_MPI=ON && cmake --build build_mpi
cmake -S . -B build_hyb    -DSPARC_EXEC=multicore -DSPARC_MPI=ON && cmake --build build_hyb
```

The executable is `sparc_final_<exec>[_mpi]`, e.g. `build_gpu/sparc_final_gpu`. The default build type is Release (`-O3`). g++ builds use `-ffp-contract=off`; `-DSPARC_FAST_MATH=ON` enables `-ffast-math`. GPU + MPI is rejected at configuration.

## Run

```
./build_serial/sparc_final_serial input_file.txt
./build_gpu/sparc_final_gpu input_1m.txt --precision=fp32 --accum=kahan
mpirun -np 4 ./build_mpi/sparc_final_serial_mpi input_100k.txt
mpirun -np 2 --map-by slot:PE=4 --bind-to core ./build_hyb/sparc_final_multicore_mpi input_file.txt
```

The multicore build uses every CPU in its affinity mask; limit it with `taskset -c 0-7 ...`. For MPI + multicore, bind each rank to its own cores as above.

### Options

| Option | Meaning |
|---|---|
| `--precision=fp64\|fp32\|bf16` | storage type (default fp64) |
| `--accum=native\|kahan\|df` | accumulation (default native for fp64, kahan otherwise) |
| `--mempool=on\|off` | memory pool (default on) |
| `--pool-mb=<N>` | pool size in MB (default computed) |
| `--energy=shell\|exact` | energy model (default shell; exact is single-rank only) |
| `-s` | save simulation data (default) |
| `-p` | save positions |
| `-e` | save the kinetic energy of every particle |
| `-n` | save nothing |
| `-h` | help |

`SPARC_PROF=1` prints the time per phase.

### Input file

```
N = 10000            # particles per species
R = 1.0              # sphere radius
dt = 0.001
tend = 1.0
SAVE_INTERVAL = 100  # steps between reports and saves
species electron 1.0     # name, mass / charge ratio
species proton   1836.0
```

### Output

All files go to `output/`. The state is saved at step 0, every `SAVE_INTERVAL` steps and at the final step.

| File | Content |
|---|---|
| `simulation_output_<species>.txt` | time, energy, max r², N, elapsed time, GFLOPS, bandwidth |
| `positions_<species>_step_<n>.bin` (`-p`) | int step, int N, then x, y, z as N doubles each |
| `energy_<species>_step_<n>.bin` (`-e`) | int step, int N, then the kinetic energy of every particle as N doubles |

With MPI, rank 0 gathers all particles; the files are the same as for one rank. The console prints the relative energy error |E(t) − E(0)| / E(0), a performance summary and the pool usage.

### Reference results

fp64, native accumulation, glibc `rand`, error at t = 1:

| Input | Initial energy | Final energy error |
|---|---|---|
| `input_file.txt` (1e4) | 2.108319e+01 | 0.009346 % |
| `input_100k.txt` | 2.105421e+01 | 0.009351 % |
| `input_1m.txt` | 2.106143e+01 | 0.009349 % |

All builds give these values. Halving dt halves the error (0.004679 % at dt = 5e-4 for 1e4).

## Precision and accumulation

Storage can be fp64, fp32 or bf16; arithmetic uses a compute type at least as wide (float for bf16).

- **native**: sums in the storage type. bf16 counts integers exactly only up to 256 and fp32 up to 2²⁴, so native bf16 gives a wrong field and is only a timing point.
- **kahan**: compensated summation. A Kahan scan is sequential, so the multicore and GPU builds use the double-float scan for the charge instead.
- **df**: double-float, a pair of values carrying about twice the precision.

With unit charges every partial sum is an integer, so `kahan` and `df` give identical results. On the serial and MPI builds `kahan` is faster (field phase 10.5 s vs 25.5 s, fp64 at 1e6).

## Parallel execution

- **Multicore**: the standard algorithms run on threads in one process.
- **GPU**: the same code compiled with `nvc++ -stdpar=gpu`. Heap memory, including the pool, is CUDA unified memory. In the time loop only scalars return to the host, unless `-p` or `-e` is used.
- **MPI**: each rank owns a shell of about N/P particles. Every sort recomputes the shell boundaries from a 1024-bin histogram of r², sends only the particles that crossed a boundary (all particles at the initial sort), and sorts locally. `MPI_Exscan` adds the charge of the inner ranks to the local prefix sum. Every rank generates the same initial condition and keeps its own slice, so results do not depend on the rank count.

## Benchmarks

`bench/study.sh <suite> <binary> <outdir>` runs one sweep and writes `<outdir>/<suite>.csv` (run time, energy error, pool peak, time per phase). Run only the suites you need, into these folders:

```
bench/study.sh cpu     build_serial/sparc_final_serial  results/serial
taskset -c 0-15 bench/study.sh cpu build_mc/sparc_final_multicore results/multicore_t16   # one folder per thread count
bench/study.sh mpi     build_mpi/sparc_final_serial_mpi results/mpi
bench/study.sh gpu     build_gpu/sparc_final_gpu        results/gpu
bench/study.sh mempool build_serial/sparc_final_serial  results/mempool_cpu
bench/study.sh mempool build_gpu/sparc_final_gpu        results/mempool_gpu
python3 bench/make_data.py results data   # collects the CSVs
python3 bench/plot.py data plots          # draws the figures
```

`NLIST` (particle counts), `NPLIST` (MPI ranks), `CFGS` (precision:accum pairs, e.g. `"fp64:native bf16:df"`), `TEND` and `MPIRUN` change a sweep. Missing suites are skipped by `make_data.py` and `plot.py`. `study.sh` appends to an existing CSV, so use a new folder for a new sweep.

| Figure | Content |
|---|---|
| `fig1_time_vs_N` | run time against N per build |
| `fig2_strong_scaling` | speed-up at N = 1e6 against threads and MPI ranks |
| `fig3_phases` | share of run time per phase at N = 1e6 |
| `fig4_accuracy_vs_time` | final energy error against run time at N = 1e6 |

`make_data.py` creates `data/` and `plot.py` creates `plots/`; neither is part of the repository.

## Visualization

```
build_serial/sparc_final_serial input_viz.txt -p -e | tee run.log && mv run.log output/
python3 viz/visualize.py output
```

Writes energy, radial-density, snapshot and spectrum plots, an animated GIF and an interactive HTML page to `viz/runs/<run name>/`. `input_viz.txt` saves every 10 steps for smoother animations.

## Known limitations

- No GPU + MPI, so no multi-GPU runs.
- `--energy=exact` is single-rank only.
- Results on different rank counts are not bit-identical (summation order); fp64 and fp32 energies agree to the printed digits, bf16 differs slightly.
- Each MPI rank holds at most 1.25 N/P + 64 particles; the run stops if a rank would exceed it.
- The `-p` / `-e` files and the MPI gather store N as a 32-bit int (at most 2³¹ − 1 ≈ 2.1 × 10⁹ particles per species).
- GFLOPS and bandwidth are nominal (53 flop and 1968 bytes per particle and step, from the earlier CUDA version): compare runs of this code only, and use the run time as the measured quantity.
