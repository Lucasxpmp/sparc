# SPARC CUDA: GPU-Accelerated Coulomb Explosion Simulation

CUDA implementation of SPARC (Simulation of Particles in A Radial Configuration) using Thrust and custom CUDA kernels for GPU-accelerated Coulomb explosion simulation in spherical plasmas. Exploits radial symmetry to solve the exact equations of motion with O(N) complexity instead of computing O(N²) pairwise interactions.

## Features

- **GPU-Accelerated**: All particle operations run on NVIDIA GPUs via Thrust + custom kernels
- **Double Precision**: Full `double` precision to match serial/MPI reference accuracy (~0.02% energy drift)
- **O(N) Force Calculation**: Uses Gauss's law (`Er = Q_enclosed / r²`), identical to other SPARC implementations
- **Configurable Energy Diagnostic**: Toggle between O(N) fast shell model and O(N²) exact pairwise energy
- **Multi-Species Support**: Supports multiple particle species (electron, proton, etc.)
- **Structure of Arrays (SoA)**: All particle data stored in separate device arrays, easing GPU memory access
- **NVIDIA Profiling**: Includes `profile_app.sh` for Nsight Systems and Nsight Compute analysis

## Directory Structure

```
sparc_cuda/
├── include/
│   └── ParticlesGPU.h                # GPU particle system class + function declarations
├── src/
│   ├── main.cu                       # Main driver: parse input, init particles, simulation loop
│   └── core/
│       ├── ParticlesGPU.cu           # Constructor, GPU memory allocation, computeR2()
│       ├── sort_particles.cu         # thrust::sort_by_key on r² keys (8-array zip)
│       ├── update_electric_field.cu  # Cumulative charge scan + Er = q_enc/r²
│       ├── update_positions.cu       # Velocity kick + position advance kernel
│       ├── compute_energy.cu         # O(N) shell model or O(N²) pairwise (toggled at build)
│       ├── save_positions.cu         # Binary position output + CSV simulation data
│       └── performance.cu            # GFLOPS, bandwidth, throughput metrics
├── build/                            # CMake build directory (auto-generated)
├── input_file.txt                    # Default simulation parameters
├── CMakeLists.txt                    # CMake configuration
├── profile_app.sh                    # NVIDIA Nsight profiling script
└── README.md                         # This file
```

## Prerequisites

- NVIDIA GPU with compute capability 6.0+ (tested on RTX 3060, sm_86)
- CUDA Toolkit 11.0+ with Thrust support
- CMake 3.18+ (for CUDA language support)
- C++17 compatible host compiler (GCC 9+, Clang 10+)

## Building

### Using CMake (recommended)

```bash
cd sparc_cuda
mkdir -p build && cd build
cmake ..
make -j$(nproc)
cd ..
```

The executable `sparc_cuda` is placed in the project root.

### Energy Computation Mode

The energy diagnostic can be toggled at build time:

```bash
# O(N) fast shell model (default) — faster, approximate
cmake .. -DUSE_FAST_ENERGY=ON

# O(N²) exact pairwise — slower, mainly used for validation against serial/MPI implementations
cmake .. -DUSE_FAST_ENERGY=OFF
```

**Note:** This flag only affects the energy diagnostic output. Forces are always computed using the O(N) Gauss's law method, matching the other SPARC implementations.

### CUDA Architecture

By default, CMake auto-detects your GPU architecture (`CUDA_ARCHITECTURES native`). If auto-detection fails, edit `CMakeLists.txt` and replace `native` with your compute capability:

```cmake
CUDA_ARCHITECTURES 86    # RTX 3060 / A4000
CUDA_ARCHITECTURES 89    # RTX 4090 / L40
CUDA_ARCHITECTURES 90    # RTX 5090 / B200
```

### Clean Rebuild

```bash
rm -rf build
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Running

```bash
./sparc_cuda input_file.txt [options]
```

### Options

| Flag |                 Description                 |
|------|---------------------------------------------|
| `-p`   | Save particle positions to binary files     |
| `-s`   | Save simulation data to CSV files (default) |
| `-n`   | Do not save any data                        |

### Example

```bash
./sparc_cuda input_file.txt -p -s
```

Results are saved in the `output/` directory in the project root.

## Input File Format

```
# Simulation Parameters
N = 100000            # Particles per species
R = 1.0               # Radius of the sphere
dt = 0.001            # Time step
tend = 1.0            # End time
SAVE_INTERVAL = 100   # Save data every N steps

# Particle Species (name followed by charge-to-mass ratio)
species electron  1.0        # electrons
species proton    1836.0     # protons
```

## Algorithm

### Force Calculation (Gauss's Law — O(N))

Rather than computing pairwise Coulomb forces between all particle pairs, SPARC exploits the spherical symmetry of the initial configuration. After sorting particles by radial distance:

1. **Sort** all particles by r² (ascending from origin)
2. **Compute enclosed charge** via inclusive prefix scan: `Q_enc[i] = sum(q[0..i])`
3. **Electric field**: `Er[i] = Q_enc[i] / r²[i]` (Gauss's law for a sphere)
4. **Force** points radially: `F_x = (q/m) * Er * x/r`, same for y, z

### Integration (Symplectic Euler)

```
vx += dt * (q/m) * Er * x/r       # velocity kick
x  += dt * vx                     # position advance
```

### Complexity  ================================================================================

|     Operation   | Complexity |               Implementation             |
|-----------------|------------|------------------------------------------|
| Sort            | O(N log N) | `thrust::sort_by_key` (CUB radix sort)     |
| Enclosed charge | O(N)       | `thrust::inclusive_scan`                   |
| Electric field  | O(N)       | Custom CUDA kernel                       |
| Position update | O(N)       | Custom CUDA kernel                       |
| Energy (fast)   | O(N)       | Shell model via `thrust::transform_reduce` |
| Energy (exact)  | O(N²)      | Pairwise kernel (build-time toggle)      |

## Output Files

|                   File                  |                             Description                          |
|-----------------------------------------|------------------------------------------------------------------|
| `output/simulation_output_<species>.txt`  | CSV with time, energy, max r², particle count, GFLOPS, bandwidth |
| `output/positions_<species>_step_<N>.bin` | Binary positions: `[int step][int N][double x,y,z per particle]`   |

The binary position format is compatible with all other SPARC implementations (serial, MPI, parunseq, memorypool).

## Performance  =================================================================================

Average Performance results on RTX 3060 Laptop testcase (N=100,000, 2 species, 1000 steps):

|       Metric     |     Value   |
|------------------|-------------|
| Total time       | ~2.8 s      |
| Throughput       | ~3.7 GFLOPS |
| Memory bandwidth | ~140 GB/s    |
| Energy drift     | ~0.02%      |

### Kernel Breakdown (from Nsight Systems)

|        Kernel     | % GPU Time |            Description           |
|-------------------|------------|----------------------------------|
| Radix sort        | ~76%       | `thrust::sort_by_key` on r²        |
| Transform kernels | ~14%       | Computing r² and charge arrays   |
| Position update   | ~5%        | Velocity kick + position advance |
| Inclusive scan    | ~1%        | Enclosed charge accumulation     |
| Electric field    | ~1%        | Er = q_enc / r²                  |


### Kernel Profiling (Nsight Compute, RTX 3060 Laptop, CC 8.6)

|              Kernel              | Duration | Compute | Memory (DRAM) |   Bottleneck  |
|----------------------------------|----------|---------|---------------|---------------|
| `electric_field_kernel`            | 23.8 µs  | 70.5%   | 86 GB/s       | FP64 compute  |
| `update_positions_kernel`          | 65.7 µs  | 79.0%   | 151 GB/s      | FP64 compute  |
| `transform_kernel` (R2Functor)     | 13.7 µs  | 45.4%   | 229 GB/s      | Memory        |
| `transform_kernel` (identity)      | 148.0 µs | ~6%     | ~200 GB/s     | Data movement |
| `DeviceReduceKernel` (ShellEnergy) | 73.8 µs  | 67.0%   | 81 GB/s       | FP64 compute  |

### Optimization Opportunities

1. **Uncoalesced zip_iterator accesses (highest impact):** The two identity transform kernels have 60% excessive DRAM sectors. Together they consume ~148 µs/step — more than the physics kernels combined. Custom fused kernels on raw arrays would roughly halve this.

2. **FP64 compute bound:** Physics kernels hit 80-85% of FP64 peak but 0% of FP32 peak. The 3060 has a 64:1 FP32:FP64 ratio. Mixed precision where accuracy permits could yield 69-84% speedup.

3. **Radix sort dominates (76% GPU time):** `thrust::sort_by_key` on r² is the single largest cost. Spatial hashing or cell lists could reduce or replace it.

4. **DeviceReduceKernel occupancy (29%):** ShellEnergyFunctor uses 66 registers/thread, capping theoretical occupancy at 50%. A hand-written reduction with lower register pressure would help.

5. **Partial wave tail (~33%):** All physics kernels launch 391 blocks, leaving a 31-block partial wave on 30 SMs. Rounding grid sizes to multiples of 180 would eliminate this.





## Profiling  =====================================================================================

The included `profile_app.sh` supports Nsight Systems (timeline) and Nsight Compute (kernel metrics):

```bash
# System-wide timeline (fast, shows GPU time distribution)
./profile_app.sh nsys "input_file.txt -p -s"

# Per-kernel detailed metrics (slower)
sudo ./profile_app.sh ncu "input_file.txt -p -s"

# View results
nsys stats nsight_results/nsys_*.nsys-rep
ncu-ui nsight_results/ncu_*.ncu-rep (or ncu --import and save as .txt or .dat)
```

**Tip:** For NCU profiling with `--set full`, reduce simulation length (e.g. `tend=0.01`) to avoid very long profiling times. Otherwise opt for `--set basic`.

## Comparison with Other Implementations

| Implementation | Platform           | Sort                    | Force             | Energy Default    |
|----------------|--------------------|-------------------------|-------------------|-------------------|
| **CUDA**           | NVIDIA GPU         | thrust::sort_by_key     | O(N) Gauss's law  | O(N)/O(N²) toggle |
| Serial         | CPU (single)       | Bubble sort             | O(N) Gauss's law  | O(N²) pairwise    |
| Parallel       | CPU (std::par)     | std::sort (par)         | O(N) Gauss's law  | O(N²) pairwise    |
| Par_unseq      | CPU (SIMD+MT)      | std::sort (par_unseq)   | O(N) Gauss's law  | O(N²) pairwise    |
| Memory Pool    | CPU (raw pointers) | Bubble sort             | O(N) Gauss's law  | O(N²) pairwise    |
| MPI            | Multi-node         | Parallel sample sort    | O(N) Gauss's law  | O(N²) pairwise    |
