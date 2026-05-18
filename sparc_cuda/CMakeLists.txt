cmake_minimum_required(VERSION 3.18)
project(sparc_cuda LANGUAGES CXX CUDA)

# Energy computation mode:
#   ON  = O(N)  fast shell model approximation (default)
#   OFF = O(N²) exact pairwise computation (for validation)
option(USE_FAST_ENERGY "Use O(N) fast energy approximation" ON)
if(USE_FAST_ENERGY)
    add_definitions(-DUSE_FAST_ENERGY=1)
else()
    add_definitions(-DUSE_FAST_ENERGY=0)
endif()

# C++ and CUDA standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Optimization flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

# Place the executable in the project root (not in build/)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR})

# Include directories
include_directories(include)

# Core source files
set(CORE_SOURCES
    src/core/ParticlesGPU.cu
    src/core/sort_particles.cu
    src/core/update_electric_field.cu
    src/core/update_positions.cu
    src/core/compute_energy.cu
    src/core/save_positions.cu
    src/core/performance.cu
)

# Build executable
add_executable(sparc_cuda
    src/main.cu
    ${CORE_SOURCES}
)

# CUDA-specific settings
set_target_properties(sparc_cuda PROPERTIES
    CUDA_ARCHITECTURES native
    CUDA_SEPARABLE_COMPILATION ON
)

# Link libraries
target_link_libraries(sparc_cuda PRIVATE m)
