cmake_minimum_required(VERSION 3.18)
project(sparc_final LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# simple build switches, raise error for unknown cases.
set(SPARC_EXEC "serial" CACHE STRING "Execution target: serial | multicore | gpu")
set_property(CACHE SPARC_EXEC PROPERTY STRINGS serial multicore gpu)
option(SPARC_FAST_MATH "Fast-math (throughput runs only; invalid for precision studies)" OFF)
option(SPARC_MPI "Build with MPI (CPU builds only for now)" OFF)

if(SPARC_MPI AND SPARC_EXEC STREQUAL "gpu")
  message(FATAL_ERROR "SPARC_MPI is CPU-only for now (use SPARC_EXEC=serial or multicore)")
endif()
set(SPARC_SUFFIX "")
if(SPARC_MPI)
  set(SPARC_SUFFIX "_mpi")
endif()
set(SPARC_TARGET sparc_final_${SPARC_EXEC}${SPARC_SUFFIX})

if(NOT SPARC_EXEC MATCHES "^(serial|multicore|gpu)$")
  message(FATAL_ERROR "SPARC_EXEC must be serial, multicore or gpu (got '${SPARC_EXEC}')")
endif()

# build exec accordingly to chosen target (i.e. serial)
string(TOUPPER ${SPARC_EXEC} SPARC_EXEC_UPPER)
add_executable(${SPARC_TARGET} src/main.cpp src/driver.cpp src/io.cpp src/stages.cpp src/mpi_sort.cpp)
target_include_directories(${SPARC_TARGET} PRIVATE include)
target_compile_definitions(${SPARC_TARGET} PRIVATE SPARC_EXEC_${SPARC_EXEC_UPPER})

if(SPARC_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(${SPARC_TARGET} PRIVATE MPI::MPI_CXX)
  target_compile_definitions(${SPARC_TARGET} PRIVATE SPARC_MPI)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
  # NVC++
  if(SPARC_EXEC STREQUAL "gpu")
    target_compile_options(${SPARC_TARGET} PRIVATE -stdpar=gpu)
    target_link_options(${SPARC_TARGET} PRIVATE -stdpar=gpu)

  elseif(SPARC_EXEC STREQUAL "multicore")
    target_compile_options(${SPARC_TARGET} PRIVATE -stdpar=multicore)
    target_link_options(${SPARC_TARGET} PRIVATE -stdpar=multicore)
  endif()

else()
  # g++ (no gpu)
  if(SPARC_EXEC STREQUAL "gpu")
    message(FATAL_ERROR "SPARC_EXEC = gpu needs nvc++ (please configure with CXX = nvc++)")
  endif()

  target_compile_options(${SPARC_TARGET} PRIVATE -Wall -Wextra)

  # same approach as sparc par_unseq
  if(SPARC_EXEC STREQUAL "multicore")
    find_package(TBB REQUIRED)
    target_link_libraries(${SPARC_TARGET} PRIVATE TBB::tbb)
  endif()

  # off by default, unless -DSPARC_FAST_MATH=ON
  if(SPARC_FAST_MATH)
    target_compile_options(${SPARC_TARGET} PRIVATE -ffast-math)
  else()
    target_compile_options(${SPARC_TARGET} PRIVATE -ffp-contract=off)
  endif()

endif()
