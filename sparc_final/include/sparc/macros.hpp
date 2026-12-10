#pragma once

#if defined(__CUDACC__)
  // Under nvcc SPARC_HD expands to __host__ and __device__
  #define SPARC_HD __host__ __device__
#else
  // nvc++ or g++ dont know __host__ or __device__ so it does not expand
  #define SPARC_HD
#endif
