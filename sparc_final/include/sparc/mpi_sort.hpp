#pragma once
#include "sparc/comm.hpp"
#include "sparc/memory_pool.hpp"
#include "sparc/particles.hpp"

// global r2 sort but across mpi ranks
// if MPI isnt in use this is just the standard sort_by_R2

// ps.r2 should be up to date i.e. compute_r2 has been ran prior
// also since particles move between ranks ps.n changes, though never above ps.cap (runtinme error)
namespace sparc {
template <class T> void sort_distributed(ParticlesSoA<T>& ps, MemoryPool& pool, const Comm& comm);
}
