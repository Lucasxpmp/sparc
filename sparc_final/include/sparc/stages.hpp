#pragma once
#include "sparc/memory_pool.hpp"
#include "sparc/particles.hpp"
#include "sparc/comm.hpp"
#include "sparc/config.hpp"

// The five per-step stages. These are defined in src/stages.cpp and instantiated there for double and float.
namespace sparc {

template <class T> void compute_r2(ParticlesSoA<T>& ps);                   // r2 = x^2 + y^2 + z^2
template <class T> void sort_by_r2(ParticlesSoA<T>& ps, MemoryPool& pool); // order all arrays by r2
// same for the first m entries of sel (null = 0..n-1); sets ps.n = m; the caller marks and releases the pool
template <class T> void sort_by_r2(ParticlesSoA<T>& ps, MemoryPool& pool, const std::ptrdiff_t* sel, std::size_t m);
template <class T> void update_field(ParticlesSoA<T>& ps, const Comm& comm = Comm{});   // q_enc = scan(q), Er = q_enc / r2
template <class T> void update_field(ParticlesSoA<T>& ps, MemoryPool& pool, Accum accum, const Comm& comm = Comm{});   // same, with the chosen accumulation policy
template <class T> void advance(ParticlesSoA<T>& ps, typename Real<T>::compute_t dt, Accum accum = Accum::Native);   // velocity kick + position update
template <class T> double energy_shell(const ParticlesSoA<T>& ps, const Comm& comm = Comm{});      // O(N) shell
template <class T> double energy_exact(const ParticlesSoA<T>& ps);         // O(N^2) pairwise
}
