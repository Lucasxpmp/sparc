#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include "sparc/memory_pool.hpp"
#include "sparc/real.hpp"

namespace sparc {

// one species, stored as separate arrays (SoA).
// since th mem pool owns the memory this struct may not outlive the pool it was built from.
template <class T>
struct ParticlesSoA {
    std::string name;            // this should remain host only
    std::size_t n = 0;
    std::size_t cap = 0; // had to do this for MPI such that its capped
    double iqom = 1.0;           // m/q, kept in double
    double q0 = 1.0;             // charge unit, q and q_enc are stored in units of q0

    T *x = nullptr, *y = nullptr, *z = nullptr;
    T *vx = nullptr, *vy = nullptr, *vz = nullptr;
    T *q = nullptr, *Er = nullptr;
    T *r2 = nullptr, *q_enc = nullptr;     // should be kept to avoid reallocating since its recomputed every step
    T *cx = nullptr, *cy = nullptr, *cz = nullptr;   // position compensation (lets see if its worth it..)
    T *cvx = nullptr, *cvy = nullptr, *cvz = nullptr;

    ParticlesSoA() = default;
    ParticlesSoA(MemoryPool& pool, std::size_t n_, std::string name_, double iqom_,
                 bool with_comp = false, std::size_t cap_ = 0, bool with_vcomp = false)
        : name(std::move(name_)), n(n_), cap(cap_ > n_ ? cap_ : n_), iqom(iqom_) {
        x  = pool.alloc<T>(cap);  y  = pool.alloc<T>(cap);  z  = pool.alloc<T>(cap);
        vx = pool.alloc<T>(cap);  vy = pool.alloc<T>(cap);  vz = pool.alloc<T>(cap);
        q  = pool.alloc<T>(cap);  Er = pool.alloc<T>(cap);
        r2 = pool.alloc<T>(cap);  q_enc = pool.alloc<T>(cap);
        if (with_comp) {
            cx = pool.alloc<T>(cap);  cy = pool.alloc<T>(cap);  cz = pool.alloc<T>(cap);
            const T zero = Real<T>::from_double(0.0);   // pos. compensation must start at 0
            std::fill_n(cx, cap, zero);  std::fill_n(cy, cap, zero);  std::fill_n(cz, cap, zero);
        }
        if (with_vcomp) {
            cvx = pool.alloc<T>(cap);  cvy = pool.alloc<T>(cap);  cvz = pool.alloc<T>(cap);
            const T zero = Real<T>::from_double(0.0);
            std::fill_n(cvx, cap, zero);  std::fill_n(cvy, cap, zero);  std::fill_n(cvz, cap, zero);
        }
    }
    // the pool is sized pre-run based on the # of bytes a given species needs
    static std::size_t bytes_needed(std::size_t n, bool with_comp = false, bool with_vcomp = false) {
        const std::size_t a = MemoryPool::kAlign;
        const std::size_t one = (n * sizeof(T) + a - 1) / a * a;   // one array, rounded like alloc()
        return one * (10 + (with_comp ? 3 : 0) + (with_vcomp ? 3 : 0));
    }
};

}
