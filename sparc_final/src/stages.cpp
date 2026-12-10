#include "sparc/stages.hpp"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include "sparc/exec.hpp"
#include "sparc/ops.hpp"

namespace sparc {

template <class T> void compute_r2(ParticlesSoA<T>& ps) {
    std::for_each(policy, Index(0), Index(ps.n), R2Op<T>{ps.x, ps.y, ps.z, ps.r2});
}

// sorts an index list by r2 (the first m entries of sel, or 0..n-1 when sel is null), then gathers every
// per-particle array into that order. the caller owns the pool state (no mark or release in here).
template <class T> void sort_by_r2(ParticlesSoA<T>& ps, MemoryPool& pool, const std::ptrdiff_t* sel, std::size_t m_) {
    using idx_t = std::ptrdiff_t;
    const idx_t m = static_cast<idx_t>(m_);

    idx_t* idx = pool.alloc<idx_t>(m_);
    T*     tmp = pool.alloc<T>(m_);

    if (sel != nullptr) // mpi / non mpi split condition
        std::for_each(policy, Index(0), Index(m), [idx, sel](idx_t i) { idx[i] = sel[i]; });
    else
        std::for_each(policy, Index(0), Index(m), [idx](idx_t i) { idx[i] = i; });

    const T* key = ps.r2;
    std::sort(policy, idx, idx + m, [key](idx_t a, idx_t b) { return key[a] < key[b]; });

    // gather via tmp[i] = a[idx[i]], then copy back
    T* arrays[15] = {ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz, ps.q, ps.Er, ps.r2};
    int na = 9;
    if (ps.cx != nullptr) { arrays[na++] = ps.cx; arrays[na++] = ps.cy; arrays[na++] = ps.cz; }
    if (ps.cvx != nullptr) { arrays[na++] = ps.cvx; arrays[na++] = ps.cvy; arrays[na++] = ps.cvz; }
    for (int k = 0; k < na; ++k) {
        T* a = arrays[k];
        std::for_each(policy, Index(0), Index(m), [idx, tmp, a](idx_t i) { tmp[i] = a[idx[i]]; });
        std::copy(policy, tmp, tmp + m, a);
    }
    ps.n = m_; //updates particle count post-sort, nothing changes for serial, only relevant for MPI
}

template <class T> void sort_by_r2(ParticlesSoA<T>& ps, MemoryPool& pool) {
    pool.mark();    // release anything allocated
    sort_by_r2(ps, pool, nullptr, ps.n);  // calls the 4 argument sort_by_r2 above, though caller may write directly to the above
    pool.release_to_mark();
}



template <class T> void update_field(ParticlesSoA<T>& ps, const Comm& comm) {
    std::inclusive_scan(policy, ps.q, ps.q + ps.n, ps.q_enc);
    if (comm.size > 1) { // MPI CHECK and consequential fix since only rank only counts its own particles at first
        const double local_total = ps.n > 0 ? Real<T>::to_double(ps.q_enc[ps.n - 1]) : 0.0;
        const T offset = Real<T>::from_double(exscan_sum(comm, local_total));
        T* q_enc = ps.q_enc;
        std::for_each(policy, Index(0), Index(ps.n),
                      [q_enc, offset](std::ptrdiff_t i) { q_enc[i] += offset; });
    }
    std::for_each(policy, Index(0), Index(ps.n), FieldOp<T>{ps.q, ps.q_enc, ps.r2, ps.Er, static_cast<typename Real<T>::compute_t>(ps.q0)});
}


// for accum =/= natiev
template <class T> void update_field(ParticlesSoA<T>& ps, MemoryPool& pool, Accum accum, const Comm& comm) {
#if defined(SPARC_EXEC_GPU) || defined(SPARC_EXEC_MULTICORE)
    const bool parallel_scan = true;
#else
    const bool parallel_scan = false;
#endif
    using C = typename Real<T>::compute_t;
    if (accum == Accum::DoubleFloat || (accum == Accum::Kahan && parallel_scan)) { // DF / Kahan for multicore or GPU
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(ps.n);
        pool.mark();
        DF<C>* s = pool.alloc<DF<C>>(ps.n);
        std::transform_inclusive_scan(policy, ps.q, ps.q + n, s, DfAddOp<T>{}, ToDfOp<T>{});
        DF<C> offset{C(0), C(0)};
        if (comm.size > 1) {
            const double local_total = n > 0 ? static_cast<double>(s[n - 1].hi) + static_cast<double>(s[n - 1].lo) : 0.0;
            const double o = exscan_sum(comm, local_total);
            offset.hi = static_cast<C>(o);
            offset.lo = static_cast<C>(o - static_cast<double>(offset.hi));
        }
        std::for_each(policy, Index(0), Index(n), DfFinishOp<T>{s, ps.q_enc, offset});
        pool.release_to_mark();
        std::for_each(policy, Index(0), Index(n), FieldOp<T>{ps.q, ps.q_enc, ps.r2, ps.Er, static_cast<typename Real<T>::compute_t>(ps.q0)});
    } else if (accum == Accum::Kahan) { // else serial kahan
        double o = 0.0;
        if (comm.size > 1) { //mpicheck
            C s = C(0), c = C(0);
            for (std::size_t i = 0; i < ps.n; ++i) Kahan<C>::add(s, c, C(ps.q[i]));
            o = exscan_sum(comm, ps.n > 0 ? static_cast<double>(Kahan<C>::value(s, c)) : 0.0);
        }
        C s = C(0), c = C(0);
        for (std::size_t i = 0; i < ps.n; ++i) {
            Kahan<C>::add(s, c, C(ps.q[i]));
            ps.q_enc[i] = Real<T>::from_double(static_cast<double>(Kahan<C>::value(s, c)) + o);
        }
        std::for_each(policy, Index(0), Index(ps.n), FieldOp<T>{ps.q, ps.q_enc, ps.r2, ps.Er, static_cast<typename Real<T>::compute_t>(ps.q0)});
    } else { // plain native calls the above updat_field
        update_field(ps, comm);
    }
}



template <class T> void advance(ParticlesSoA<T>& ps, typename Real<T>::compute_t dt, Accum accum) {
    using C = typename Real<T>::compute_t;
    const C qom = static_cast<C>(1.0 / ps.iqom);
    if (accum != Accum::Native && ps.cx != nullptr)
        std::for_each(policy, Index(0), Index(ps.n),
                      AdvanceKahanOp<T>{ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz, ps.cx, ps.cy, ps.cz, ps.cvx, ps.cvy, ps.cvz, ps.Er, dt, qom});
    else
        std::for_each(policy, Index(0), Index(ps.n),
                      AdvanceOp<T>{ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz, ps.Er, dt, qom});
}



template <class T> double energy_shell(const ParticlesSoA<T>& ps, const Comm& comm) {
    using C = typename Real<T>::compute_t;
    const C iqom = static_cast<C>(ps.iqom);
    const double local = std::transform_reduce(policy, Index(0), Index(ps.n), 0.0, std::plus<>(),
                                 ShellEnergyOp<T>{ps.q, ps.vx, ps.vy, ps.vz, ps.q_enc, ps.r2, iqom, static_cast<C>(ps.q0)});
    return allreduce_sum(comm, local);
}

template <class T> double energy_exact(const ParticlesSoA<T>& ps) {
    using C = typename Real<T>::compute_t;
    const C iqom = static_cast<C>(ps.iqom);
    const double ke = std::transform_reduce(policy, Index(0), Index(ps.n), 0.0, std::plus<>(),
                                            KineticOp<T>{ps.q, ps.vx, ps.vy, ps.vz, iqom, static_cast<C>(ps.q0)});
    const double pe = std::transform_reduce(policy, Index(0), Index(ps.n), 0.0, std::plus<>(),
                                            PairwisePEOp<T>{ps.x, ps.y, ps.z, ps.q,
                                                            static_cast<std::ptrdiff_t>(ps.n), static_cast<C>(ps.q0)});
    return ke + pe;
}

// speicific instantiations for the precisions
#define SPARC_INSTANTIATE(T)                                                   \
    template void compute_r2<T>(ParticlesSoA<T>&);                             \
    template void sort_by_r2<T>(ParticlesSoA<T>&, MemoryPool&);                \
    template void sort_by_r2<T>(ParticlesSoA<T>&, MemoryPool&, const std::ptrdiff_t*, std::size_t); \
    template void update_field<T>(ParticlesSoA<T>&, const Comm&);              \
    template void update_field<T>(ParticlesSoA<T>&, MemoryPool&, Accum, const Comm&); \
    template void advance<T>(ParticlesSoA<T>&, typename Real<T>::compute_t, Accum);  \
    template double energy_shell<T>(const ParticlesSoA<T>&, const Comm&);      \
    template double energy_exact<T>(const ParticlesSoA<T>&);
SPARC_INSTANTIATE(double)
SPARC_INSTANTIATE(float)
SPARC_INSTANTIATE(bf16)
#undef SPARC_INSTANTIATE

}
