#include "sparc/mpi_sort.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "sparc/prof.hpp"
#include "sparc/real.hpp"
#include "sparc/stages.hpp"

namespace sparc {

#ifdef SPARC_MPI
namespace {
template <class T> MPI_Datatype mpi_type();
template <> MPI_Datatype mpi_type<double>() { return MPI_DOUBLE; }
template <> MPI_Datatype mpi_type<float>()  { return MPI_FLOAT; }
template <> MPI_Datatype mpi_type<bf16>()   { return MPI_UNSIGNED_SHORT; }

constexpr int kBins = 1024;   // histogram resolution
}

template <class T> void sort_distributed(ParticlesSoA<T>& ps, MemoryPool& pool, const Comm& comm) {
    if (comm.size == 1) { Scope s(PH_SORT); sort_by_r2(ps, pool); return; } //no mpi (or single rank)

    const int P = comm.size;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(ps.n);
    const T* r2 = ps.r2;

    // global r2 range
    std::unique_ptr<Scope> sc(new Scope(PH_RANGE));
    double mn = std::numeric_limits<double>::max(), mx = std::numeric_limits<double>::lowest();
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const double v = Real<T>::to_double(r2[i]); //max and min  of hostloop
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    const double lo = allreduce_min(comm, mn); // global lo / hi
    double hi = allreduce_max(comm, mx);
    if (hi - lo < 1e-15) hi = lo + 1.0;
    const double bin_w = (hi - lo) / kBins;




    sc.reset(new Scope(PH_HIST));
    //global histogram -> splitters (should be identical on every rank)
    std::vector<long long> hist(kBins, 0), ghist(kBins, 0);
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        int b = static_cast<int>((Real<T>::to_double(r2[i]) - lo) / bin_w);
        ++hist[std::max(0, std::min(b, kBins - 1))];
    }
    MPI_Allreduce(hist.data(), ghist.data(), kBins, MPI_LONG_LONG, MPI_SUM, comm.comm);

    const long long total = std::accumulate(ghist.begin(), ghist.end(), 0LL);
    const long long target = (total + P - 1) / P;
    std::vector<double> split(P - 1, hi);
    long long cum = 0;
    int k = 0;
    for (int b = 0; b < kBins && k < P - 1; ++b) {
        cum += ghist[b];
        if (cum >= target * (k + 1)) split[k++] = lo + (b + 1) * bin_w;
    }





    sc.reset(new Scope(PH_PLACE)); // timer
    std::vector<int> scount(P, 0), sdisp(P, 0), rcount(P), rdisp(P, 0);
    pool.mark();
    std::ptrdiff_t* pos = pool.alloc<std::ptrdiff_t>(ps.n);
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        const double v = Real<T>::to_double(r2[i]);
        const int d = static_cast<int>(std::lower_bound(split.begin(), split.end(), v) - split.begin());
        pos[i] = d;
        ++scount[d];
    }
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm.comm);
    const int me = comm.rank;
    const std::size_t nkeep = static_cast<std::size_t>(scount[me]);
    std::size_t nsend = 0, nrecv = 0;
    for (int d = 0; d < P; ++d) {
        if (d == me) continue;
        nsend += static_cast<std::size_t>(scount[d]);
        nrecv += static_cast<std::size_t>(rcount[d]);
    }
    // only the particles that change rank are exchanged, when every rank can append its arrivals after its own particles
    const bool fits = ps.n + nrecv <= ps.cap;
    const bool migrants_only = allreduce_min(comm, fits ? 1.0 : 0.0) > 0.0; // if any ranks has fits=false (0)
                                                                            // then every rank must take the full excahnge path

    T* fields[14] = {ps.x, ps.y, ps.z, ps.vx, ps.vy, ps.vz, ps.q, ps.r2}; // in retrospect fields may be confusing but here it
                                                                          // stands for the particles properties, not E_field
    int nf = 8;
    if (ps.cx != nullptr) { fields[nf++] = ps.cx; fields[nf++] = ps.cy; fields[nf++] = ps.cz; }
    if (ps.cvx != nullptr) { fields[nf++] = ps.cvx; fields[nf++] = ps.cvy; fields[nf++] = ps.cvz; }

    if (migrants_only) { // for particles that change ranks, stops previous timer and starts the exchang one
        sc.reset(new Scope(PH_EXCH));
        std::vector<int> ms(scount), mr(rcount), msd(P, 0), mrd(P, 0);
        ms[me] = 0;
        mr[me] = 0;
        for (int d = 1; d < P; ++d) {
            msd[d] = msd[d - 1] + ms[d - 1];
            mrd[d] = mrd[d - 1] + mr[d - 1];
        }
        const std::size_t m = nkeep + nrecv;
        std::ptrdiff_t* lidx = pool.alloc<std::ptrdiff_t>(nsend > 0 ? nsend : 1);
        std::ptrdiff_t* sel  = pool.alloc<std::ptrdiff_t>(m > 0 ? m : 1);
        T* sendbuf = pool.alloc<T>(nsend > 0 ? nsend : 1);
        {
            std::vector<int> next(msd);
            std::size_t kept = 0;
            for (std::ptrdiff_t i = 0; i < n; ++i) {
                if (pos[i] == me) sel[kept++] = i;
                else lidx[next[pos[i]]++] = i;
            }
        }
        for (std::size_t j = 0; j < nrecv; ++j) sel[nkeep + j] = n + static_cast<std::ptrdiff_t>(j);
        for (int k = 0; k < nf; ++k) {
            T* f = fields[k];
            for (std::size_t j = 0; j < nsend; ++j) sendbuf[j] = f[lidx[j]];
            MPI_Alltoallv(sendbuf, ms.data(), msd.data(), mpi_type<T>(),
                          f + n, mr.data(), mrd.data(), mpi_type<T>(), comm.comm);
        }
        std::fill(ps.Er + n, ps.Er + n + nrecv, Real<T>::from_double(0.0));   // this is recomputed by update_field
        if (static_cast<double>(m) > prof().max_n) prof().max_n = static_cast<double>(m);
        sc.reset(new Scope(PH_SORT));
        sort_by_r2(ps, pool, sel, m);
        pool.release_to_mark();
        sc.reset();
        return;
    }

    sc.reset(new Scope(PH_PLACE));
    for (int d = 1; d < P; ++d) sdisp[d] = sdisp[d - 1] + scount[d - 1];
    {
        std::vector<int> next(sdisp);
        for (std::ptrdiff_t i = 0; i < n; ++i) pos[i] = next[pos[i]]++;
    }
    for (int d = 1; d < P; ++d) rdisp[d] = rdisp[d - 1] + rcount[d - 1];
    const std::size_t total_recv = static_cast<std::size_t>(rdisp[P - 1] + rcount[P - 1]);

    //capacity check, every rank stops together
    const double over = total_recv > ps.cap ? 1.0 : 0.0;
    if (allreduce_max(comm, over) > 0.0)
        throw std::runtime_error("sort_distributed: a rank would exceed its capacity "
                                 "(rank " + std::to_string(comm.rank) + " needs " +
                                 std::to_string(total_recv) + ", cap " + std::to_string(ps.cap) +
                                 "); raise the capacity margin");

    //exchange each array at a time through a scratch array
    sc.reset(new Scope(PH_EXCH));
    T* sendbuf = pool.alloc<T>(ps.cap);
    T* recvbuf = pool.alloc<T>(ps.cap);
    for (int k = 0; k < nf; ++k) {
        T* f = fields[k];
        for (std::ptrdiff_t i = 0; i < n; ++i) sendbuf[pos[i]] = f[i];
        MPI_Alltoallv(sendbuf, scount.data(), sdisp.data(), mpi_type<T>(),
                      recvbuf, rcount.data(), rdisp.data(), mpi_type<T>(), comm.comm);
        std::copy(recvbuf, recvbuf + total_recv, f);
    }
    pool.release_to_mark();
    ps.n = total_recv;
    if (static_cast<double>(ps.n) > prof().max_n) prof().max_n = static_cast<double>(ps.n);
    std::fill(ps.Er, ps.Er + ps.n, Real<T>::from_double(0.0));   // this is recomputed by update_field

    //the received pieces are each sorted but not merged
    sc.reset(new Scope(PH_SORT));
    sort_by_r2(ps, pool);
    sc.reset();
}

#else  // single rank case (i.e.no mpi)

template <class T> void sort_distributed(ParticlesSoA<T>& ps, MemoryPool& pool, const Comm& comm) {
    (void)comm;
    Scope s(PH_SORT);
    sort_by_r2(ps, pool);
}

#endif

template void sort_distributed<double>(ParticlesSoA<double>&, MemoryPool&, const Comm&);
template void sort_distributed<float>(ParticlesSoA<float>&, MemoryPool&, const Comm&);
template void sort_distributed<bf16>(ParticlesSoA<bf16>&, MemoryPool&, const Comm&);

}
