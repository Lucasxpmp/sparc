#pragma once
#include <vector>
#ifdef SPARC_MPI
#include <mpi.h>
#endif

// everything is no op if DSPARC_MPI isnt used
namespace sparc {

struct Comm {
    int rank = 0;
    int size = 1;
#ifdef SPARC_MPI
    MPI_Comm comm = MPI_COMM_WORLD;
#endif
    bool root() const { return rank == 0; }
};

class MpiEnv {
public:
    MpiEnv(int& argc, char**& argv) {
#ifdef SPARC_MPI
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &comm_.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &comm_.size);
#else
        (void)argc; (void)argv;
#endif
    }
    ~MpiEnv() {
#ifdef SPARC_MPI
        MPI_Finalize();
#endif
    }
    MpiEnv(const MpiEnv&) = delete;
    MpiEnv& operator=(const MpiEnv&) = delete;
    const Comm& comm() const { return comm_; }
private:
    Comm comm_;
};

// sum over all ranks, result on every rank.
inline double allreduce_sum(const Comm& c, double v) {
#ifdef SPARC_MPI
    if (c.size == 1 ) return v;
    double out = 0.0;
    MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_SUM, c.comm);
    return out;
#else
    (void)c; return v;
#endif
}

// max over all ranks
inline double allreduce_max(const Comm& c, double v) {
#ifdef SPARC_MPI
    if (c.size ==1 ) return v;
    double out = 0.0;
    MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_MAX, c.comm);
    return out;
#else
    (void)c; return v;
#endif
}

// min
inline double allreduce_min(const Comm& c, double v) {
#ifdef SPARC_MPI
    if (c.size == 1) return v;
    double out = 0.0;
    MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_MIN, c.comm);
    return out;
#else
    (void)c; return v;
#endif
}


// sum of v over all LOWER ranks (which in turn is 0 for rank 0..)
inline double exscan_sum(const Comm& c, double v) {
#ifdef SPARC_MPI
    if (c.size == 1 ) return 0.0;
    double out = 0.0;
    MPI_Exscan(&v, &out, 1, MPI_DOUBLE, MPI_SUM, c.comm);
    return c.rank == 0 ? 0.0 : out;   // Exscan leaves rank 0 undefined
#else
    (void)c; (void)v; return 0.0;
#endif
}

inline void abort_all(const Comm& c, int code) {
#ifdef SPARC_MPI
    if (c.size > 1) MPI_Abort(c.comm, code);
#endif
    (void)c; (void)code;
}

inline void gather_to_root(const Comm& c, const std::vector<double>& local, std::vector<double>& out) {
#ifdef SPARC_MPI
    if (c.size == 1) { out = local; return; }
    const int n = static_cast<int>(local.size());
    std::vector<int> counts(c.size, 0), displs(c.size, 0);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, c.comm);
    if (c.rank == 0) {
        for (int r = 1; r < c.size; ++r) displs[r] = displs[r - 1] + counts[r - 1];
        out.resize(static_cast<std::size_t>(displs[c.size - 1] + counts[c.size - 1]));
    }
    MPI_Gatherv(local.data(), n, MPI_DOUBLE, out.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, c.comm);
#else
    (void)c; out = local;
#endif
}
}
