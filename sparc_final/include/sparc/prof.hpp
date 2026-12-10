#pragma once
#include <chrono>

// host side phase timers, active only when the environment variable SPARC_PROF is set
namespace sparc {

enum Phase { PH_R2, PH_RANGE, PH_HIST, PH_PLACE, PH_EXCH, PH_SORT, PH_FIELD, PH_ADVANCE, PH_ENERGY, PH_COUNT };

struct Prof {
    bool on = false;
    double t[PH_COUNT] = {};
    double max_n = 0.0;
};

inline Prof& prof() {
    static Prof p;
    return p;
}

struct Scope {
    Phase ph;
    std::chrono::steady_clock::time_point t0;
    explicit Scope(Phase p) : ph(p) {
        if (prof().on) t0 = std::chrono::steady_clock::now();
    }
    ~Scope() {
        if (prof().on)
            prof().t[ph] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

}
