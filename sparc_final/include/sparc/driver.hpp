//init, time loop, energy checks, output.
#pragma once
#include "sparc/config.hpp"
#include "sparc/comm.hpp"

namespace sparc {
// T is the storage type (double/float/bf16)and should return 0 upon success
template <class T> int run(const RunConfig& cfg, const Comm& comm);

}
