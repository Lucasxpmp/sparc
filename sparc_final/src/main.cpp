#include <exception>
#include <iostream>
#include <new>
#include "sparc/config.hpp"
#include "sparc/bf16.hpp"
#include "sparc/driver.hpp"

int main(int argc, char** argv) {

  sparc::MpiEnv env(argc, argv);
  const sparc::Comm& comm = env.comm();

  sparc::RunConfig cfg;
  if (!sparc::parse_args(argc, argv, cfg)) { if (comm.root()) sparc::print_usage(argv[0]); return 1; }
  if (cfg.help) { if (comm.root()) sparc::print_usage(argv[0]); return 0; }

#if defined(SPARC_EXEC_GPU)
  const char* exec_name = "gpu";
#elif defined(SPARC_EXEC_MULTICORE)
  const char* exec_name = "multicore";
#else
  const char* exec_name = "serial";
#endif
#if defined(SPARC_EXEC_GPU) || defined(SPARC_EXEC_MULTICORE)
  const bool parallel_scan = true;
#else
  const bool parallel_scan = false;
#endif


  if (comm.root())
    std::cout << "input     : " << cfg.input_file << "\n"
              << "exec      : " << exec_name << "\n"
              << "ranks     : " << comm.size << "\n"
              << "precision : " << sparc::name(cfg.precision) << "\n"
              << "accum     : " << sparc::name(cfg.accum)
              << (parallel_scan && cfg.accum == sparc::Accum::Kahan ? " (charge scan: double-float, positions: Kahan)" : "") << "\n"
              << "mempool   : " << (cfg.mempool ? "on" : "off") << "\n"
              << "energy    : " << sparc::name(cfg.energy) << "\n";

  const std::string where = comm.size > 1 ? "rank " + std::to_string(comm.rank) + ": " : "";
  try {
    switch (cfg.precision) {
      case sparc::Precision::FP64: return sparc::run<double>(cfg, comm);
      case sparc::Precision::FP32: return sparc::run<float>(cfg, comm);
      case sparc::Precision::BF16: return sparc::run<sparc::bf16>(cfg, comm);
    }
  } catch (const std::bad_alloc&) {
    std::cerr << where << "error: out of memory: the memory pool (--pool-mb) or the system memory is too small for this run\n";
  } catch (const std::exception& e) {
    std::cerr << where << "error: " << e.what() << "\n";
  }
  sparc::abort_all(comm, 1);
  return 1;
}
