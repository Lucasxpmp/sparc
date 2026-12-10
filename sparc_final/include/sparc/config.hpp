#pragma once
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace sparc {
// namespace needed to avoid clashes with other libraries
enum class Precision { FP64, FP32, BF16 };
enum class Accum     { Default, Native, Kahan, DoubleFloat };
enum class EnergyMode { Shell, Exact };

struct RunConfig {
  std::string input_file;
  // same meaning as the old -p -s -e -n flags
  bool save_positions   = false;
  bool save_sim_data    = true;
  bool save_energy_dist = false;
  bool no_save          = false;
  // the flags below were not present in previous versions
  Precision  precision = Precision::FP64;
  Accum      accum     = Accum::Default;
  bool       mempool   = true;
  long       pool_mb   = 0;
  EnergyMode energy    = EnergyMode::Shell;
  bool       help      = false;
};

inline const  char* name(Precision p) {
  switch (p) { case Precision::FP64: return "fp64"; case Precision::FP32: return "fp32"; default: return "bf16";}
}

inline const char* name(Accum a) {
  switch (a) { case Accum::Native: return "native"; case Accum::Kahan: return "kahan";
               case Accum::DoubleFloat: return "df"; default: return "default"; }
}

inline const char* name (EnergyMode e) { return e == EnergyMode::Shell ? "shell" : "exact"; }

inline void print_usage(const char* prog) {  //here prog is the program binary name
  std::cout <<
  "Usage: " << prog << " <input_file> [options]\n"
  "  -p  save particle positions      -s  save simulation data (default)\n"
  "  -e  save energy distribution     -n  save nothing\n"
  "  --precision=fp64|fp32|bf16       storage type            (default fp64)\n"
  "  --accum=native|kahan|df          accumulation policy     (default: native for fp64, kahan otherwise)\n"
  "  --mempool=on|off                 memory pool allocator         (default on)\n"
  "  --pool-mb=<N>                    memory pool size in MB        (default: computed)\n"
  "  --energy=shell|exact             energy model            (default shell)\n"
  "  -h, --help\n";
}

// meant to return false and stop main in case of parse error
inline bool parse_args(int argc, char** argv, RunConfig& c) {
  auto value_of = [](const std::string& a, const char* key, std::string& out) {
      const std::string k = std::string(key) + "=";
      if (a.compare(0, k.size(), k) != 0) return false;
      out = a.substr(k.size()); return true;
  };
  for (int i = 1; i < argc; ++i) {  // starts at 1 since argv[0] is the program name
      const std::string a = argv[i];
      std::string v;

      if (a == "-h" || a == "--help") c.help             = true;
      else if (a == "-p")             c.save_positions   = true;
      else if (a == "-s")             c.save_sim_data    = true;
      else if (a == "-e")             c.save_energy_dist = true;
      else if (a == "-n")             c.no_save          = true;

      // the aim here is to check every key=value option and translate into the enum/value
      // errors raised if something is misstyped
      else if (value_of(a, "--precision", v)) {
        if      (v == "fp64") c.precision = Precision::FP64;
        else if (v == "fp32") c.precision = Precision::FP32;
        else if (v == "bf16") c.precision = Precision::BF16;
        else    { std::cerr << "bad --precision: " << v << "\n"; return false; }
      }
      else if (value_of(a, "--accum", v)) {
        if       (v == "native") c.accum = Accum::Native;
        else if  (v == "kahan")  c.accum = Accum::Kahan;
        else if  (v == "df")     c.accum = Accum::DoubleFloat;
        else     { std::cerr << "bad --accum: " << v << "\n"; return false; }
      }
      else if (value_of(a, "--mempool", v)) {
        if       (v == "on")  c.mempool = true;
        else if  (v == "off") c.mempool = false;
        else     { std::cerr << "bad --mempool " << v << "\n"; return false; }
      }
      else if (value_of(a, "--pool-mb", v)) {
          char* end = nullptr;
          c.pool_mb = std::strtol(v.c_str(), &end, 10);
          if (v.empty() || *end != '\0' || c.pool_mb < 0) { std::cerr << "bad --pool-mb " << v << "\n"; return false; }
      }
      else if (value_of(a, "--energy", v)) {
        if      (v == "shell") c.energy = EnergyMode::Shell;
        else if (v == "exact") c.energy = EnergyMode::Exact;
        else { std::cerr << "bad --energy: " << v << "\n"; return false; }
      }
      // first argument that doesnt start with "-" should, or is expected to be, the input_file.
      // otherwise an error is raised to avoid further problems
      else if (!a.empty() && a[0] != '-' && c.input_file.empty()) c.input_file = a;
      else { std::cerr << "unknown argument: " << a << "\n"; return false; }
  }
  // Default program, if accum isnt chosen we choose it via precision
  // i.e. fp64 gives native and kahan leads to the others (fp32 and bf16)
  // since fp64
  if (c.no_save) c.save_sim_data = c.save_positions = c.save_energy_dist = false;
  if (c.accum == Accum::Default)
      c.accum = (c.precision == Precision::FP64) ? Accum::Native : Accum::Kahan;
  // the need for an input is ignored if the user uses --help. self explanatory
  if (!c.help && c.input_file.empty()) { std::cerr << "missing <input_file> \n"; return false; }
  return true;
}

}
