#pragma once
#include "sparc/bf16.hpp"
#include "sparc/macros.hpp"
// mainly helpers for precision


namespace sparc {

template <class T> struct Real;

template <> struct Real<double> {
    using compute_t = double;
    static constexpr bool vel_comp = false;
    SPARC_HD static double from_double(double v) { return v; }
    SPARC_HD static double to_double(double v)   { return v; }
};

template <> struct Real<float> {
    using compute_t = float;
    static constexpr bool vel_comp = false;
    SPARC_HD static float from_double(double v) { return static_cast<float>(v); }
    SPARC_HD static double to_double(float v)   { return static_cast<double>(v); }
};
template <> struct Real<bf16> {
    using compute_t = float;
    static constexpr bool vel_comp = true;
    SPARC_HD static bf16 from_double(double v) { return bf16(static_cast<float>(v)); }
    SPARC_HD static double to_double(bf16 v)   { return static_cast<double>(static_cast<float>(v)); }
};

}
