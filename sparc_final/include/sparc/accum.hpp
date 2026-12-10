#pragma once
#include "sparc/macros.hpp"
// accumulation policies file
namespace sparc {

//TwoSum: s + e == a + b (6 flops).
template <class T> SPARC_HD inline void two_sum(T a, T b, T& s, T& e) {
    s = a + b;
    const T bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// FastTwoSum: s + e == a + b; if |a| >= |b| (3 flops).
template <class T> SPARC_HD inline void fast_two_sum(T a, T b, T& s, T& e) {
    s = a + b;
    e = b - (s - a);
}

// double-float: a value stored as hi + lo with |lo| <= ulp(hi)/2, about twice the mantissa
// bits of T (fp32 -> ~48 bits). Used as the element of the parallel scan, which needs a
// way to combine two partial sums (df_add), not only to add one term.
template <class T> struct DF {
    T hi, lo;
};

// DF + DF, accurate version (taken from Joldes, Muller 2017): relative error ~ 3 u^2. here u is the unit round off of T
template <class T> SPARC_HD inline DF<T> df_add(DF<T> x, DF<T> y) {
    T sh, sl, th, tl, vh, vl, zh, zl;
    two_sum(x.hi, y.hi, sh, sl);
    two_sum(x.lo, y.lo, th, tl);
    const T c = sl + th;
    fast_two_sum(sh, c, vh, vl);
    const T w = tl + vl;
    fast_two_sum(vh, w, zh, zl);
    return DF<T>{zh, zl};
}

// Kahan: c carries the part of the last addition that did not fit in s.
// Sequential only (the update depends on the previous one); loses accuracy when a term
// is larger than the running sum
template <class T> struct Kahan {
    SPARC_HD static void add(T& s, T& c, T v) {
        const T y = v - c;
        const T t = s + y;
        c = (t - s) - y;
        s = t;
    }
    SPARC_HD static double value(T s, const T& c) {
        return static_cast<double>(s) - static_cast<double>(c);
    }
};

}
