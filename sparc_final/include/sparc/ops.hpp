#pragma once
#include <cmath>
#include <cstddef>
#include "sparc/accum.hpp"
#include "sparc/macros.hpp"
#include "sparc/real.hpp"

// decided to keep the class per stage approach we had for the CUDA interaction
// i -> operator()(i)
//

namespace sparc {

//dist r2[i]
template <class T> struct R2Op {
    using C = typename Real<T>::compute_t;
    const T *x, *y, *z;
    T* r2;
    SPARC_HD void operator()(std::ptrdiff_t i) const {
        const C xi = x[i], yi = y[i], zi = z[i];
        r2[i] = T(xi * xi + yi * yi + zi * zi);
    }
};

// field via coulomb from the charge strictly inside (own charge excluded)
template <class T> struct FieldOp {
    using C = typename Real<T>::compute_t;
    const T *q, *q_enc, *r2;
    T* Er;
    C q0 = C(1);
    SPARC_HD void operator()(std::ptrdiff_t i) const {
        const C r = r2[i];
        Er[i] = (r > C(1e-30)) ? T(q0 * (C(q_enc[i]) - C(q[i])) / r) : T(C(0));
    }
};

// charge as a double-float element for the scan, the scan operator, and the final rounding to T
template <class T> struct ToDfOp {
    using C = typename Real<T>::compute_t;
    SPARC_HD DF<C> operator()(T v) const { return DF<C>{C(v), C(0)}; }
};
template <class T> struct DfAddOp {
    using C = typename Real<T>::compute_t;
    SPARC_HD DF<C> operator()(DF<C> a, DF<C> b) const { return df_add(a, b); }
};
template <class T> struct DfFinishOp {
    using C = typename Real<T>::compute_t;
    const DF<C>* s;
    T* q_enc;
    DF<C> offset;
    SPARC_HD void operator()(std::ptrdiff_t i) const { q_enc[i] = T(df_add(s[i], offset).hi); }
};

// velocity kick + position updates (can we use Kahan here?)
template <class T> struct AdvanceOp {
    using C = typename Real<T>::compute_t;
    T *x, *y, *z, *vx, *vy, *vz;
    const T* Er;
    C dt, qom;
    SPARC_HD void operator()(std::ptrdiff_t i) const {
        const C xi = x[i], yi = y[i], zi = z[i];
        const C r = std::sqrt(xi * xi + yi * yi + zi * zi);
        if (r > C(1e-15)) {          // in case a particle is at the origin this should stay
            const C inv_r = C(1.0) / r;
            const C accel = qom * C(Er[i]);
            vx[i] = T(C(vx[i]) + dt * accel * xi * inv_r);
            vy[i] = T(C(vy[i]) + dt * accel * yi * inv_r);
            vz[i] = T(C(vz[i]) + dt * accel * zi * inv_r);
        }
        x[i] = T(xi + dt * C(vx[i]));
        y[i] = T(yi + dt * C(vy[i]));
        z[i] = T(zi + dt * C(vz[i]));
    }
};

// same, with the position update carried out through Kahan (cx, cy, cz hold the compensation)
template <class T> struct AdvanceKahanOp {
    using C = typename Real<T>::compute_t;
    T *x, *y, *z, *vx, *vy, *vz, *cx, *cy, *cz, *cvx, *cvy, *cvz;
    const T* Er;
    C dt, qom;
    SPARC_HD void operator()(std::ptrdiff_t i) const {
        const C xi = x[i], yi = y[i], zi = z[i];
        const C r = std::sqrt(xi * xi + yi * yi + zi * zi);
        if (r > C(1e-15)) {
            const C inv_r = C(1.0) / r;
            const C accel = qom * C(Er[i]);
            if (cvx != nullptr) {
                Kahan<T>::add(vx[i], cvx[i], T(dt * accel * xi * inv_r));
                Kahan<T>::add(vy[i], cvy[i], T(dt * accel * yi * inv_r));
                Kahan<T>::add(vz[i], cvz[i], T(dt * accel * zi * inv_r));
            } else {
                vx[i] = T(C(vx[i]) + dt * accel * xi * inv_r);
                vy[i] = T(C(vy[i]) + dt * accel * yi * inv_r);
                vz[i] = T(C(vz[i]) + dt * accel * zi * inv_r);
            }
        }
        Kahan<T>::add(x[i], cx[i], T(dt * C(vx[i])));
        Kahan<T>::add(y[i], cy[i], T(dt * C(vy[i])));
        Kahan<T>::add(z[i], cz[i], T(dt * C(vz[i])));
    }
};

// kinetic energy of any given particle i
template <class T> struct KineticOp {
    using C = typename Real<T>::compute_t;
    const T *q, *vx, *vy, *vz;
    C iqom;
    C q0 = C(1);
    SPARC_HD double operator()(std::ptrdiff_t i) const {
        const C a = vx[i], b = vy[i], c = vz[i];
        const C v2 = a * a + b * b + c * c;
        return static_cast<double>(C(0.5) * std::fabs(iqom * q0 * C(q[i])) * v2);
    }
};

// shell model, O(N) (kinetic + potential energy of particle i from the charge inside its radius)
// decided to keep KinecticOp for the Pairwise
template <class T> struct ShellEnergyOp {
    using C = typename Real<T>::compute_t;
    const T *q, *vx, *vy, *vz, *q_enc, *r2;
    C iqom;
    C q0 = C(1);
    SPARC_HD double operator()(std::ptrdiff_t i) const {
        const C a = vx[i], b = vy[i], c = vz[i];
        const C v2 = a * a + b * b + c * c;
        const C qi = q[i];
        const C ke = C(0.5) * std::fabs(iqom * q0 * qi) * v2;
        const C r = std::sqrt(C(r2[i]));
        C pe = C(0);
        if (r > C(1e-15)) {
            const C q_inner = C(q_enc[i]) - qi;
            pe = q0 * q0 * (qi * q_inner / r);
        }
        return static_cast<double>(ke + pe);
    }
};

// exact pairwise potential energy, O(N^2) in total since particle i's interaction with all j
template <class T> struct PairwisePEOp {
    using C = typename Real<T>::compute_t;
    const T *x, *y, *z, *q;
    std::ptrdiff_t n;
    C q0 = C(1);
    SPARC_HD double operator()(std::ptrdiff_t i) const {
        const C xi = x[i], yi = y[i], zi = z[i], qi = q[i];
        double pe = 0.0;
        for (std::ptrdiff_t j = 0; j < n; ++j) {
            if (j != i) {
                const C dx = xi - C(x[j]), dy = yi - C(y[j]), dz = zi - C(z[j]);
                const C rij = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (rij > C(1e-15))
                    pe += static_cast<double>(qi * C(q[j]) / rij);
            }
        }
        return 0.5 * pe * static_cast<double>(q0) * static_cast<double>(q0);                                // 0.5 here cause each pair is counted twice
    }
};

}
