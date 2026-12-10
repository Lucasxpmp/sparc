#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "sparc/macros.hpp"

namespace sparc {

struct bf16 {
    std::uint16_t bits;

    bf16() = default;
    template <class U, class = typename std::enable_if<std::is_arithmetic<U>::value>::type>
    SPARC_HD bf16(U v) : bits(from_float(static_cast<float>(v))) {}

    SPARC_HD operator float() const {
        const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }

    SPARC_HD bf16& operator+=(float r) { *this = bf16(static_cast<float>(*this) + r); return *this; }
    SPARC_HD bf16& operator-=(float r) { *this = bf16(static_cast<float>(*this) - r); return *this; }
    SPARC_HD bf16& operator*=(float r) { *this = bf16(static_cast<float>(*this) * r); return *this; }
    SPARC_HD bf16& operator/=(float r) { *this = bf16(static_cast<float>(*this) / r); return *this; }

    SPARC_HD static std::uint16_t from_float(float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, sizeof u);
        if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<std::uint16_t>(u >> 16);
    }
};

static_assert(sizeof(bf16) == 2, "bf16 must be 2 bytes");

}
