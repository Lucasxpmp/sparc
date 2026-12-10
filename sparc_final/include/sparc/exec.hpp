#pragma once
#include <cstddef>
#include <execution>
#include <iterator>

namespace sparc {

// the exec policy should be chosen at compiletime, since CMake defines SPARC_EXEC_GPU / SPARC_EXEC_MULTICORE,
#if defined(SPARC_EXEC_GPU) || defined(SPARC_EXEC_MULTICORE)
inline constexpr auto policy = std::execution::par_unseq;
#else
inline constexpr auto policy = std::execution::seq;
#endif

// the iterator follows an integer i, so std::for_each(policy, Index(0), Index(n), f)
// calls f(i) for i = 0..n-1. Should hold no memory
class Index {
public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type        = std::ptrdiff_t;
    using difference_type   = std::ptrdiff_t;
    using pointer           = const std::ptrdiff_t*;
    using reference         = std::ptrdiff_t;

    Index() = default;
    explicit Index(std::ptrdiff_t i) : i_(i) {}

    reference operator*() const { return i_; }
    reference operator[](difference_type k) const { return i_ + k; }

    Index& operator++()    { ++i_; return *this; }
    Index  operator++(int) { Index t = *this; ++i_; return t; }
    Index& operator--()    { --i_; return *this; }
    Index  operator--(int) { Index t = *this; --i_; return t; }
    Index& operator+=(difference_type k) { i_ += k; return *this; }
    Index& operator-=(difference_type k) { i_ -= k; return *this; }
    friend Index operator+(Index a, difference_type k) { return a += k; }
    friend Index operator+(difference_type k, Index a) { return a += k; }
    friend Index operator-(Index a, difference_type k) { return a -= k; }
    friend difference_type operator-(Index a, Index b) { return a.i_ - b.i_; }

    friend bool operator==(Index a, Index b) { return a.i_ == b.i_; }
    friend bool operator!=(Index a, Index b) { return a.i_ != b.i_; }
    friend bool operator< (Index a, Index b) { return a.i_ <  b.i_; }
    friend bool operator> (Index a, Index b) { return a.i_ >  b.i_; }
    friend bool operator<=(Index a, Index b) { return a.i_ <= b.i_; }
    friend bool operator>=(Index a, Index b) { return a.i_ >= b.i_; }

private:
    std::ptrdiff_t i_ = 0;
};

}
