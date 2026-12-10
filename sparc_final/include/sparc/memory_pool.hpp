#pragma once
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>
/* Big block of memory allocated once
 * each alloc just hands the next chunk*/


namespace sparc {

class MemoryPool{
public:
    static constexpr std::size_t kAlign = 256;
    // every array must start at an address divisible by 256 to suit gpu

    explicit MemoryPool(std::size_t bytes, bool enabled = true)
      : enabled_(enabled), cap_(round_up(bytes)) {
        if (enabled_) {
            raw_ = ::operator new(cap_ + kAlign);
            base_ = align_up(raw_);
        }
      }

    // here we free the slab (or individual blocks if enabled = false)
    // obviously copying if forbidden since that would free the same addresses twicefold
    ~MemoryPool() {
        if (enabled_) ::operator delete(raw_);
        else for (auto& b : blocks_) ::operator delete(b.raw);
    }
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    // alloc,
    // on: head marks how much is under use, new arrays start as base + head
    // off: each call gets its own operator new (cost we wish to compare against)
    // peak reports peak memory
    template <class T> T* alloc(std::size_t n) {
        const std::size_t bytes = round_up(n * sizeof(T));
        ++n_alloc_;
        unsigned char* p;
        if (enabled_) {
          if (head_ + bytes > cap_) throw std::bad_alloc();
          p = base_ + head_;
        }
        else {
          void* raw = ::operator new(bytes + kAlign);
          blocks_.push_back({raw, bytes});
          p = align_up(raw);
        }
        head_ += bytes;
        if (head_ > peak_) peak_ = head_;
        return reinterpret_cast<T*>(p);
    }

    void mark() { mark_head_ = head_; mark_blocks_ = blocks_.size();}
    void release_to_mark() {
      if (!enabled_) {
        for (std::size_t i = mark_blocks_; i <blocks_.size(); ++i) ::operator delete(blocks_[i].raw);
        blocks_.resize(mark_blocks_);
      }
      head_ = mark_head_;
    }

    bool        enabled()     const {return enabled_;}
    std::size_t capacity()    const {return cap_;}
    std::size_t used()        const {return head_;}
    std::size_t peak()        const {return peak_;}
    std::size_t alloc_calls() const {return n_alloc_;}

private:
    struct Block { void* raw; std::size_t bytes;};
    static std::size_t round_up(std::size_t b) {return (b + kAlign - 1) & ~(kAlign - 1);} //round up to multiple of 256
    static unsigned char* align_up(void* p) {
      return reinterpret_cast<unsigned char*>(
          (reinterpret_cast<std::uintptr_t>(p) + kAlign - 1) & ~std::uintptr_t(kAlign - 1)
          );
    }

    bool enabled_;
    std::size_t cap_;
    void* raw_ = nullptr;
    unsigned char* base_ = nullptr;
    std::size_t head_ = 0, peak_ = 0, mark_head_ = 0, n_alloc_ = 0;
    std::vector<Block> blocks_;
    std::size_t mark_blocks_ = 0;
};

}
