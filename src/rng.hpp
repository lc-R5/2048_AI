// rng.hpp - small portable random number generator (xoshiro256**).
//
// Why not <random>? std::uniform_int_distribution gives different numbers on
// different compilers, so "seed 42" would be a different game on another
// machine. This generator gives the same sequence everywhere, which keeps the
// fixed-seed evaluations comparable across computers and versions.
#pragma once
#include <bit>
#include <cstdint>

namespace g2048 {

class Rng {
public:
    explicit Rng(uint64_t seed = 0) {
        uint64_t x = seed;
        for (auto& v : s_) v = splitmix64(x);
    }

    uint64_t next() {
        const uint64_t result = std::rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return result;
    }

    // Integer in [0, n). Multiply-shift on 32 bits; the bias (n / 2^32) is negligible.
    uint32_t below(uint32_t n) {
        return static_cast<uint32_t>(((next() >> 32) * static_cast<uint64_t>(n)) >> 32);
    }

    // Double in [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint64_t s_[4];
};

}  // namespace g2048
