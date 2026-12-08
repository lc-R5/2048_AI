// policies.hpp - simple hand-written players, used as baselines.
//
// Every learned agent must beat these to count as progress.
//   random : any valid move, uniformly.
//   corner : fixed preference down > left > right > up (keeps big tiles in the
//            bottom-left corner; "up" only when nothing else is valid).
//   greedy : the valid move with the most merge points now; ties go to the
//            corner preference.
#pragma once
#include <string>

#include "board.hpp"

namespace g2048 {

constexpr int CORNER_ORDER[NUM_MOVES] = {DOWN, LEFT, RIGHT, UP};

class Policy {
public:
    virtual ~Policy() = default;
    // Returns the move to play, or -1 if no move is valid.
    virtual int choose(Board b) = 0;
};

class RandomPolicy : public Policy {
public:
    explicit RandomPolicy(uint64_t seed) : rng_(seed ^ 0xA5A5A5A5DEADBEEFULL) {}
    int choose(Board b) override {
        int options[NUM_MOVES];
        int n = 0;
        const int mask = valid_moves(b);
        for (int d = 0; d < NUM_MOVES; ++d)
            if (mask & (1 << d)) options[n++] = d;
        return n ? options[rng_.below(static_cast<uint32_t>(n))] : -1;
    }

private:
    Rng rng_;
};

class CornerPolicy : public Policy {
public:
    int choose(Board b) override {
        for (int d : CORNER_ORDER)
            if (move(b, d) != b) return d;
        return -1;
    }
};

class GreedyPolicy : public Policy {
public:
    int choose(Board b) override {
        int best = -1;
        uint32_t best_score = 0;
        for (int d : CORNER_ORDER) {
            uint32_t s = 0;
            if (move(b, d, s) == b) continue;
            if (best == -1 || s > best_score) {
                best = d;
                best_score = s;
            }
        }
        return best;
    }
};

}  // namespace g2048
