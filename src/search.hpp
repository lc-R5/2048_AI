// search.hpp - expectimax search on top of the trained network.
//
// The network player scores each move as: points now + V(afterstate).
// The search player looks further: after each of its moves it considers every
// tile the game could add (each empty cell, a 2 with p = 0.9 or a 4 with
// p = 0.1, divided by the number of empty cells), finds its best next move
// for each, and averages the results weighted by their probability.
//   "max"      = on our turn, take the best move
//   "expected" = on the game's turn, take the probability-weighted average
//
// depth = how many of our moves it looks at:
//   1 -> same as the network player
//   2 -> this move, every possible tile, our next move
//   3 -> one more round, ...
// A branch whose probability falls below `cutoff` (default 0.01%) is not
// explored further: the network's value is used there instead.
// Crowded boards: when the board has `deep_empty` or fewer empty cells, the
// search looks one move further. Such boards are the dangerous ones, and with
// few empty cells there are few possible tiles, so the extra move is cheap.
// Late game: when the tiles on the board add up to `deep_sum` or more (e.g.
// 28672 = 16384+8192+4096), the search looks one more move further. This adds
// to the crowded-board move, so a crowded late board gets both.
// Tile downgrading (optional): the network has rarely seen boards with very
// large tiles. When a board scored by the network holds a tile of exponent
// `downgrade_from` or more (14 = 16384) and some value from 2048 up to its
// largest tile is missing (a "gap"), every tile above the gap moves down one
// step before the network scores it. Example: 16384 4096 2048 with no 8192:
// the gap is 8192, so the 16384 is scored as an 8192. Because the gap's value is absent, no two tiles
// become equal or stop being equal, so the same merges and moves stay possible.
#pragma once
#include <unordered_map>

#include "board.hpp"
#include "ntuple.hpp"
#include "policies.hpp"

namespace g2048 {

class ExpectimaxPolicy : public Policy {
public:
    ExpectimaxPolicy(const NTupleNetwork& net, int depth, double cutoff, int deep_empty = -1,
                     int downgrade_from = -1, uint32_t deep_sum = 0)
        : net_(net), depth_(depth < 1 ? 1 : depth), cutoff_(cutoff), deep_empty_(deep_empty),
          downgrade_from_(downgrade_from), deep_sum_(deep_sum) {}

    // Smallest missing exponent from 11 (2048) up to the largest tile; every
    // tile above it moves down one step. Unchanged if there is no such gap.
    static Board downgrade(Board b) {
        const int top = max_exponent(b);
        int present = 0;
        for (int i = 0; i < 16; ++i) present |= 1 << get_cell(b, i);
        int gap = -1;
        for (int e = 11; e < top; ++e)
            if (!(present & (1 << e))) { gap = e; break; }
        if (gap < 0) return b;
        for (int i = 0; i < 16; ++i) {
            const int e = get_cell(b, i);
            if (e > gap) b = set_cell(b, i, e - 1);
        }
        return b;
    }

    int choose(Board b) override {
        cache_.clear();  // the memory of scored boards is kept for one decision only
        int depth = count_empty(b) <= deep_empty_ ? depth_ + 1 : depth_;
        if (deep_sum_ > 0) {
            uint32_t sum = 0;
            for (int i = 0; i < 16; ++i) sum += tile_value(get_cell(b, i));
            if (sum >= deep_sum_) ++depth;
        }
        int best = -1;
        double best_total = 0.0;
        for (int d = 0; d < NUM_MOVES; ++d) {
            uint32_t points = 0;
            const Board after = move(b, d, points);
            if (after == b) continue;
            const double total = points + chance_value(after, depth - 1, 1.0);
            if (best == -1 || total > best_total) {
                best = d;
                best_total = total;
            }
        }
        return best;
    }

    uint64_t boards_scored() const { return boards_scored_; }

private:
    // Value of an afterstate: the game adds a random tile, then we play.
    double chance_value(Board after, int moves_left, double prob) {
        if (moves_left == 0 || prob < cutoff_) {
            ++boards_scored_;
            return leaf_value(after);
        }
        const auto key = after;
        if (auto it = cache_.find(key); it != cache_.end() && it->second.moves_left >= moves_left)
            return it->second.value;

        const int empty = count_empty(after);
        double sum = 0.0;
        for (int i = 0; i < 16; ++i) {
            if (get_cell(after, i) != 0) continue;
            const double p2 = 0.9 / empty, p4 = 0.1 / empty;
            sum += p2 * max_value(set_cell(after, i, 1), moves_left, prob * p2);
            sum += p4 * max_value(set_cell(after, i, 2), moves_left, prob * p4);
        }
        cache_[key] = {moves_left, sum};
        return sum;
    }

    // The network's score of a board, with tile downgrading if it is on.
    double leaf_value(Board b) const {
        if (downgrade_from_ > 0 && max_exponent(b) >= downgrade_from_) return net_.value(downgrade(b));
        return net_.value(b);
    }

    // Value of a board on our turn: our best move (0 if the game is over).
    double max_value(Board b, int moves_left, double prob) {
        double best = 0.0;
        bool any = false;
        for (int d = 0; d < NUM_MOVES; ++d) {
            uint32_t points = 0;
            const Board after = move(b, d, points);
            if (after == b) continue;
            const double v = points + chance_value(after, moves_left - 1, prob);
            if (!any || v > best) {
                best = v;
                any = true;
            }
        }
        return best;
    }

    struct Entry {
        int moves_left;
        double value;
    };

    const NTupleNetwork& net_;
    int depth_;
    double cutoff_;
    int deep_empty_;
    int downgrade_from_;
    uint32_t deep_sum_;
    std::unordered_map<Board, Entry> cache_;
    uint64_t boards_scored_ = 0;
};

}  // namespace g2048
