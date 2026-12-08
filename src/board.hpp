// board.hpp - the 2048 game engine on a 64-bit "bitboard".
//
// Layout: 16 cells x 4 bits. Cell i = 4*row + col (row 0 = top, col 0 = left)
// lives in bits [4i, 4i+3] and stores the tile's exponent:
//   0 = empty, 1 = 2, 2 = 4, 3 = 8, ..., 11 = 2048, 12 = 4096, 15 = 32768.
// A row is 16 bits, so every possible row (65,536 of them) is precomputed once
// in lookup tables, and a move is 4 table lookups instead of a loop.
//
// Rules follow the original game (github.com/gabrielecirulli/2048, the code
// behind play2048.co):
//   - a move slides every tile in one direction; two equal tiles merge into one,
//     and a tile created by a merge cannot merge again in the same move;
//   - merging two tiles adds the new tile's value to the score;
//   - a move that changes nothing is invalid: it is never played;
//   - after each valid move one tile appears on a uniformly random empty cell:
//     a 2 with probability 0.9, a 4 with probability 0.1;
//   - a game starts with two random tiles and ends when no move is valid.
// Limitation: 4 bits cap tiles at 32768 (exponent 15); two 32768s never merge.
//
// Vocabulary used across the project:
//   afterstate = the board right after a move, before the random tile appears.
//   move()  -> gives the afterstate (deterministic)
//   spawn() -> adds the random tile (chance)
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>

#include "rng.hpp"

namespace g2048 {

using Board = uint64_t;
using Row = uint16_t;

// Same numbering as the original game's code: 0 up, 1 right, 2 down, 3 left.
enum Move : int { UP = 0, RIGHT = 1, DOWN = 2, LEFT = 3 };
constexpr int NUM_MOVES = 4;
constexpr const char* MOVE_NAMES[NUM_MOVES] = {"up", "right", "down", "left"};
constexpr int MAX_EXPONENT = 15;

namespace detail {

inline Row reverse_row(Row r) {
    return static_cast<Row>(((r & 0x000F) << 12) | ((r & 0x00F0) << 4) |
                            ((r & 0x0F00) >> 4) | ((r & 0xF000) >> 12));
}

struct Tables {
    std::array<Row, 65536> left{};
    std::array<Row, 65536> right{};
    std::array<uint32_t, 65536> score_left{};
    std::array<uint32_t, 65536> score_right{};

    Tables() {
        for (uint32_t r = 0; r < 65536; ++r) {
            int line[4] = {static_cast<int>(r & 0xF), static_cast<int>((r >> 4) & 0xF),
                           static_cast<int>((r >> 8) & 0xF), static_cast<int>((r >> 12) & 0xF)};
            int out[4] = {0, 0, 0, 0};
            bool merged[4] = {false, false, false, false};
            int pos = 0;
            uint32_t score = 0;
            // Slide toward column 0 ("left"), merging each tile at most once.
            for (int i = 0; i < 4; ++i) {
                const int t = line[i];
                if (t == 0) continue;
                if (pos > 0 && out[pos - 1] == t && !merged[pos - 1] && t < MAX_EXPONENT) {
                    out[pos - 1] = t + 1;
                    merged[pos - 1] = true;
                    score += 1u << (t + 1);
                } else {
                    out[pos++] = t;
                }
            }
            left[r] = static_cast<Row>(out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12));
            score_left[r] = score;
        }
        for (uint32_t r = 0; r < 65536; ++r) {
            const Row rev = reverse_row(static_cast<Row>(r));
            right[r] = reverse_row(left[rev]);
            score_right[r] = score_left[rev];
        }
    }
};

// Built once before main(). Do not use the engine from other static initializers.
inline const Tables TABLES{};

inline Board move_rows(Board b, const std::array<Row, 65536>& table,
                       const std::array<uint32_t, 65536>& scores, uint32_t& score) {
    Board result = 0;
    score = 0;
    for (int i = 0; i < 4; ++i) {
        const Row row = static_cast<Row>((b >> (16 * i)) & 0xFFFF);
        result |= static_cast<Board>(table[row]) << (16 * i);
        score += scores[row];
    }
    return result;
}

}  // namespace detail

// Mirror the board along its main diagonal: cell (r, c) <-> cell (c, r).
inline Board transpose(Board x) {
    const Board a1 = x & 0xF0F00F0FF0F00F0FULL;
    const Board a2 = x & 0x0000F0F00000F0F0ULL;
    const Board a3 = x & 0x0F0F00000F0F0000ULL;
    const Board a = a1 | (a2 << 12) | (a3 >> 12);
    const Board b1 = a & 0xFF00FF0000FF00FFULL;
    const Board b2 = a & 0x00FF00FF00000000ULL;
    const Board b3 = a & 0x00000000FF00FF00ULL;
    return b1 | (b2 >> 24) | (b3 << 24);
}

// The afterstate of playing `dir` on `b`; `score` gets the points of the merges.
// If the result equals `b`, the move is invalid.
inline Board move(Board b, int dir, uint32_t& score) {
    using namespace detail;
    switch (dir) {
        case LEFT:  return move_rows(b, TABLES.left, TABLES.score_left, score);
        case RIGHT: return move_rows(b, TABLES.right, TABLES.score_right, score);
        case UP:    return transpose(move_rows(transpose(b), TABLES.left, TABLES.score_left, score));
        case DOWN:  return transpose(move_rows(transpose(b), TABLES.right, TABLES.score_right, score));
        default:    score = 0; return b;
    }
}

inline Board move(Board b, int dir) {
    uint32_t unused;
    return move(b, dir, unused);
}

inline int get_cell(Board b, int i) { return static_cast<int>((b >> (4 * i)) & 0xF); }

inline Board set_cell(Board b, int i, int exponent) {
    return (b & ~(Board{0xF} << (4 * i))) | (static_cast<Board>(exponent) << (4 * i));
}

inline int count_empty(Board b) {
    b |= (b >> 2);
    b |= (b >> 1);
    return std::popcount(~b & 0x1111111111111111ULL);
}

inline int max_exponent(Board b) {
    int m = 0;
    for (int i = 0; i < 16; ++i) m = std::max(m, get_cell(b, i));
    return m;
}

inline uint32_t tile_value(int exponent) { return exponent == 0 ? 0 : 1u << exponent; }

// Bit d is set when move d is valid.
inline int valid_moves(Board b) {
    int mask = 0;
    for (int d = 0; d < NUM_MOVES; ++d)
        if (move(b, d) != b) mask |= 1 << d;
    return mask;
}

inline bool is_over(Board b) { return valid_moves(b) == 0; }

// Put a random tile on a random empty cell, as the game does after a valid move.
inline Board spawn(Board b, Rng& rng) {
    int k = count_empty(b);
    if (k == 0) return b;
    k = static_cast<int>(rng.below(static_cast<uint32_t>(k)));
    const Board tile = (rng.below(10) == 0) ? 2 : 1;  // 4 with p = 0.1, else 2
    for (int i = 0; i < 16; ++i) {
        if (get_cell(b, i) == 0 && k-- == 0) return b | (tile << (4 * i));
    }
    return b;  // unreachable
}

// A whole game: board, score, move count and its own random tiles.
struct Game {
    Board board = 0;
    uint64_t score = 0;
    uint32_t moves = 0;
    Rng rng;

    explicit Game(uint64_t seed) : rng(seed) { board = spawn(spawn(0, rng), rng); }

    // Plays `dir`; returns false (and changes nothing) if the move is invalid.
    bool play(int dir) {
        uint32_t s = 0;
        const Board after = move(board, dir, s);
        if (after == board) return false;
        score += s;
        board = spawn(after, rng);
        ++moves;
        return true;
    }

    bool over() const { return is_over(board); }
    uint32_t max_tile() const { return tile_value(max_exponent(board)); }
};

inline std::string to_string(Board b) {
    std::string s;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const int e = get_cell(b, 4 * r + c);
            std::string cell = e ? std::to_string(tile_value(e)) : ".";
            s += std::string(6 - cell.size(), ' ') + cell;
        }
        s += '\n';
    }
    return s;
}

}  // namespace g2048
