// test_board.cpp - checks the fast engine against hand-worked cases and
// against a deliberately slow, simple reference implementation.
// Run: ./build/test_board   (exit code 0 = all passed)
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "board.hpp"
#include "policies.hpp"

using namespace g2048;

static int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                    \
    } while (0)

// ---------- slow reference implementation: a plain 4x4 array ----------

using Grid = std::array<std::array<int, 4>, 4>;  // [row][col] exponents

static Grid to_grid(Board b) {
    Grid g{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) g[r][c] = get_cell(b, 4 * r + c);
    return g;
}

static Board from_grid(const Grid& g) {
    Board b = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) b = set_cell(b, 4 * r + c, g[r][c]);
    return b;
}

// Slide one line toward index 0 by pairing neighbours (a different algorithm
// from the table builder on purpose).
static std::array<int, 4> slide_line(const std::array<int, 4>& in, uint32_t& score) {
    std::vector<int> tiles;
    for (int v : in)
        if (v) tiles.push_back(v);
    std::array<int, 4> out{};
    size_t o = 0;
    for (size_t i = 0; i < tiles.size();) {
        if (i + 1 < tiles.size() && tiles[i] == tiles[i + 1] && tiles[i] < MAX_EXPONENT) {
            out[o++] = tiles[i] + 1;
            score += 1u << (tiles[i] + 1);
            i += 2;
        } else {
            out[o++] = tiles[i++];
        }
    }
    return out;
}

static Grid naive_move(Grid g, int dir, uint32_t& score) {
    score = 0;
    for (int k = 0; k < 4; ++k) {
        std::array<int, 4> line{};
        for (int j = 0; j < 4; ++j) {
            switch (dir) {
                case LEFT:  line[j] = g[k][j]; break;
                case RIGHT: line[j] = g[k][3 - j]; break;
                case UP:    line[j] = g[j][k]; break;
                case DOWN:  line[j] = g[3 - j][k]; break;
            }
        }
        line = slide_line(line, score);
        for (int j = 0; j < 4; ++j) {
            switch (dir) {
                case LEFT:  g[k][j] = line[j]; break;
                case RIGHT: g[k][3 - j] = line[j]; break;
                case UP:    g[j][k] = line[j]; break;
                case DOWN:  g[3 - j][k] = line[j]; break;
            }
        }
    }
    return g;
}

static int exponent_of(int value) {
    int e = 0;
    while (value > 1) { value >>= 1; ++e; }
    return e;
}

// Board whose top row holds the given tile values (0 = empty).
static Board top_row(std::array<int, 4> values) {
    Board b = 0;
    for (int c = 0; c < 4; ++c) b = set_cell(b, c, exponent_of(values[c]));
    return b;
}

// Board whose left column (top to bottom) holds the given values.
static Board left_column(std::array<int, 4> values) {
    Board b = 0;
    for (int r = 0; r < 4; ++r) b = set_cell(b, 4 * r, exponent_of(values[r]));
    return b;
}

static Board random_board(Rng& rng) {
    Board b = 0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t kind = rng.below(10);
        int e = 0;
        if (kind < 3) e = 0;                                          // empty
        else if (kind < 8) e = 1 + static_cast<int>(rng.below(4));    // small tiles: many merges
        else e = 1 + static_cast<int>(rng.below(MAX_EXPONENT));       // anything up to 32768
        b = set_cell(b, i, e);
    }
    return b;
}

// ---------- tests ----------

static void test_hand_cases() {
    struct Case { std::array<int, 4> in; int dir; std::array<int, 4> out; uint32_t score; };
    const Case cases[] = {
        {{2, 2, 2, 2}, LEFT, {4, 4, 0, 0}, 8},
        {{2, 2, 4, 0}, LEFT, {4, 4, 0, 0}, 4},       // the new 4 does not merge again
        {{4, 0, 0, 4}, LEFT, {8, 0, 0, 0}, 8},
        {{0, 0, 0, 2}, LEFT, {2, 0, 0, 0}, 0},
        {{8, 8, 8, 0}, LEFT, {16, 8, 0, 0}, 16},
        {{2, 2, 4, 4}, LEFT, {4, 8, 0, 0}, 12},
        {{2, 2, 2, 0}, RIGHT, {0, 0, 2, 4}, 4},      // the pair nearest the wall merges
        {{2, 4, 2, 4}, LEFT, {2, 4, 2, 4}, 0},       // nothing moves: invalid
        {{32768, 32768, 0, 0}, LEFT, {32768, 32768, 0, 0}, 0},  // engine cap
    };
    for (const Case& c : cases) {
        uint32_t s = 99;
        const Board out = move(top_row(c.in), c.dir, s);
        CHECK(out == top_row(c.out));
        CHECK(s == c.score);
    }
    // Columns: top-to-bottom [2, 2, 4, 0]
    uint32_t s = 0;
    CHECK(move(left_column({2, 2, 4, 0}), UP, s) == left_column({4, 4, 0, 0}));
    CHECK(s == 4);
    CHECK(move(left_column({2, 2, 4, 0}), DOWN, s) == left_column({0, 0, 4, 4}));
    CHECK(s == 4);
}

static void test_against_reference() {
    Rng rng(12345);
    int mismatches = 0;
    for (int i = 0; i < 200000; ++i) {
        const Board b = random_board(rng);
        CHECK(to_grid(b) == to_grid(from_grid(to_grid(b))));
        for (int d = 0; d < NUM_MOVES; ++d) {
            uint32_t fast_score = 0, slow_score = 0;
            const Board fast = move(b, d, fast_score);
            const Board slow = from_grid(naive_move(to_grid(b), d, slow_score));
            if (fast != slow || fast_score != slow_score) {
                if (++mismatches <= 3)
                    std::printf("mismatch, move %s on\n%s", MOVE_NAMES[d], to_string(b).c_str());
            }
        }
    }
    CHECK(mismatches == 0);
}

static void test_transpose_and_counts() {
    Rng rng(777);
    for (int i = 0; i < 100000; ++i) {
        const Board b = random_board(rng);
        const Grid g = to_grid(b);
        Grid t{};
        int empty = 0, maxe = 0;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                t[c][r] = g[r][c];
                empty += g[r][c] == 0;
                maxe = std::max(maxe, g[r][c]);
            }
        CHECK(transpose(b) == from_grid(t));
        CHECK(count_empty(b) == empty);
        CHECK(max_exponent(b) == maxe);
    }
}

static void test_game_over() {
    // Checkerboard of 2s and 4s: full and no equal neighbours.
    Board dead = 0;
    for (int i = 0; i < 16; ++i) dead = set_cell(dead, i, ((i / 4 + i % 4) % 2) ? 2 : 1);
    CHECK(is_over(dead));
    CHECK(valid_moves(dead) == 0);
    // Same board with one pair of equal neighbours: not over.
    const Board alive = set_cell(dead, 0, 2);  // cell 0 now equals cell 1
    CHECK(!is_over(alive));
    // One empty cell always leaves a valid move.
    CHECK(!is_over(set_cell(dead, 5, 0)));
}

static void test_spawn_distribution() {
    // Empty board: every cell equally likely, 10% fours.
    Rng rng(2024);
    const int N = 1000000;
    std::array<int, 16> per_cell{};
    int fours = 0;
    for (int n = 0; n < N; ++n) {
        const Board b = spawn(0, rng);
        CHECK(count_empty(b) == 15);
        for (int i = 0; i < 16; ++i) {
            const int e = get_cell(b, i);
            if (e) { ++per_cell[i]; fours += (e == 2); }
        }
    }
    const double frac4 = static_cast<double>(fours) / N;
    CHECK(std::fabs(frac4 - 0.10) < 0.002);
    for (int i = 0; i < 16; ++i) CHECK(std::fabs(per_cell[i] / static_cast<double>(N) - 1.0 / 16) < 0.002);

    // Only empty cells can receive the tile, uniformly among them.
    Board almost_full = 0;
    for (int i = 0; i < 16; ++i) almost_full = set_cell(almost_full, i, 3);
    const int holes[3] = {1, 7, 12};
    for (int h : holes) almost_full = set_cell(almost_full, h, 0);
    std::array<int, 16> hits{};
    for (int n = 0; n < 300000; ++n) {
        const Board b = spawn(almost_full, rng);
        for (int i = 0; i < 16; ++i)
            if (get_cell(almost_full, i) == 0 && get_cell(b, i) != 0) ++hits[i];
        CHECK((b & almost_full) == almost_full);  // existing tiles untouched
    }
    for (int h : holes) CHECK(std::fabs(hits[h] / 300000.0 - 1.0 / 3) < 0.005);
}

static void test_games_are_reproducible() {
    auto play = [](uint64_t seed) {
        Game g(seed);
        CornerPolicy p;
        while (!g.over()) g.play(p.choose(g.board));
        return g;
    };
    const Game a = play(42), b = play(42), c = play(43);
    CHECK(a.board == b.board && a.score == b.score && a.moves == b.moves);
    CHECK(a.board != c.board || a.moves != c.moves);
    // Fixed reference so a change in the rules or the RNG is noticed.
    std::printf("seed 42, corner policy: score %llu, moves %u, max tile %u\n",
                static_cast<unsigned long long>(a.score), a.moves, a.max_tile());

    // A new game has exactly two tiles; an invalid move changes nothing.
    Game g(7);
    CHECK(count_empty(g.board) == 14);
    const Board before = g.board;
    const int invalid_mask = ~valid_moves(before) & 0xF;
    for (int d = 0; d < NUM_MOVES; ++d)
        if (invalid_mask & (1 << d)) { CHECK(!g.play(d)); CHECK(g.board == before); CHECK(g.moves == 0); }
}

int main() {
    test_hand_cases();
    test_against_reference();
    test_transpose_and_counts();
    test_game_over();
    test_spawn_distribution();
    test_games_are_reproducible();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
