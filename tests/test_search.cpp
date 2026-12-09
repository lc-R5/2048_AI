// test_search.cpp - checks the search player and tile downgrading.
// Run: ./build/test_search   (exit code 0 = all passed)
#include <cstdio>

#include "board.hpp"
#include "ntuple.hpp"
#include "policies.hpp"
#include "search.hpp"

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

static int exponent_of(int value) {
    int e = 0;
    while (value > 1) { value >>= 1; ++e; }
    return e;
}

static Board from_values(const int (&v)[16]) {
    Board b = 0;
    for (int i = 0; i < 16; ++i) b = set_cell(b, i, exponent_of(v[i]));
    return b;
}

// Random late-game board: some empty cells, small tiles, and a few big ones.
static Board random_late_board(Rng& rng) {
    Board b = 0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t kind = rng.below(10);
        int e = 0;
        if (kind < 2) e = 0;
        else if (kind < 7) e = 1 + static_cast<int>(rng.below(4));
        else e = 9 + static_cast<int>(rng.below(6));  // 512 .. 16384 (the engine never merges
                                                       // two 32768s, which would differ)
        b = set_cell(b, i, e);
    }
    return b;
}

// For every pair of neighbouring cells: are both non-empty and equal?
static uint32_t equal_neighbours(Board b) {
    uint32_t bits = 0;
    int k = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            const int e = get_cell(b, 4 * r + c);
            if (c < 3) bits |= static_cast<uint32_t>(e && e == get_cell(b, 4 * r + c + 1)) << k;
            ++k;
            if (r < 3) bits |= static_cast<uint32_t>(e && e == get_cell(b, 4 * r + c + 4)) << k;
            ++k;
        }
    return bits;
}

static void test_downgrade_example() {
    // 16384 4096 2048 with no 8192: the gap is 8192, so only the 16384 moves down.
    const int before[16] = {16384, 4096, 2048, 512, 2, 4, 8, 16, 0, 0, 0, 0, 32, 64, 128, 256};
    const int after[16] = {8192, 4096, 2048, 512, 2, 4, 8, 16, 0, 0, 0, 0, 32, 64, 128, 256};
    CHECK(ExpectimaxPolicy::downgrade(from_values(before)) == from_values(after));
    // No gap from 2048 up to the largest tile: unchanged.
    const int full[16] = {16384, 8192, 4096, 2048, 2, 4, 8, 16, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(ExpectimaxPolicy::downgrade(from_values(full)) == from_values(full));
    // Gap at 2048 itself: everything from 4096 up moves down.
    const int gap2048[16] = {16384, 8192, 4096, 1024, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int down2048[16] = {8192, 4096, 2048, 1024, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(ExpectimaxPolicy::downgrade(from_values(gap2048)) == from_values(down2048));
}

static void test_downgrade_keeps_the_game_the_same() {
    // On many random boards: same valid moves, same equal neighbours, and the
    // largest tile never goes up.
    Rng rng(99);
    int changed = 0;
    for (int n = 0; n < 200000; ++n) {
        const Board b = random_late_board(rng);
        const Board d = ExpectimaxPolicy::downgrade(b);
        changed += d != b;
        CHECK(valid_moves(d) == valid_moves(b));
        CHECK(equal_neighbours(d) == equal_neighbours(b));
        CHECK(count_empty(d) == count_empty(b));
        CHECK(max_exponent(d) <= max_exponent(b));
    }
    CHECK(changed > 1000);  // the test boards do exercise the downgrade
}

static void test_depth_one_equals_network_player() {
    // A trained-looking network: random weights from updates on random boards.
    NTupleNetwork net = NTupleNetwork::small();
    Rng rng(5);
    for (int i = 0; i < 50000; ++i) net.update(random_late_board(rng), static_cast<float>(rng.below(5000)));
    NetworkPolicy network(net);
    ExpectimaxPolicy search(net, 1, 0.0001);
    for (int i = 0; i < 20000; ++i) {
        const Board b = random_late_board(rng);
        CHECK(search.choose(b) == network.choose(b));
    }
}

int main() {
    test_downgrade_example();
    test_downgrade_keeps_the_game_the_same();
    test_depth_one_equals_network_player();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
