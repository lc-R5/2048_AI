// test_ntuple.cpp - checks the n-tuple network (the model) before we train it.
// Run: ./build/test_ntuple   (exit code 0 = all passed)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "board.hpp"
#include "ntuple.hpp"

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

static bool close(float a, float b) { return std::fabs(a - b) <= 1e-3f * std::max(1.0f, std::fabs(a)); }

// Board turned 90 degrees clockwise, and mirrored left-right.
static Board rotate(Board b) {
    Board out = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out = set_cell(out, 4 * c + (3 - r), get_cell(b, 4 * r + c));
    return out;
}
static Board mirror(Board b) {
    Board out = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out = set_cell(out, 4 * r + (3 - c), get_cell(b, 4 * r + c));
    return out;
}

// Random board with tiles of any size and some empty cells.
static Board random_board(Rng& rng) {
    Board b = 0;
    for (int i = 0; i < 16; ++i) b = set_cell(b, i, static_cast<int>(rng.below(16)));
    return b;
}

// Board where all 16 cells hold different values, so no two lookups can pick
// the same weight.
static Board all_different_board(Rng& rng) {
    int cells[16];
    for (int i = 0; i < 16; ++i) cells[i] = i;
    for (int i = 15; i > 0; --i) std::swap(cells[i], cells[rng.below(static_cast<uint32_t>(i + 1))]);
    Board b = 0;
    for (int i = 0; i < 16; ++i) b = set_cell(b, i, cells[i]);
    return b;
}

static void describe(const char* name, const NTupleNetwork& net) {
    std::printf("%s network: %zu tables, %zu lookups per board, %zu weights (%.1f MB)\n", name,
                net.num_tables(), net.num_lookups(), net.num_weights(),
                static_cast<double>(net.num_weights() * sizeof(float)) / 1e6);
}

static void test_sizes() {
    const NTupleNetwork s = NTupleNetwork::small();
    CHECK(s.num_tables() == 5 && s.num_lookups() == 40 && s.num_weights() == 5u * 65536u);
    describe("small", s);
    const NTupleNetwork b = NTupleNetwork::big();
    CHECK(b.num_tables() == 4 && b.num_lookups() == 32 && b.num_weights() == 4u * 16777216u);
    describe("big  ", b);
}

static void test_new_network_scores_zero() {
    const NTupleNetwork net = NTupleNetwork::small();
    Rng rng(1);
    for (int i = 0; i < 1000; ++i) CHECK(net.value(random_board(rng)) == 0.0f);
}

static void test_update_moves_value_by_delta() {
    NTupleNetwork net = NTupleNetwork::small();
    Rng rng(2);
    for (int i = 0; i < 1000; ++i) {
        const Board b = all_different_board(rng);
        const float before = net.value(b);
        const float delta = static_cast<float>(rng.below(2001)) - 1000.0f;  // -1000 .. +1000
        net.update(b, delta);
        CHECK(close(net.value(b), before + delta));
    }
}

static void test_symmetry() {
    // After some updates on random boards, a board and its 8 rotations and
    // reflections must still get the same value.
    for (const char* name : {"small", "big"}) {
        NTupleNetwork net = NTupleNetwork::by_name(name);
        Rng rng(3);
        for (int i = 0; i < 20000; ++i) net.update(random_board(rng), static_cast<float>(rng.below(1000)));
        for (int i = 0; i < 2000; ++i) {
            const Board b = random_board(rng);
            const float v = net.value(b);
            Board t = b;
            for (int k = 0; k < 4; ++k) {
                CHECK(close(net.value(t), v));
                CHECK(close(net.value(mirror(t)), v));
                t = rotate(t);
            }
        }
    }
}

static void test_save_and_load() {
    NTupleNetwork net = NTupleNetwork::small();
    Rng rng(4);
    for (int i = 0; i < 5000; ++i) net.update(random_board(rng), static_cast<float>(rng.below(500)));
    const std::string path = "test_ntuple_tmp.bin";
    net.save(path);
    const NTupleNetwork copy = NTupleNetwork::load(path);
    CHECK(copy.shapes() == net.shapes());
    for (int i = 0; i < 2000; ++i) {
        const Board b = random_board(rng);
        CHECK(copy.value(b) == net.value(b));
    }
    // A file that is not a network must be refused.
    { std::ofstream bad(path, std::ios::binary); bad << "not a network"; }
    bool refused = false;
    try { NTupleNetwork::load(path); } catch (const std::exception&) { refused = true; }
    CHECK(refused);
    std::remove(path.c_str());
}

static void test_tc() {
    NTupleNetwork net = NTupleNetwork::small();
    net.enable_tc();
    Rng rng(6);
    const Board b = all_different_board(rng);
    // First change: every weight's rate is 1, so the value moves by the full change.
    net.update_tc(b, 100.0f);
    CHECK(close(net.value(b), 100.0f));
    // Second change, opposite sign: rates are still |E|/A = 1.
    net.update_tc(b, -100.0f);
    CHECK(close(net.value(b), 0.0f));
    // Now E = 0 for these weights: the rate is 0 and nothing moves (settled).
    net.update_tc(b, 50.0f);
    CHECK(close(net.value(b), 0.0f));
    // A board whose weights always move the same way keeps learning at rate 1.
    const Board c = all_different_board(rng);
    for (int k = 0; k < 5; ++k) net.update_tc(c, 10.0f);
    CHECK(close(net.value(c), 50.0f));

    // The TC history survives saving and loading.
    const std::string path = "test_ntuple_tc_tmp.bin";
    net.save(path);
    net.save_tc(path + ".tc");
    NTupleNetwork copy = NTupleNetwork::load(path);
    copy.load_tc(path + ".tc");
    for (int k = 0; k < 2000; ++k) {
        const Board x = random_board(rng);
        const float delta = static_cast<float>(rng.below(200)) - 100.0f;
        net.update_tc(x, delta);
        copy.update_tc(x, delta);
        CHECK(copy.value(x) == net.value(x));
    }
    // A TC file from a different network size is refused.
    NTupleNetwork big = NTupleNetwork::big();
    bool refused = false;
    try { big.load_tc(path + ".tc"); } catch (const std::exception&) { refused = true; }
    CHECK(refused);
    std::remove(path.c_str());
    std::remove((path + ".tc").c_str());
}

int main() {
    test_sizes();
    test_new_network_scores_zero();
    test_update_moves_value_by_delta();
    test_symmetry();
    test_save_and_load();
    test_tc();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
