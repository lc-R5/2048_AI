// train.cpp - trains an n-tuple network by playing games against itself (TD learning).
//
// Examples:
//   ./build/train --network small --games 100000 --save weights/small.bin
//   ./build/train --load weights/small.bin --alpha 0.01 --seed 2000000 --save weights/small.bin
//   ./build/train --network small --tc --games 200000 --save weights/small_tc.bin
//   ./build/train --load weights/big_tc2.bin --tc --restart 0.5 --save weights/big_restart.bin
//
// How a game teaches the network (TD(0) on afterstates, Szubert & Jaskowski 2014):
//   1. On each board, try every valid move: it gives an afterstate A (the board
//      after sliding, before the new tile) and some merge points r.
//      Play the move with the highest r + V(A), where V is the network's score.
//   2. Look back at the previous afterstate P. We now know what followed it:
//      this move's points and the value of where it led. So
//          target = r + V(A)
//          error  = target - V(P)
//          V(P)  += alpha * error          (alpha = learning rate)
//   3. When no move is left, the last afterstate's target is 0: no more points.
// No recorded games and no random exploration: the random tiles already make
// every game different.
// With --tc, each weight also scales its change by its own TC rate (see
// ntuple.hpp); alpha then defaults to 1.0.
// With --restart P: when a game started from scratch first makes the
// --restart-tile (default 16384), that board is kept (the last 1,000 of them).
// With --restart-sum S, the board is kept later: the first time the game has
// that tile AND its tiles add up to S or more (e.g. 28672 = 16384+8192+4096).
// Each new game then starts, with probability P, from one of those boards
// instead of from scratch, so the network practises the late game more.
// Progress lines: score and tile shares count only games started from scratch
// (comparable with runs without restarts); the last column is the share of
// restarted games that made the next tile (32768 by default).
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "board.hpp"
#include "ntuple.hpp"

using namespace g2048;

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_ctrl_c(int) { g_stop = 1; }

constexpr uint32_t SHOWN_TILES[] = {512, 1024, 2048, 4096, 8192, 16384, 32768};
constexpr size_t TILES_BEFORE_SECONDS = 5;  // CSV: 16384 and 32768 come after "seconds",
                                            // so logs written before they existed still line up

struct Options {
    std::string network = "small";
    std::string load_path;
    std::string save_path;
    std::string log_path;
    uint64_t games = 100000;
    uint64_t first_seed = 1000000;  // far from the evaluation seeds (0-99, 1000+)
    uint64_t report_every = 1000;
    uint64_t save_every = 10000;
    float alpha = -1.0f;  // -1 = default: 0.1, or 1.0 with --tc
    bool tc = false;
    double restart = 0.0;           // probability of starting from a kept late board
    uint32_t restart_tile = 16384;  // boards are kept when a game first makes this tile
    uint32_t restart_sum = 0;       // ... and, if set, its tiles add up to at least this
};

uint32_t tile_sum(Board b) {
    uint32_t sum = 0;
    for (int i = 0; i < 16; ++i) sum += tile_value(get_cell(b, i));
    return sum;
}

constexpr size_t RESTART_POOL = 1000;

struct GameResult {
    uint64_t score;
    uint32_t max_tile;
    uint32_t moves;
    Board kept;  // the board when the game first made `keep_exponent` (0 if never)
};

// Plays one game with the current network, updating it after every move.
// `start` = 0: a normal game from scratch; otherwise the game starts from that board.
GameResult train_one_game(NTupleNetwork& net, uint64_t seed, float alpha, bool tc, Board start,
                          int keep_exponent, uint32_t keep_sum) {
    Game game(seed);
    if (start) game.board = start;
    Board kept = 0;
    Board previous = 0;
    bool has_previous = false;
    for (;;) {
        // 1. Choose the move with the highest (points now + value of the afterstate).
        int best = -1;
        float best_total = 0.0f, best_value = 0.0f;
        uint32_t best_points = 0;
        Board best_after = 0;
        for (int d = 0; d < NUM_MOVES; ++d) {
            uint32_t points = 0;
            const Board after = move(game.board, d, points);
            if (after == game.board) continue;  // invalid move
            const float value = net.value(after);
            const float total = static_cast<float>(points) + value;
            if (best == -1 || total > best_total) {
                best = d;
                best_total = total;
                best_value = value;
                best_points = points;
                best_after = after;
            }
        }
        // 2-3. Move the previous afterstate's value toward what actually followed.
        if (has_previous) {
            const float target = (best == -1) ? 0.0f : static_cast<float>(best_points) + best_value;
            const float change = alpha * (target - net.value(previous));
            if (tc) net.update_tc(previous, change);
            else net.update(previous, change);
        }
        if (best == -1) break;  // game over
        previous = best_after;
        has_previous = true;
        game.play(best);  // slides the tiles and adds the random tile
        if (!kept && keep_exponent > 0 && max_exponent(game.board) >= keep_exponent &&
            (keep_sum == 0 || tile_sum(game.board) >= keep_sum))
            kept = game.board;
    }
    return {game.score, game.max_tile(), game.moves, kept};
}

std::string with_commas(uint64_t n) {
    std::string s = std::to_string(n);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return s;
}

std::string clock_time(double seconds) {
    const auto t = static_cast<long long>(seconds);
    char buf[32];
    if (t >= 3600) std::snprintf(buf, sizeof buf, "%lld:%02lld:%02lld", t / 3600, (t / 60) % 60, t % 60);
    else std::snprintf(buf, sizeof buf, "%lld:%02lld", t / 60, t % 60);
    return buf;
}

// Number of games in the last line of an existing progress log (0 if none).
uint64_t games_already_logged(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return 0;
    char line[512];
    uint64_t last = 0;
    while (std::fgets(line, sizeof line, f)) {
        unsigned long long n = 0;
        if (std::sscanf(line, "%llu,", &n) == 1) last = n;
    }
    std::fclose(f);
    return last;
}

// Saves through a temporary file, so a crash never leaves half a network on disk.
void save_network(const NTupleNetwork& net, const std::string& path) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    const std::string tmp = path + ".tmp";
    net.save(tmp);
    std::filesystem::rename(tmp, path);
    if (net.tc_enabled()) {  // the TC history goes next to the network: <path>.tc
        net.save_tc(tmp);
        std::filesystem::rename(tmp, path + ".tc");
    }
}

void usage() {
    std::puts(
        "usage: train [--network small|big] [--load FILE] --save FILE [--games N] [--alpha A] [--tc]\n"
        "             [--seed S] [--report N] [--save-every N] [--log FILE]\n"
        "  --network     which network to create (ignored with --load)        default small\n"
        "  --load        continue training a saved network\n"
        "  --save        where to save the network (also during training)\n"
        "  --games       number of training games                              default 100000\n"
        "  --alpha       learning rate                          default 0.1 (1.0 with --tc)\n"
        "  --tc          temporal coherence: each weight adapts its own learning rate\n"
        "  --restart     probability that a game starts from a kept late board     default 0\n"
        "  --restart-tile  keep a game's board when it first makes this tile     default 16384\n"
        "  --restart-sum   ... and only once its tiles add up to this much       default off\n"
        "  --seed        seed of the first training game       default 1000000 (+ games already logged)\n"
        "  --report      games per progress line                               default 1000\n"
        "  --save-every  games between saves                                   default 10000\n"
        "  --log         CSV copy of the progress lines   default results/<save name>_training.csv");
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    bool seed_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tc") { o.tc = true; continue; }
        if (i + 1 >= argc) { usage(); return 2; }
        const std::string v = argv[++i];
        if (a == "--network") o.network = v;
        else if (a == "--load") o.load_path = v;
        else if (a == "--save") o.save_path = v;
        else if (a == "--log") o.log_path = v;
        else if (a == "--games") o.games = std::stoull(v);
        else if (a == "--seed") { o.first_seed = std::stoull(v); seed_given = true; }
        else if (a == "--report") o.report_every = std::stoull(v);
        else if (a == "--save-every") o.save_every = std::stoull(v);
        else if (a == "--alpha") o.alpha = std::stof(v);
        else if (a == "--restart") o.restart = std::stod(v);
        else if (a == "--restart-tile") o.restart_tile = static_cast<uint32_t>(std::stoul(v));
        else if (a == "--restart-sum") o.restart_sum = static_cast<uint32_t>(std::stoul(v));
        else { usage(); return 2; }
    }
    if (o.save_path.empty() || o.games == 0 || o.report_every == 0 || o.save_every == 0 || o.restart < 0 ||
        o.restart >= 1 || o.restart_tile < 4 || (o.restart_tile & (o.restart_tile - 1)) != 0) {
        usage();
        return 2;
    }
    int restart_exponent = 0;
    while ((1u << restart_exponent) < o.restart_tile) ++restart_exponent;
    const uint32_t restart_next = o.restart_tile * 2;
    if (o.log_path.empty())
        o.log_path = "results/" + std::filesystem::path(o.save_path).stem().string() + "_training.csv";

    if (o.alpha < 0) o.alpha = o.tc ? 1.0f : 0.1f;
    NTupleNetwork net = o.load_path.empty() ? NTupleNetwork::by_name(o.network) : NTupleNetwork::load(o.load_path);
    if (o.tc) {
        const std::string tc_file = o.load_path + ".tc";
        if (!o.load_path.empty() && std::filesystem::exists(tc_file)) {
            net.load_tc(tc_file);
            std::printf("TC history loaded from %s\n", tc_file.c_str());
        } else {
            net.enable_tc();
            if (!o.load_path.empty()) std::printf("No %s: TC starts from scratch on a trained network\n", tc_file.c_str());
        }
    }

    // When continuing a saved network, its progress log is extended (so one file
    // holds the whole learning curve), the game count goes on from where it
    // stopped, and new seeds are used unless --seed says otherwise.
    const std::filesystem::path log_file(o.log_path);
    if (log_file.has_parent_path()) std::filesystem::create_directories(log_file.parent_path());
    const bool append = !o.load_path.empty() && std::filesystem::exists(log_file);
    const uint64_t offset = append ? games_already_logged(o.log_path) : 0;
    if (!seed_given) o.first_seed += offset;

    std::printf("Training %s (%zu tables, %zu lookups per board, %s weights)\n",
                o.load_path.empty() ? ("a new " + o.network + " network").c_str() : o.load_path.c_str(),
                net.num_tables(), net.num_lookups(), with_commas(net.num_weights()).c_str());
    if (offset) std::printf("Continuing after %s games already in the log\n", with_commas(offset).c_str());
    std::printf("%sLearning rate %g | %s games | seeds %s to %s\n", o.tc ? "TC on | " : "", static_cast<double>(o.alpha),
                with_commas(o.games).c_str(), with_commas(o.first_seed).c_str(),
                with_commas(o.first_seed + o.games - 1).c_str());
    if (o.restart > 0)
        std::printf("Restarts: %.0f%% of games start from a board where an earlier game first made %u%s\n",
                    100.0 * o.restart, o.restart_tile,
                    o.restart_sum ? (" with tiles adding up to " + std::to_string(o.restart_sum) + "+").c_str() : "");
    std::printf("Saving to %s every %s games | progress log: %s\n", o.save_path.c_str(),
                with_commas(o.save_every).c_str(), o.log_path.c_str());
    std::printf("Ctrl+C stops early: the current game finishes and the network is saved.\n\n");

    FILE* log = std::fopen(o.log_path.c_str(), append ? "a" : "w");
    if (!log) { std::printf("Cannot write %s\n", o.log_path.c_str()); return 1; }
    if (!append)
        std::fprintf(log, "games,alpha,mean_score,reach_512,reach_1024,reach_2048,reach_4096,reach_8192,seconds,"
                          "reach_16384,reach_32768,restart_games,restart_reach_next\n");

    std::signal(SIGINT, on_ctrl_c);
    std::printf("     games | mean score |   512   1024   2048   4096   8192  16384  32768 |     time | moves/s%s\n",
                o.restart > 0 ? (" | restarts -> " + std::to_string(restart_next)).c_str() : "");

    const auto start = std::chrono::steady_clock::now();
    auto window_start = start;
    // window_games counts every game; the score and tile shares only games from scratch.
    uint64_t window_games = 0, window_full = 0, window_score = 0, window_moves = 0, played = 0;
    uint64_t window_reach[std::size(SHOWN_TILES)] = {};
    uint64_t window_restarts = 0, window_restart_next = 0;
    std::vector<Board> pool;  // kept late boards (a ring of RESTART_POOL)
    size_t pool_next = 0;
    Rng restart_rng(o.first_seed ^ 0x5EED5EED5EEDULL);

    for (uint64_t g = 0; g < o.games && !g_stop; ++g) {
        Board start_board = 0;
        if (o.restart > 0 && !pool.empty() && restart_rng.uniform() < o.restart)
            start_board = pool[restart_rng.below(static_cast<uint32_t>(pool.size()))];
        const GameResult r = train_one_game(net, o.first_seed + g, o.alpha, o.tc, start_board,
                                            o.restart > 0 ? restart_exponent : 0, o.restart_sum);
        ++played;
        ++window_games;
        window_moves += r.moves;
        if (start_board) {
            ++window_restarts;
            window_restart_next += r.max_tile >= restart_next;
        } else {
            ++window_full;
            window_score += r.score;
            for (size_t t = 0; t < std::size(SHOWN_TILES); ++t) window_reach[t] += r.max_tile >= SHOWN_TILES[t];
            if (r.kept) {
                if (pool.size() < RESTART_POOL) pool.push_back(r.kept);
                else pool[pool_next] = r.kept;
                pool_next = (pool_next + 1) % RESTART_POOL;
            }
        }

        const bool last = (g + 1 == o.games) || g_stop;
        if (window_games == o.report_every || last) {
            const auto now = std::chrono::steady_clock::now();
            const double total_s = std::chrono::duration<double>(now - start).count();
            const double window_s = std::chrono::duration<double>(now - window_start).count();
            const double full = static_cast<double>(std::max<uint64_t>(window_full, 1));
            const double mean = static_cast<double>(window_score) / full;
            std::printf("%10s | %10s |", with_commas(offset + played).c_str(),
                        with_commas(static_cast<uint64_t>(mean + 0.5)).c_str());
            std::fprintf(log, "%llu,%g,%.1f", static_cast<unsigned long long>(offset + played),
                         static_cast<double>(o.alpha), mean);
            double shares[std::size(SHOWN_TILES)];
            for (size_t t = 0; t < std::size(SHOWN_TILES); ++t) {
                shares[t] = 100.0 * static_cast<double>(window_reach[t]) / full;
                std::printf(" %5.0f%%", shares[t]);
            }
            std::printf(" | %8s | %s", clock_time(total_s).c_str(),
                        with_commas(static_cast<uint64_t>(static_cast<double>(window_moves) / std::max(window_s, 1e-9))).c_str());
            const double restart_share = window_restarts
                ? 100.0 * static_cast<double>(window_restart_next) / static_cast<double>(window_restarts) : 0.0;
            if (o.restart > 0) std::printf(" | %5.1f%% of %llu", restart_share, static_cast<unsigned long long>(window_restarts));
            std::printf("\n");
            for (size_t t = 0; t < TILES_BEFORE_SECONDS; ++t) std::fprintf(log, ",%.1f", shares[t]);
            std::fprintf(log, ",%.1f", total_s);
            for (size_t t = TILES_BEFORE_SECONDS; t < std::size(SHOWN_TILES); ++t) std::fprintf(log, ",%.1f", shares[t]);
            std::fprintf(log, ",%llu,%.1f\n", static_cast<unsigned long long>(window_restarts), restart_share);
            std::fflush(stdout);
            std::fflush(log);
            window_games = window_full = window_score = window_moves = window_restarts = window_restart_next = 0;
            std::fill(std::begin(window_reach), std::end(window_reach), 0);
            window_start = now;
        }
        if (played % o.save_every == 0 && !last) save_network(net, o.save_path);
    }
    std::fclose(log);
    save_network(net, o.save_path);
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("\n%s after %s games in this run (%s). Network saved to %s\n", g_stop ? "Stopped" : "Done",
                with_commas(played).c_str(), clock_time(total_s).c_str(), o.save_path.c_str());
    return 0;
}
