// evaluate.cpp - plays N games with a policy on fixed seeds and reports results.
//
// Usage:
//   ./build/evaluate --policy corner                 # 100 games, seeds 0-99
//   ./build/evaluate --policy greedy --games 1000 --seed 1000 --csv results/greedy.csv
//   ./build/evaluate --policy network --weights weights/small.bin
//   ./build/evaluate --policy search --weights weights/small.bin --depth 2
//
// Game g uses seed (--seed + g), so every policy is tested on the same games,
// as in the appendix's method: seeds 0-99 for development, 1000+ for final checks.
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "board.hpp"
#include "policies.hpp"
#include "search.hpp"

using namespace g2048;

namespace {

constexpr uint32_t MOVE_CAP = 100000;  // safety net only; real games end long before

struct Result {
    uint64_t seed, score;
    uint32_t max_tile, moves;
    bool cut_off;
};

// `net` is only used by the network player (loaded once, shared by all games).
struct SearchSettings {
    int depth = 2;
    double cutoff = 0.0001;
    int deep_empty = -1;  // -1 = off
};

std::unique_ptr<Policy> make_policy(const std::string& name, uint64_t seed, const NTupleNetwork* net,
                                    const SearchSettings& ss) {
    if (name == "random") return std::make_unique<RandomPolicy>(seed);
    if (name == "corner") return std::make_unique<CornerPolicy>();
    if (name == "greedy") return std::make_unique<GreedyPolicy>();
    if (name == "network" && net) return std::make_unique<NetworkPolicy>(*net);
    if (name == "search" && net) return std::make_unique<ExpectimaxPolicy>(*net, ss.depth, ss.cutoff, ss.deep_empty);
    return nullptr;
}

std::string with_commas(uint64_t n) {
    std::string s = std::to_string(n);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return s;
}

double median(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? static_cast<double>(v[n / 2]) : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

void usage() {
    std::puts("usage: evaluate --policy random|corner|greedy [--games N] [--seed S] [--csv FILE]\n"
              "       evaluate --policy network --weights FILE [--games N] [--seed S] [--csv FILE]\n"
              "       evaluate --policy search --weights FILE [--depth D] [--cutoff P] [--threads T] ...\n"
              "  --depth    moves looked ahead by the search (1 = network alone)   default 2\n"
              "  --cutoff   stop exploring branches less likely than this          default 0.0001\n"
              "  --deep-empty  look one move further when this many empty cells or fewer   default off\n"
              "  --threads  games played at the same time               default: all CPU threads");
}

}  // namespace

int main(int argc, char** argv) {
    std::string policy_name, csv_path, weights_path;
    uint64_t games = 100, first_seed = 0;
    SearchSettings ss;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--policy" && has_value) policy_name = argv[++i];
        else if (a == "--games" && has_value) games = std::stoull(argv[++i]);
        else if (a == "--seed" && has_value) first_seed = std::stoull(argv[++i]);
        else if (a == "--csv" && has_value) csv_path = argv[++i];
        else if (a == "--weights" && has_value) weights_path = argv[++i];
        else if (a == "--depth" && has_value) ss.depth = std::stoi(argv[++i]);
        else if (a == "--cutoff" && has_value) ss.cutoff = std::stod(argv[++i]);
        else if (a == "--deep-empty" && has_value) ss.deep_empty = std::stoi(argv[++i]);
        else if (a == "--threads" && has_value) threads = static_cast<unsigned>(std::max(1, std::stoi(argv[++i])));
        else { usage(); return 2; }
    }
    std::unique_ptr<NTupleNetwork> net;
    if (!weights_path.empty()) {
        try {
            net = std::make_unique<NTupleNetwork>(NTupleNetwork::load(weights_path));
        } catch (const std::exception& e) {
            std::printf("Could not load the network: %s\n", e.what());
            return 1;
        }
    }
    if (!make_policy(policy_name, 0, net.get(), ss) || games == 0) { usage(); return 2; }
    threads = static_cast<unsigned>(std::min<uint64_t>(threads, games));

    // Games are shared out between threads; each game's result goes in its own
    // slot, so the output is identical whatever the number of threads.
    std::vector<Result> results(games);
    std::atomic<uint64_t> next_game{0}, finished{0};
    const auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        for (uint64_t g; (g = next_game++) < games;) {
            const uint64_t seed = first_seed + g;
            Game game(seed);
            auto policy = make_policy(policy_name, seed, net.get(), ss);
            bool cut_off = false;
            while (!game.over()) {
                if (game.moves >= MOVE_CAP) { cut_off = true; break; }
                game.play(policy->choose(game.board));
            }
            results[g] = {seed, game.score, game.max_tile(), game.moves, cut_off};
            const uint64_t done = ++finished;
            if (policy_name == "search") {
                std::fprintf(stderr, "\r  %llu/%llu games done", static_cast<unsigned long long>(done),
                             static_cast<unsigned long long>(games));
                if (done == games) std::fprintf(stderr, "\n");
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint64_t> scores, moves;
    uint64_t total_moves = 0, cut = 0;
    for (const Result& r : results) {
        scores.push_back(r.score);
        moves.push_back(r.moves);
        total_moves += r.moves;
        cut += r.cut_off;
    }
    double mean_score = 0;
    for (uint64_t s : scores) mean_score += static_cast<double>(s);
    mean_score /= static_cast<double>(games);

    std::string label = policy_name;
    if (net) label += " (" + weights_path + ")";
    if (policy_name == "search")
        label += ", " + std::to_string(ss.depth) + " moves ahead, cutoff " + std::to_string(ss.cutoff).substr(0, 8) +
                 (ss.deep_empty >= 0 ? ", +1 move at <= " + std::to_string(ss.deep_empty) + " empty cells" : "");
    std::printf("Policy: %s   Games: %llu (seeds %llu-%llu)\n", label.c_str(),
                static_cast<unsigned long long>(games), static_cast<unsigned long long>(first_seed),
                static_cast<unsigned long long>(first_seed + games - 1));
    std::printf("Score:  mean %s   median %s   min %s   max %s\n",
                with_commas(static_cast<uint64_t>(mean_score + 0.5)).c_str(),
                with_commas(static_cast<uint64_t>(median(scores) + 0.5)).c_str(),
                with_commas(*std::min_element(scores.begin(), scores.end())).c_str(),
                with_commas(*std::max_element(scores.begin(), scores.end())).c_str());
    std::printf("Moves:  mean %s   median %s\n",
                with_commas(total_moves / games).c_str(),
                with_commas(static_cast<uint64_t>(median(moves) + 0.5)).c_str());
    std::printf("Share of games reaching each tile:\n ");
    for (uint32_t t = 128; t <= 32768; t *= 2) std::printf("%7u", t);
    std::printf("\n ");
    for (uint32_t t = 128; t <= 32768; t *= 2) {
        uint64_t n = 0;
        for (const Result& r : results) n += r.max_tile >= t;
        std::printf("%6.0f%%", 100.0 * static_cast<double>(n) / static_cast<double>(games));
    }
    std::printf("\n");
    if (cut) std::printf("Warning: %llu games hit the %u-move safety cap\n",
                         static_cast<unsigned long long>(cut), MOVE_CAP);
    std::printf("Time: %.2f s on %u threads  (%s moves/s)\n", seconds, threads,
                with_commas(static_cast<uint64_t>(static_cast<double>(total_moves) / seconds)).c_str());

    if (!csv_path.empty()) {
        FILE* f = std::fopen(csv_path.c_str(), "w");
        if (!f) { std::printf("Could not write %s\n", csv_path.c_str()); return 1; }
        std::fprintf(f, "seed,score,max_tile,moves,cut_off\n");
        for (const Result& r : results)
            std::fprintf(f, "%llu,%llu,%u,%u,%d\n", static_cast<unsigned long long>(r.seed),
                         static_cast<unsigned long long>(r.score), r.max_tile, r.moves, r.cut_off ? 1 : 0);
        std::fclose(f);
        std::printf("Per-game results written to %s\n", csv_path.c_str());
    }
    return 0;
}
