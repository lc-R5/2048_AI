// record.cpp - plays games with the search agent and saves the first one that
// reaches the target tile, one line per board, so it can be turned into a video.
//
// Build (from the repo root, same flags as CMake's Release build):
//   g++ -std=c++20 -O3 -DNDEBUG -march=native -pthread -I src tools/record.cpp -o build/record
// Run:
//   ./build/record weights/big_tc.bin results/replay.csv [first_seed] [games] [target_tile]
// Search settings: 3 moves ahead, cutoff 0.01%, +1 move at <= 3 empty cells.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "board.hpp"
#include "ntuple.hpp"
#include "search.hpp"

using namespace g2048;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::puts("usage: record WEIGHTS OUT.csv [first_seed] [games] [target_tile]");
        return 2;
    }
    const std::string out = argv[2];
    const uint64_t first = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0;
    const uint64_t games = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 100;
    const uint32_t target = argc > 5 ? static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 10)) : 32768;
    const NTupleNetwork net = NTupleNetwork::load(argv[1]);

    std::atomic<uint64_t> next{0};
    std::atomic<bool> found{false};
    std::mutex io;
    auto worker = [&]() {
        for (uint64_t g; !found && (g = next++) < games;) {
            const uint64_t seed = first + g;
            Game game(seed);
            ExpectimaxPolicy policy(net, 3, 0.0001, 3);
            std::vector<std::pair<Board, uint64_t>> history{{game.board, 0}};
            while (!game.over() && game.moves < 100000) {
                game.play(policy.choose(game.board));
                history.emplace_back(game.board, game.score);
                // Another thread already saved a game: stop, unless this one has the tile too.
                if (found && game.max_tile() < target) return;
            }
            std::lock_guard<std::mutex> lock(io);
            std::printf("seed %llu: max %u, score %llu, %u moves\n", static_cast<unsigned long long>(seed),
                        game.max_tile(), static_cast<unsigned long long>(game.score), game.moves);
            std::fflush(stdout);
            if (game.max_tile() >= target && !found) {
                FILE* f = std::fopen(out.c_str(), "w");
                if (!f) { std::perror(out.c_str()); std::exit(1); }
                std::fprintf(f, "board,score\n");
                for (const auto& [b, s] : history)
                    std::fprintf(f, "%016llx,%llu\n", static_cast<unsigned long long>(b), static_cast<unsigned long long>(s));
                std::fclose(f);
                std::printf("saved seed %llu to %s\n", static_cast<unsigned long long>(seed), out.c_str());
                std::fflush(stdout);
                found = true;
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    return found ? 0 : 1;
}
