# 2048 AI

An agent for [2048](https://play2048.co/) that aims past the 4096 tile, trained by
reinforcement learning from scratch (no recorded games).

Plan: a fast C++ game engine, an n-tuple network trained with TD learning on
afterstates, and an expectimax search that uses the network when playing.
The reasons are in [docs/DECISIONS.md](docs/DECISIONS.md), and every evaluation
is logged in [docs/RESULTS.md](docs/RESULTS.md).

## Roadmap

- [x] Game engine with tests
- [x] Evaluation program (fixed seeds, same games for every version)
- [x] Baselines: random, corner rule, greedy
- [x] n-tuple network + TD(0) training (small network)
- [x] Expectimax search using the trained network
- [x] Big (4x6) network
- [ ] Demo on play2048.co

## Build and run

Needs g++ 10 or newer and CMake 3.16 or newer (`sudo apt install build-essential cmake`).

```bash
cmake -S . -B build
cmake --build build -j
./build/test_board                      # engine tests, must end with "0 failures"
./build/evaluate --policy corner        # 100 games on seeds 0-99
./build/evaluate --policy greedy --games 1000 --seed 1000 --csv results/greedy.csv
```

## Layout

| Path | What it is |
|---|---|
| `src/board.hpp` | The game: 64-bit board, moves, random tiles, rules |
| `src/rng.hpp` | Random numbers that give the same games on every computer |
| `src/policies.hpp` | Baseline players |
| `src/evaluate.cpp` | Plays N fixed-seed games and reports the results |
| `tests/test_board.cpp` | Checks the engine against a slow reference version |
| `docs/` | Design decisions and results log |
| `results/` | Per-game CSV files (not committed) |

## Baselines (seeds 0-99)

| Player | Mean score | Median | Reaches 256 | Reaches 512 |
|---|---|---|---|---|
| Random | 1,070 | 880 | 12% | 0% |
| Corner rule | 2,762 | 2,626 | 54% | 4% |
| Greedy | 2,961 | 2,632 | 52% | 14% |

## Best agent (1,000 unseen games, seeds 1000-1999)

`weights/big_restart.bin` (4x6 network, TC learning, restarts from 16384 boards) with
`./build/evaluate --policy search --weights weights/big_restart.bin --depth 3 --deep-empty 3 --deep-sum 28672`:
mean 351,768, median 366,886; 8192 in 100% of games, 16384 in 93%, 32768 in 3%.
Without `--deep-sum 28672` (a third faster): mean 349,220, 16384 in 93%, 32768 in 2%.
