# 2048 AI: n-tuple networks, TD learning and expectimax on a laptop CPU

An agent for [2048](https://play2048.co/) trained from scratch by reinforcement learning
(no recorded games, no hand-written strategy), in C++, on a laptop CPU with no GPU.

<p align="center"><img src="docs/img/game.gif" width="360" alt="The agent playing a full game up to a 32768 tile"></p>

**Final agent, 1,000 games it was never tuned on (seeds 1000-1999):**

| Mean score | Median | 4096 | 8192 | 16384 | 32768 | Training | Time per move |
|---|---|---|---|---|---|---|---|
| 351,768 | 366,886 | 100% | 99.6% | 93.4% | 2.8% | ~17 h on one laptop CPU | ~8 ms (one core) |

The original goal was the 4096 tile. A small network (1.3 MB, 5 minutes of training) with a
3-move search already reaches it in every test game; the rest of the project measures how far
cheap ideas can go beyond that.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Experiments](#experiments)
- [What did not work](#what-did-not-work)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [References](#references)

## Results

![From a random player to the final agent](docs/img/progression.png)

Every bar is the mean score over the same 100 games (seeds 0-99), and each changes one thing
from the bar above it. The two biggest jumps are the search (×2 on the small network) and
temporal coherence learning (TC) on the big network (+35%).

![How far the agents get](docs/img/tile_reach.png)

| Agent | Games | Mean | Median | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|
| Small network + search 3 | 100 (seeds 0-99) | 116,131 | 121,090 | 53% | 3% | 0% |
| Big network, learning rate 0.1 → 0.01, search 3 + 1 at ≤ 3 empty | 1,000 (seeds 1000-1999) | 256,041 | 286,564 | 99% | 62% | 0% |
| Big network, TC + restarts, same search | 1,000 (seeds 1000-1999) | 349,220 | 365,924 | 99.6% | 93.4% | 2.0% |
| **Final agent**: same + 1 move at tile sum ≥ 28,672 | 1,000 (seeds 1000-1999) | **351,768** | **366,886** | 99.6% | 93.4% | 2.8% |

![Final agent score distribution](docs/img/final_scores.png)

The scores fall into three groups by the largest tile reached. Almost every game dies at the
16384 stage, and close to the next tile: games ending with a 16384 die with a median tile sum
of 30,720, while a 32768 needs 32,768.

### For comparison

These numbers come from other projects, with other hardware, budgets and settings; they set
the scale, not a like-for-like comparison.

| Agent | Mean | 16384 | 32768 |
|---|---|---|---|
| This project (4×6 n-tuple network, TD + TC, expectimax) | 351,768 | 93% | 3% |
| [A DQN agent](#references) on a laptop CPU, network + 2-4 move search | 51,222 | — | — (4096: 54%) |
| [Hand-tuned expectimax, no learning](https://www.robertxiao.ca/hacking/2048-ai/) (100 runs) | — | 94% | 36% |
| [n-tuple network + TC, 3-ply search](https://github.com/ziap/2048-tdl) | 419,479 | 80% | 36% |
| [State of the art, learning-based](https://arxiv.org/abs/2111.11090) (multistage, tile downgrading) | 625,377 | — | 72% |

The gap to the strong programs is at the last step: this agent makes 16384 as often as the two
open-source agents above, but rarely completes the chain to 32768.

## How it works

The agent has two parts: a **value function** learned by reinforcement learning, which says
how many more points a board is worth, and an **expectimax search**, which uses it to look a
few moves ahead. Everything is in `src/` as header-only C++20.

### Game engine (`src/board.hpp`)

- The board is one 64-bit integer: 16 cells × 4 bits, each holding the tile's exponent
  (0 = empty, 1 = 2, …, 11 = 2048, 15 = 32768).
- A row is 16 bits, so every possible row (65,536) is slid once at startup into lookup tables
  for left and right, with the points it scores. A move is 4 table lookups; up and down
  transpose the board, slide, and transpose back. About 20 million moves per second.
- `move()` returns the **afterstate** (the board after sliding, before the random tile);
  `spawn()` then adds the tile: a uniformly random empty cell, a 2 with p = 0.9 or a 4 with
  p = 0.1, as in the original game's source code. A move that changes nothing is invalid
  and is never played.
- Random numbers come from our own xoshiro256** generator, so a seed gives the same game on
  every compiler and machine.
- `tests/test_board.cpp` checks the engine against a slow, independent implementation on
  200,000 random boards in all four directions, plus spawn statistics over 10⁶ tiles
  (1.8 million checks).

### Value function: n-tuple network (`src/ntuple.hpp`)

An n-tuple network is a sum of lookup tables. Each table watches a fixed group of cells
(a "tuple") and stores one weight per combination of tiles in those cells:

```
V(board) = Σ over tuples t, symmetries s:   W_t[ tiles of board in cells s(t) ]
```

Every tuple is also read in its 8 rotations and reflections, sharing one table, so a pattern
is worth the same in any corner.

| Network | Tuples | Lookups per board | Weights | Size |
|---|---|---|---|---|
| Small | 5 × 4 cells: outer row, inner row, three 2×2 squares | 40 | 327,680 | 1.3 MB |
| Big ("4×6") | 4 × 6 cells: two L-shapes, two 2×3 blocks | 32 | 67,108,864 | 268 MB |

A lookup is a few bit shifts and one memory read, so the network is evaluated hundreds of
thousands of times per second on one core and needs no GPU.

### Learning: TD(0) on afterstates (`src/train.cpp`)

The agent learns by playing against the game, starting from all-zero weights.

1. On each board it tries every valid move and plays the one with the highest
   `r + V(a)`: merge points now plus the value of the afterstate `a`.
2. Once the next move is chosen, the previous afterstate `a'` gets its target:
   `target = r_next + V(a_next)`, or 0 when the game is over.
3. The weights used by `a'` move toward it:
   `V(a') ← V(a') + α (target − V(a'))`, the change split equally over its lookups.

The reward is the game's own score, with no discount and no shaping, so `V` estimates the
points still to come. There is no ε-exploration: the random tiles already make every game
different.

**Temporal coherence (TC)**, `--tc`: instead of one learning rate for all weights, each weight
keeps the sum of its past changes `E` and of their sizes `A`, and scales its change by
`|E| / A` (1 at first). A weight whose errors keep the same sign keeps learning at full rate;
one whose errors go up and down (only noise left) settles towards 0. This replaces the manual
0.1 → 0.01 schedule and was the largest gain of the project. `E` and `A` triple the memory
while training (~800 MB for the big network) and are saved next to the network (`*.bin.tc`)
so a run can be stopped and resumed.

**Restarts**, `--restart P`: when a game started from scratch first makes the 16384 tile, its
board is kept (the last 1,000 of them). Each new game starts from one of those boards with
probability P, so the network practises the late game more often than full games alone allow.

### Search: expectimax (`src/search.hpp`)

On our turn the search takes the best move (max); on the game's turn it averages over every
possible tile, a 2 or a 4 on each empty cell, weighted by its probability (expectation).
At the leaves it uses the network's value.

- `--depth D`: how many of our moves it looks at (1 = the network alone).
- `--cutoff 0.0001`: a branch less likely than 0.01% is not explored further.
- `--deep-empty N`: one more move when the board has N or fewer empty cells (crowded boards
  are the dangerous ones, and have few possible tiles, so the extra move is cheap).
- `--deep-sum S`: one more move when the tiles add up to S or more (the last stretch before
  the next big tile).
- A table of boards already scored is kept during each decision.

Final setting: depth 3, +1 at ≤ 3 empty cells, +1 at tile sum ≥ 28,672.

### Evaluation (`src/evaluate.cpp`)

Each evaluation plays N games, game `g` with seed `first_seed + g`, so every agent faces the
same starting positions and the same random numbers. Development decisions used seeds 0-99;
final numbers use 1,000 games on seeds 1000-1999, which no decision used. Games run in
parallel threads with identical results whatever the thread count. With 100 games, a share
near 50% is uncertain by about ±5 points; with 1,000, by about ±1.6.

## Experiments

### Learning curves

![Big network learning curves](docs/img/learning_curves.png)

With one learning rate (grey), the big network was still climbing slowly after a million games,
and dropping the rate to 0.01 gave a one-off jump to 147,846. TC (blue) learned faster from the
first games and ended at 233,203 after 2 million games, against 147,846. Restarts (orange) kept the curve rising slowly.

![Share of training games reaching 8192 and 16384](docs/img/training_tiles.png)

The extra columns in the TC logs show why the late game was weak: early in training almost no
game reached 16384, so the weights for those boards were barely trained. No training game ever
reached 32768 with the network alone.

![Small network learning curve](docs/img/small_learning_curve.png)

The small network learns in a couple of minutes and plateaus around 41,000 at α = 0.1; α = 0.01 lifts it to
about 50,000. TC reached the same plateau without the manual switch: for the small network the
limit is its size, not its learning rate.

### All evaluations

Search columns: depth / extra move at ≤ N empty cells / extra move at tile sum ≥ S.
Seeds 0-99 unless noted. Full log with dates and timings: [docs/RESULTS.md](docs/RESULTS.md).

| Network | Training | Search | Mean | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| Random / corner / greedy rules | — | — | 1,070 / 2,762 / 2,961 | 0% | 0% | 0% | 0% |
| Small | 100k games, α 0.1 (2 min) | none | 42,563 | 43% | 0% | 0% | 0% |
| Small | + 100k games, α 0.01 (3 min) | none | 53,979 | 63% | 0% | 0% | 0% |
| Small | same | 2 | 87,642 | 96% | 24% | 0% | 0% |
| Small | same | 3 | 116,131 | 100% | 53% | 3% | 0% |
| Small | same | 3 / 3 | 138,422 | 100% | 73% | 4% | 0% |
| Big | 1M games α 0.1 + 300k α 0.01 (3 h) | 3 | 230,620 | 100% | 98% | 48% | 0% |
| Big | same | 3 / 3 | 251,801 | 100% | 99% | 60% | 0% |
| Big | same | 3 / 3, 1,000 games | 256,041 | 100% | 99% | 62% | 0% |
| Big | TC, 1M games (4 h 47 min) | 3 / 3 | 338,577 | 99% | 99% | 95% | 4% |
| Big | TC, 2M games | 3 / 3 | 341,540 | 100% | 100% | 92% | 1% |
| Big | TC 2M + 375k with restarts | 3 / 3 | 363,423 | 100% | 100% | 99% | 4% |
| Big | TC 2M + 1M with restarts | 3 / 3, 1,000 games | 349,220 | 100% | 99.6% | 93.4% | 2.0% |
| **Big** | **same** | **3 / 3 / 28,672, 1,000 games** | **351,768** | **100%** | **99.6%** | **93.4%** | **2.8%** |

Two lessons from this table. First, 100-game results near the top are optimistic: the restart
network's 99% for 16384 on seeds 0-99 became 93.4% on 1,000 unseen games. Second, search depth
matters most where the board is crowded or close to the next big tile: spending it only there
gives most of the benefit of searching deeper everywhere, at a fraction of the time.

## What did not work

| Idea | Result |
|---|---|
| TC on the small network | Same plateau as α 0.1 → 0.01 (search 2: 83,542 vs 87,642). Its limit is its size. |
| Another million TC games (1M → 2M) | 16384 95% → 92%, 32768 4% → 1%: within noise. The training stopped paying. |
| Tile downgrading: score boards with a 16384 as if the tiles above a missing value were one step smaller | 255,670 vs 251,801, 16384 60% in both: no change. |
| Restarts from later boards (16384 and tile sum ≥ 28,672) | 345,142 vs 349,220 on the same 1,000 games (−4,078 ± 2,549), 32768 in 9 games vs 20. Restarted games almost never made 32768 with the network alone (0.0-0.1%), so there was little success to learn from. |

## Reproducing the results

Requirements: g++ 10+ (C++20), CMake 3.16+, ~1 GB free RAM for TC training of the big network.

```bash
cmake -S . -B build && cmake --build build -j
(cd build && ctest)                        # engine, network and search tests
```

Baselines and the small network (minutes):

```bash
./build/evaluate --policy corner
./build/train --network small --games 100000 --save weights/small.bin
./build/train --load weights/small.bin --alpha 0.01 --games 100000 --seed 1100000 --save weights/small_lr001.bin
./build/evaluate --policy search --weights weights/small_lr001.bin --depth 3
```

Final agent (about 17 hours of training in total; each step can be stopped with Ctrl+C and
resumed with `--load` on its own output and the same `--log`):

```bash
./build/train --network big --tc --games 1000000 --report 10000 --save-every 50000 \
    --save weights/big_tc.bin
./build/train --load weights/big_tc.bin --tc --games 1016915 --report 10000 --save-every 50000 \
    --save weights/big_tc2.bin --log results/big_tc_training.csv
./build/train --load weights/big_tc2.bin --tc --restart 0.5 --games 1000363 --report 10000 \
    --save-every 50000 --save weights/big_restart.bin
./build/evaluate --policy search --weights weights/big_restart.bin \
    --depth 3 --deep-empty 3 --deep-sum 28672 --games 1000 --seed 1000 --csv results/final.csv
```

The original runs were stopped and resumed once in each of the last two steps, which changes
the training seeds and the restart pool, so a rerun gives close but not identical numbers.
Every evaluation of a given network is exactly reproducible.

Charts and media:

```bash
python3 tools/make_charts.py                # docs/img/*.png from results/*.csv (needs matplotlib)
g++ -std=c++20 -O3 -march=native -pthread -I src tools/record.cpp -o build/record
./build/record weights/big_restart.bin results/replay.csv 0 50 32768   # first game reaching 32768
python3 tools/make_gif.py results/replay.csv docs/img/game.gif         # needs cairocffi, pillow
```

## Repository layout

| Path | Contents |
|---|---|
| `src/board.hpp` | Bitboard engine: moves, afterstates, random tiles, rules |
| `src/rng.hpp` | xoshiro256** generator, identical games on every machine |
| `src/ntuple.hpp` | n-tuple network: value, TD update, TC update, save/load |
| `src/policies.hpp` | Baseline players (random, corner, greedy) and the network player |
| `src/search.hpp` | Expectimax player, adaptive depth, tile downgrading |
| `src/train.cpp` | Training: TD(0) on afterstates, TC, restarts, progress logs |
| `src/evaluate.cpp` | Fixed-seed evaluation, threads, per-game CSV, diagnosis |
| `tests/` | Engine (1.8M checks), network, search tests |
| `tools/` | Charts, game recording, GIF and video rendering |
| `docs/DECISIONS.md` | Design decisions and why |
| `docs/RESULTS.md` | Every evaluation, in the order it was run |
| `docs/img/` | README charts and GIF |
| `results/` | Training logs and 1,000-game evaluations (other outputs are not committed) |
| `weights/` | Trained networks (not committed: 268 MB each) |

## Limitations

- 4 bits per cell cap tiles at 32768; the engine never merges two 32768s, so 65536 is
  unreachable. No game came close to needing it.
- Results on seeds 0-99 were used for every decision; only the 1,000-game results on seeds
  1000-1999 are unbiased.
- 32768 is reached in 1-3% of games, so even 1,000 games give only 20-30 successes: differences
  of a few games are not significant.
- The agent plays this repository's copy of the original rules. It has not been run on the
  website.

## References

- M. Szubert, W. Jaśkowski. *Temporal Difference Learning of N-Tuple Networks for the Game 2048*.
  IEEE CIG 2014. [project page](https://www.cs.put.poznan.pl/mszubert/projects/2048.html) — the
  TD-afterstate method used here.
- W. Jaśkowski. *Mastering 2048 with Delayed Temporal Coherence Learning, Multi-Stage Weight
  Promotion, Redundant Encoding and Carousel Shaping*. IEEE ToG, 2018.
  [arXiv:1604.05085](https://arxiv.org/abs/1604.05085) — TC learning, multi-stage networks.
- H. Guei, L.-P. Chen, I-C. Wu. *Optimistic Temporal Difference Learning for 2048*. IEEE ToG, 2021.
  [arXiv:2111.11090](https://arxiv.org/abs/2111.11090) — state of the art for learning-based agents.
- [ziap/2048-tdl](https://github.com/ziap/2048-tdl) — open-source n-tuple agent with TC and restarts.
- [R. Xiao, *Writing a 2048 AI*](https://www.robertxiao.ca/hacking/2048-ai/) — expectimax with a
  hand-written evaluation.
- The DQN comparison is a separate write-up whose appendix (DQN + expectimax, laptop CPU) was the
  starting point of this project.
