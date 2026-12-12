# Design decisions

Goal: reach the 4096 tile (about 40,000+ points) in most games, then push further.
Decided on 7 December 2026.

## Approach

| Area | Decision | Why |
|---|---|---|
| Language | C++ for everything heavy (engine, training, search). Python only later, for charts and the web demo | Training needs hundreds of millions of moves |
| Training environment | Our own copy of the game, never the website | A browser does about 10 moves per second; the engine does tens of millions |
| Rules | Exactly the original game: new tile on a uniformly random empty cell, 2 at 90% / 4 at 10%; each tile merges once per move; invalid moves (nothing changes) are never played | play2048.co runs the original game by Gabriele Cirulli |
| Board storage | One 64-bit number, 4 bits per cell holding the exponent (0 = empty, 11 = 2048). Moves are row-table lookups | Speed. Limit: tiles stop at 32768 |
| Random numbers | Our own generator (xoshiro256**), seeded per game | `std::` distributions differ between compilers; we want seed 42 to be the same game everywhere |
| Move limit | None. Safety cap of 100,000 moves, reported as "cut off", not as a loss | With invalid moves excluded every game ends on its own |
| Model | n-tuple network. Test version: 4-cell patterns (rows, columns, 2x2 squares). Main version: the standard 4x6 network, four 6-cell shapes, each also used in its 8 rotations and reflections (~270 MB) | Fast lookups, proven on 2048, fits a laptop |
| Learning | TD(0) on afterstates: play the move with the best (merge points + value of the afterstate); after the next move, move the previous afterstate's value toward (next merge points + next afterstate's value); 0 at game over | Szubert and Jaśkowski's method |
| Reward | Merge points only. No discount, no empty-cell bonus | The value then means "expected future score"; the agent finds strategies itself |
| Exploration | None (always the best move). If learning stalls: optimistic initial values | Random tiles already make every game different |
| Learning rate | 0.1 shared across the lookups, lowered to 0.01 later | Standard starting point, tuned with learning curves |
| Training length | Test version ~100,000 games; 4x6 version ~1 million games, saved every 50,000 | |
| Search (playing only) | Expectimax with the network's values at the leaves, cut off below 0.01% probability, maximum depth 3 rounds to start, cache of scored boards | Cutting unlikely branches deepens the search exactly on crowded boards |
| Evaluation | 100 games on seeds 0-99 during development; 1,000 unseen games (seeds 1000+) for final numbers. Share reaching each tile, mean, median | Same method as the reference write-up; fair comparisons |
| Hardware | Laptop CPU. No cloud GPU | n-tuple networks are lookup tables: GPUs don't help |

## Decided against

- **DQN with a standard neural network**: the reference agent's network alone never reached 2048.
- **Imitation learning / recorded games**: we train from scratch.
- **Banned moves** (e.g. never "up"): they cap strength. Preferences belong in the board score.

## Conventions

- Moves are numbered like the original game's code: 0 up, 1 right, 2 down, 3 left.
- Cell `i = 4*row + col`, row 0 at the top, col 0 on the left.
- Game `g` of an evaluation uses seed `first_seed + g`.

## Open

- Check on play2048.co during the demo step that its tile spawning matches the original code.

## Decided later (8-12 December 2026)

| Area | Decision | Why |
|---|---|---|
| Search depth | Depth 3, one more move at <= 3 empty cells, one more at tile sum >= 28,672 | Extra depth pays where the board is crowded or close to the next big tile; elsewhere it mostly costs time |
| Learning rate | Temporal coherence (TC): each weight has its own rate, \|E\|/A | Big network: 16384 from 60% to 95% (seeds 0-99); replaced the manual 0.1 -> 0.01 schedule |
| Late-game practice | Restarts: half of the games start from a board where an earlier game first made 16384 | 16384 92% -> 99% on seeds 0-99 after 375k games; 93.4% on the final 1,000-game check |
| Final agent | `weights/big_restart.bin` with the search above | 1,000 unseen games: mean 351,768, 16384 93.4%, 32768 2.8% |
| Rejected | Tile downgrading, restarts from later boards, more training of the same kind, larger (8x6) network | No measurable gain, or a cost (nights of training, 2x slower play) out of proportion to the expected gain. Details in RESULTS.md |
| Results in git | Training logs and 1,000-game CSVs are committed; weights, replays and videos are not | The README charts can be rebuilt from the repository alone |
