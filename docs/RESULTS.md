# Results log

Every evaluation, in the order it was run. "Reaches" = share of games in which
that tile appeared. 100 games on seeds 0-99 unless stated otherwise.

| Date | Version | Play | Mean | Median | 256 | 512 | 1024 | 2048 | 4096 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | random | Random valid move | 1,070 | 880 | 12% | 0% | 0% | 0% | 0% | |
| 2026-12-07 | corner | Down > left > right > up | 2,762 | 2,626 | 54% | 4% | 0% | 0% | 0% | |
| 2026-12-07 | greedy | Most merge points now | 2,961 | 2,632 | 52% | 14% | 0% | 0% | 0% | 10,000 games (seeds 1000-10999): mean 3,016, 512 in 12% |
| 2026-12-08 | small | Network alone, 100k games at learning rate 0.1 (2 min) | 42,563 | 36,032 | 100% | 98% | 96% | 80% | 43% | weights/small.bin |
| 2026-12-08 | small_lr001 | Network alone, then 100k more games at learning rate 0.01 (3 min) | 53,979 | 60,244 | 100% | 100% | 99% | 92% | 63% | weights/small_lr001.bin |
| 2026-12-08 | small_lr001 | Search, 2 moves ahead, cutoff 0.01% | 87,642 | 79,142 | 100% | 100% | 100% | 100% | 96% | 8192: 24%. 3 s |
| 2026-12-08 | small_lr001 | Search, 3 moves ahead, cutoff 0.01% | 116,131 | 121,090 | 100% | 100% | 100% | 100% | 100% | 8192: 53%, 16384: 3%. 77 s on 2 threads |
| 2026-12-09 | small_lr001 | Search, 3 moves ahead, +1 move at <= 2 empty cells | 133,084 | 155,140 | 100% | 100% | 100% | 100% | 99% | 8192: 65%, 16384: 2%. 142 s on 2 threads |
| 2026-12-09 | small_lr001 | Search, 3 moves ahead, +1 move at <= 3 empty cells | 138,422 | 154,938 | 100% | 100% | 100% | 100% | 100% | 8192: 73%, 16384: 4%. 292 s on 2 threads |
| 2026-12-09 | big | Search, 3 moves ahead, cutoff 0.01% | 230,620 | 177,364 | 100% | 100% | 100% | 100% | 100% | 8192: 98%, 16384: 48%. 110 s on 8 threads |
| 2026-12-09 | big | Same, **1,000 unseen games (seeds 1000-1999)** | 236,225 | 246,202 | 100% | 100% | 100% | 100% | 99.9% | 8192: 98%, 16384: 51%. One game ended at 4,172 points. 21 min on 8 threads |
| 2026-12-09 | big | Search, 3 moves ahead, +1 move at <= 2 empty cells | 243,476 | 266,466 | 100% | 100% | 100% | 100% | 100% | 8192: 99%, 16384: 54%. 288 s on 8 threads |
| 2026-12-09 | big | Search, 3 moves ahead, +1 move at <= 3 empty cells | 251,801 | 285,928 | 100% | 100% | 100% | 100% | 100% | 8192: 99%, 16384: 60%. 651 s on 8 threads |
| 2026-12-09 | big | Same, **1,000 unseen games (seeds 1000-1999)** | 256,041 | 286,564 | 100% | 100% | 100% | 100% | 100% | 8192: 99%, 16384: 62%, 32768: 0%. Max 387,448. 101 min on 8 threads |

Big network training: 1,000,000 games at learning rate 0.1 (about 2 h 10 min; training-game mean
16,129 after 10k games, 66,691 after 110k, 125,537 after 910k, still rising slowly), then 300,000
games at 0.01 (45 min; jumped to ~145,000 within 40k games, plateau ~147,800, network alone
reaching 8192 in ~82% of training games).

For reference, the first DQN in the reference write-up averaged 914, below a
random player; its masked version (2,507) was still below the corner rule.
| 2026-12-09 | big | Search, 3 moves ahead, +1 move at <= 3 empty cells, tile downgrading from 16384 | 255,670 | 281,322 | 100% | 100% | 100% | 100% | 100% | 8192: 99%, 16384: 60%, 32768: 0%. No real change vs. without downgrading (251,801, 60%). 617 s on 8 threads |
| 2026-12-10 | big_tc | Search, 3 moves ahead, +1 move at <= 3 empty cells | 338,577 | 342,882 | 100% | 100% | 100% | 100% | 99% | 8192: 99%, 16384: 95%, **32768: 4%** (first time). Max 577,444. 816 s on 8 threads |
| 2026-12-11 | big_tc2 | Search, 3 moves ahead, +1 move at <= 3 empty cells | 341,540 | 370,218 | 100% | 100% | 100% | 100% | 100% | 8192: 100%, 16384: 92%, 32768: 1%. Min 171,672. 930 s on 8 threads |
| 2026-12-11 | big_restart | Search, 3 moves ahead, +1 move at <= 3 empty cells | 363,423 | 376,592 | 100% | 100% | 100% | 100% | 100% | 8192: 100%, 16384: 99%, 32768: 4%. Max 620,476 (best so far). 1027 s on 8 threads |
| 2026-12-12 | big_restart (1,000,363 restart games) | Same, **1,000 unseen games (seeds 1000-1999)** | 349,220 | 365,924 | 100% | 100% | 100% | 100% | 100% | 8192: 100%, 16384: 93%, 32768: 2% (20 games). Min 52,196, max 624,508. 149 min on 8 threads |
| 2026-12-12 | big_restart2 | Same, **1,000 unseen games (seeds 1000-1999)** | 345,142 | 362,380 | 100% | 100% | 100% | 100% | 100% | 8192: 100%, 16384: 94%, 32768: 1% (9 games). 134 min on 8 threads |
| 2026-12-12 | big_restart + --deep-sum 28672 | Same, **1,000 unseen games (seeds 1000-1999)** | 351,768 | 366,886 | 100% | 100% | 100% | 100% | 100% | 8192: 100%, 16384: 93%, 32768: 3% (28 games). 220 min on 8 threads |

## Diagnosis: how the big network's games end

Big network, search 3 moves ahead, +1 move at <= 3 empty cells, seeds 0-99
(`results/big_diag.csv`; run on 2026-12-09, same mean as the earlier run: 251,801).

| What | Result |
|---|---|
| Largest tile when the game ended | 16384: 60 games, 8192: 39 games, 4096: 1 game |
| Where that largest tile was at the end | corner: 19, edge (not corner): 52, middle: 29 |
| Moves survived after making 16384 | median 3,690 |
| Sum of all tiles at the end | games ending at 8192: median 16,116 (16384 needs 16,384); games ending at 16384: median 24,540 (32768 needs 32,768) |

Reading: 4 in 10 games die at the 8192 stage, just before making 16384, so the weak
point is not only the very late game. At death the largest tile is in a corner in only
19 games, but that may be a result of the board breaking down rather than its cause.
The training log does not track 16384, so we do not know how often training games see it.

## Experiment: tile downgrading (no gain)

Idea: the network rarely saw boards with very large tiles in training, so score them as
an earlier-stage board it knows better. `--downgrade N` (off by default): when the largest
tile is 2^N or more, find the smallest value from 2048 upward that is missing from the
board, and move every tile above it down one step. This keeps the same merges and moves
possible (checked by `tests/test_search.cpp`).

A first draft halved every tile instead, which makes 2s and 4s equal. On the small network
(search 2 moves ahead) it played worse (mean 82,643-83,224 vs 87,642); it was replaced.

Gap version, seeds 0-99:

| Network, search | Setting | Mean | Largest milestone |
|---|---|---|---|
| Small, 2 moves ahead | none | 87,642 | 8192: 24% |
| Small, 2 moves ahead | from 8192 | 88,751 | 8192: 24% |
| Small, 2 moves ahead | from 4096 | 82,150 | 8192: 14% |
| Big, 3 moves + 1 at <= 3 empty | none | 251,801 | 16384: 60% |
| Big, 3 moves + 1 at <= 3 empty | from 16384 | 255,670 | 16384: 60% |

No real gain: scoring late boards as if they were earlier ones is not what is missing.
The option stays in the code so the result can be reproduced.

## Experiment: temporal coherence (TC) learning, small network

`train --tc`: every weight adapts its own learning rate (|sum of changes| / sum of sizes),
instead of the manual 0.1 -> 0.01 schedule. Both trained for 200,000 games in total. Seeds 0-99:

| Small network | Network alone: mean | 4096 | Search 2 moves: mean | 8192 |
|---|---|---|---|---|
| 100k games at 0.1, then 100k at 0.01 | 53,979 | 63% | 87,642 | 24% |
| 200k games with TC (alpha 1.0) | 47,187 | 54% | 83,542 | 24% |

TC learns faster early (training mean 48,782 after 100k games, against about 41,000 at
0.1) but levels off at the same place (training mean about 50,400). The small network's
limit is its size, not its learning rate, so this does not settle whether TC helps the
big network, whose late-game patterns are rarely seen and could keep a high rate.

## Big network with TC (`weights/big_tc.bin`)

`train --network big --tc --games 1000000` (alpha 1.0, 4 h 47 min on the laptop, ~800 MB RAM).
Training-game mean score (network alone, while learning) at the same number of games:

| Games | big.bin (0.1, then 0.01 from 1,000,000) | big_tc.bin (TC) | TC: 8192 / 16384 |
|---|---|---|---|
| 10,000 | 16,129 | 32,088 | 0% / 0% |
| 100,000 | 63,988 | 114,241 | 57% / 2% |
| 300,000 | 103,404 | 161,845 | 76% / 22% |
| 500,000 | 114,459 | 183,056 | 82% / 32% |
| 1,000,000 | 127,125 | 210,680 | 86% / 46% |
| 1,300,000 | 147,846 (after 300k at 0.01) | | |

TC beats the manual schedule at every point, and after 1M games is 63,000 points above
where big.bin ended after 1.3M. It was still rising slowly (about +1,000 per 50,000 games).
Unlike the small network, the big one was limited by its learning rate, not its size.

With the search (3 moves ahead, +1 at <= 3 empty cells, seeds 0-99), big_tc.bin scores
mean 338,577 against 251,801 for big.bin: 16384 in 95% of games (was 60%) and the first
32768 tiles (4%).

big_tc2.bin = big_tc.bin trained for 1,016,915 more games with TC (2,016,915 in total;
stopped and resumed once). Training mean 210,680 -> 233,203, 16384 in training games
46% -> 57%, 32768 still 0%. With the search: mean 341,540 (was 338,577), median 370,218
(was 342,882), no early deaths (minimum 171,672, was 45,300), but 16384 92% (was 95%) and
32768 1% (was 4%). Within noise of big_tc.bin: more of the same training has stopped paying.
Training games never reach 32768, so the network never practises that stage.

## Restarts from late boards (`train --restart P --restart-tile T`)

When a game started from scratch first makes tile T, its board is kept (the last 1,000).
Each new game starts from one of them with probability P. Progress lines count only the
games from scratch; the last column is the share of restarted games making the next tile.

Check on the small network (continuing small_tc.bin with TC for 100,000 games; it never
makes 16384, so T = 4096), search 2 moves ahead, seeds 0-99:

| Small network | Mean | 4096 | 8192 | Training time |
|---|---|---|---|---|
| No restarts | 81,643 | 96% | 22% | 2:32 |
| Restarts, P = 0.5 from 4096 | 85,540 | 98% | 22% | 1:52 |

No measurable difference: the small network is limited by its size at that stage
(restarted games made 8192 in only about 2% of cases, from 1.9% to 2.2%). The
mechanism works and saves time; the real test is the big network.

Big network: big_tc2.bin trained 375,363 more games with TC and restarts (P = 0.5 from
16384; 187,482 restarted games, 1 h 56 min, stopped with Ctrl+C). In training, no
restarted game made 32768 (the network alone never does), and games from scratch stayed
at a mean of about 228,000. With the search, seeds 0-99:

| Network | Mean | Median | Min | 16384 | 32768 | Max |
|---|---|---|---|---|---|---|
| big_tc2.bin | 341,540 | 370,218 | 171,672 | 92% | 1% | 576,800 |
| big_restart.bin | 363,423 | 376,592 | 168,332 | 99% | 4% | 620,476 |

16384 from 92% to 99% is about 2.4 standard errors: probably real. The mean (+22,000,
about 1.5 standard errors) and 32768 (1 vs 4 games) are within noise on 100 games.

### Final check of big_restart.bin (1,000,363 games of TC + restarts on top of big_tc2.bin)

Search 3 moves ahead, +1 at <= 3 empty cells, 1,000 unseen games (seeds 1000-1999),
`results/big_restart_1000.csv`. Same games and search as the big.bin final check:

| Network | Mean | Median | 16384 | 32768 |
|---|---|---|---|---|
| big.bin (0.1 -> 0.01) | 256,041 | 286,564 | 62% | 0% |
| big_restart.bin (TC + restarts) | 349,220 (+/- 2,000) | 365,924 | 93% (+/- 0.8) | 2% (20 games) |

The 99% for 16384 on seeds 0-99 (375k version) was partly luck: 93% on 1,000 games.

How the 1,000 games ended (largest tile): 4096: 4, 8192: 62, 16384: 914, 32768: 20.
Games that ended at 16384 had a median sum of tiles of 30,614: 2,154 short of the
32,768 needed for the next tile (with big.bin: 24,540). They survived a median of 6,458
moves after making 16384. The agent now dies at the doorstep of 32768, while chaining
16384 + 8192 + 4096 + ... together.

### Restarts from later boards: no gain (big_restart2.bin)

big_restart.bin trained 1,000,000 more games with TC and restarts (P = 0.5) from boards
with a 16384 and tiles adding up to 28,672+ (`--restart-sum 28672`), 3 h 29 min. Training
games from scratch stayed at a mean of about 234,000; restarted games made 32768 in
0.0-0.1% of cases all night, even starting 4,096 points away from it.

Same search, 1,000 unseen games (seeds 1000-1999): mean 345,142 against 349,220 for
big_restart.bin. Game by game the difference is -4,078 +/- 2,549 (noise). 32768 in 9 games
against 20 (about 2 standard errors: possibly worse). Games ending at 16384 still died
with a median tile sum of 30,180. big_restart.bin stays the best agent.
Reading: the network alone (no search) almost never completes the last chain to 32768,
so restarted games there give it almost no successful examples to learn from.

### Deeper search in the last stretch (`evaluate --deep-sum`)

One more move of search when the tiles on the board add up to S or more (adds to
`--deep-empty`). Small network, search 2 moves ahead, seeds 0-99:

| Small network | Mean | 8192 | 16384 | Time (2 threads) |
|---|---|---|---|---|
| Search 2 | 87,642 | 24% | 0% | 3 s |
| Search 2, +1 at tile sum >= 7,168 | 116,403 | 56% | 2% | 23 s |
| Search 3 always (reference) | 116,131 | 53% | 3% | 77 s |

Big network (big_restart.bin), search 3 + 1 at <= 3 empty cells, seeds 1000-1099 (the
first 100 games of the final check, so the same games as big_restart_1000.csv):

| Search | Mean | Median | 16384 | 32768 | Time (8 threads) |
|---|---|---|---|---|---|
| Without --deep-sum (from big_restart_1000.csv) | 346,239 | 366,920 | 94% | 0 games | about 890 s |
| --deep-sum 28672 | 357,136 | 368,856 | 94% | 5 games | 1,349 s |

Game by game: +10,897 +/- 4,410 points (about 2.5 standard errors); 41 games better,
26 worse, 33 identical (they never reached the last stretch, so the search did not change).

Full check, 1,000 games (seeds 1000-1999), same games as big_restart_1000.csv:
mean 351,768 against 349,220. Game by game +2,548 +/- 1,260 (about 2 standard errors):
a small gain, much smaller than the +10,897 seen on the first 100 games. 379 games better,
292 worse, 329 identical. 32768 in 28 games against 20, but only 1 game made it with both
settings (27 only with --deep-sum, 19 only without): which game reaches 32768 is mostly
luck, and 28 vs 20 is not a significant difference. Cost: 13,228 s against 8,924 s (+48%).
Games ending at 16384 still died with a median tile sum of 30,720.
