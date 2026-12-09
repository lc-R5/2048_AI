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
| 2026-12-09 | big | Search, 3 moves ahead, cutoff 0.01% | 230,620 | 177,364 | 100% | 100% | 100% | 100% | 100% | 8192: 98%, 16384: 48%. 110 s on 8 threads |

Big network training: 1,000,000 games at learning rate 0.1 (about 2 h 10 min; training-game mean
16,129 after 10k games, 66,691 after 110k, 125,537 after 910k, still rising slowly), then 300,000
games at 0.01 (45 min; jumped to ~145,000 within 40k games, plateau ~147,800, network alone
reaching 8192 in ~82% of training games).

For reference, the first DQN in the reference write-up averaged 914, below a
random player; its masked version (2,507) was still below the corner rule.
