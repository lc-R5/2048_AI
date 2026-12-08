# Results log

Every evaluation, in the order it was run. "Reaches" = share of games in which
that tile appeared. 100 games on seeds 0-99 unless stated otherwise.

| Date | Version | Play | Mean | Median | 256 | 512 | 1024 | 2048 | 4096 | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | random | Random valid move | 1,070 | 880 | 12% | 0% | 0% | 0% | 0% | |
| 2026-12-07 | corner | Down > left > right > up | 2,762 | 2,626 | 54% | 4% | 0% | 0% | 0% | |
| 2026-12-07 | greedy | Most merge points now | 2,961 | 2,632 | 52% | 14% | 0% | 0% | 0% | 10,000 games (seeds 1000-10999): mean 3,016, 512 in 12% |
| 2026-12-08 | small | Network alone, 100k games at learning rate 0.1 (2 min) | 42,563 | 36,032 | 100% | 98% | 96% | 80% | 43% | weights/small.bin |

For reference, the first DQN in the reference write-up averaged 914, below a
random player; its masked version (2,507) was still below the corner rule.
