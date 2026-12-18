# Real track layouts

Produced by `python junction_study.py`: 30 runs per layout and noise level, running lines within 2,000 m of each station (OpenStreetMap, saved in `data/junctions/`).

## Fixes on the correct track, 8 m GPS noise (mean of runs; worst run in brackets)

| Layout | Nearest track | HMM (Viterbi) |
|---|---|---|
| Clapham Junction | 42.3% (18.1%) | 74.1% (32.2%) |
| Crewe | 50.9% (35.2%) | 83.0% (28.5%) |
| Derby | 34.1% (19.6%) | 68.3% (4.9%) |
| York | 53.9% (42.4%) | 92.1% (34.9%) |

## Defects on the correct track, all layouts

| Method | Defects |
|---|---|
| HMM (Viterbi) | 969 of 1198 (80.9%) |
| Nearest track | 559 of 1198 (46.7%) |

## By GPS noise, all layouts

| GPS noise | Nearest track | HMM (Viterbi) |
|---|---|---|
| 4 m | 58.9% | 90.8% |
| 8 m | 45.3% | 79.4% |
| 16 m | 36.1% | 63.6% |

## Predictions (written before the first run) and outcomes

- HMM places more fixes on the right track than nearest snapping at every layout (8 m noise). **Held**: HMM ahead at all 4 layouts, by 31.8 points to 38.2 points.
- The gain is smaller than on the synthetic network (60% -> 96%), because real layouts are not all long parallel pairs. **Held**: average gain 34.1 points against 36.4 points on the synthetic network; both methods scored lower on real track.
- Both methods get worse as noise rises from 4 to 16 m; nearest snapping falls faster. **Did not hold**: from 4 to 16 m, nearest fell 22.8 points (39% of its score), HMM fell 27.2 points (30% of its score).
- HMM places at least 90% of defects on the right track at 8 m noise. **Did not hold**: HMM placed 80.9% of defects on the right track.
