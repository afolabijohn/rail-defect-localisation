# Rail Defect Localisation with a Topology-Aware Network Graph

**[Watch it work on real track at Clapham Junction, in plain English](https://afolabijohn.github.io/rail.html)**

When an inspection train detects a rail defect, the alert is only useful if maintenance teams know exactly **which track** it is on and **where along that track** it sits. GPS alone is not good enough for this. Consumer GNSS is typically accurate to several metres, multi-track railways have lines only about 4.5 m apart, and signals bounce off cuttings, bridges and buildings.

This project builds a railway network graph from OpenStreetMap, simulates an inspection run with realistic GPS errors and defect detections, and compares two ways of turning noisy GPS into a track position:

1. **Nearest track snapping**: snap each GPS fix to the closest line on its own.
2. **Hidden Markov Model map matching**: use the network's topology to find the most likely path, following Newson and Krumm (2009), and decode it with the Viterbi algorithm.

## Results

Averaged over 30 simulated runs on a double-track line with crossovers (GPS noise 8 m, 4% multipath outliers, 3% dropouts):

| Method | Correct track | Worst run | Median position error | Defects placed on correct track |
|---|---|---|---|---|
| Nearest track | 59.7% | 55.0% | 6.3 m | 176 of 299 (59%) |
| **HMM (Viterbi)** | **96.1%** | 66.9% | **5.6 m** | **289 of 299 (97%)** |

Raw GPS median error across the same runs was 9.6 m.

**What this shows.** Nearest track snapping is little better than a coin toss on parallel lines, because noise regularly pushes a fix closer to the wrong track. The HMM knows a train cannot jump between lines without a crossover, so it keeps the trajectory physically consistent, and it nearly always places defects on the right line.

**An honest limitation.** In about 1 run in 10, the HMM commits to the wrong parallel line for an entire section between crossovers (the worst run above). Both tracks are topologically valid there, and 4.5 m spacing is within GPS noise, so the GPS data cannot reliably separate them. I tested a robust Huber emission model to reduce the influence of outliers; it helped slightly but cannot remove an ambiguity that is in the data itself. In a production system this is where extra information comes in: RTK GNSS, wheel odometry, the planned route, or track identification from the inspection equipment.

## Real track layouts

The test network above was built to be hard, so I repeated the comparison on the real running lines within 2 km of four busy UK stations, taken from OpenStreetMap. The design and four predictions were written and committed before the first run (`junction_study.py`). The GPS is still simulated: no public data records both a train's GPS and the track it was really on.

Fixes on the correct track, 30 runs per station, GPS noise 8 m (worst run in brackets):

| Station | Nearest track | HMM (Viterbi) |
|---|---|---|
| Clapham Junction | 42.3% (18.1%) | 74.1% (32.2%) |
| Crewe | 50.9% (35.2%) | 83.0% (28.5%) |
| Derby | 34.1% (19.6%) | 68.3% (4.9%) |
| York | 53.9% (42.4%) | 92.1% (34.9%) |

* The HMM was ahead at every station, by 32 to 38 percentage points.
* Both methods did worse than on the test network. Stations have many tracks side by side, not just two.
* It placed 80.9% of defects on the right track (nearest track: 46.7%). I had predicted at least 90%, so that prediction failed.
* I also predicted nearest-track snapping would fall off faster as GPS got worse. It didn't in percentage points: from 4 m to 16 m noise it fell 22.8 points and the HMM fell 27.2.
* The worst run (Derby, 4.9%) followed the parallel line about 4.6 m away for almost the whole journey: the same limitation as on the test network.

Full tables and the scored predictions are in `results/junctions.md`. The layouts are saved in `data/junctions/` so the study reruns on exactly the same track (© OpenStreetMap contributors, ODbL).

## How it works

```
OpenStreetMap ──► network graph (NetworkX, British National Grid metres)
                     │
                     ├─► simulate run: true path, noisy GPS, defect alerts
                     │
                     ├─► candidate track positions within 60 m (R-tree index)
                     │
                     ├─► HMM: emission = how close the fix is to the track
                     │        transition = network distance vs straight-line distance
                     │        decode = Viterbi
                     │
                     └─► evaluation + interactive Folium map
```

* `railloc/network.py` downloads running lines with osmnx (excluding yards and sidings), projects them to EPSG:27700 and builds an undirected graph where every edge carries its geometry. A synthetic double-track network is included for testing.
* `railloc/simulate.py` drives a train along a real path at 20 m/s and generates GPS fixes with Gaussian noise, multipath outliers and dropouts, plus defect detections.
* `railloc/matching.py` contains both matchers. Route distances between candidates are computed with cached Dijkstra searches over the graph.
* `railloc/evaluate.py` measures position error, the share of fixes on the correct track, and along-track error for each defect.
* `railloc/viz.py` produces an interactive map with the network, the true route, raw GPS, matched positions and clickable defect markers.

## Running it

```bash
pip install -r requirements.txt

# Real track geometry around Derby from OpenStreetMap
python run_pipeline.py --place "Derby, England, United Kingdom"

# Offline demo on the synthetic double-track network
python run_pipeline.py --synthetic

# 30-run comparison used for the results table
python benchmark.py --runs 30

# Real track layouts (downloads once, then runs offline)
python junction_study.py --download

# Data for the interactive explainer page
python export_explainer.py

# Tests
python -m pytest -q
```

Outputs go to `outputs/`: per-fix CSVs for each method, `metrics.json` and `map.html`.

## What I would do next

* Fuse wheel odometry with GPS in a Kalman or particle filter, so positions stay accurate through tunnels and dropouts.
* Report defect locations in the railway's own referencing system (Engineer's Line Reference and mileage) rather than coordinates.
* Learn emission and transition parameters from real inspection runs instead of setting them by hand.
* Use a larger, real multi-track junction from OpenStreetMap as the benchmark network.

## Reference

Newson, P. and Krumm, J. (2009) *Hidden Markov map matching through noise and sparseness*. Proceedings of the 17th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems.
