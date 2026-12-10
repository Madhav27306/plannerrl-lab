# PlannerRL Lab

PlannerRL Lab builds a small simulated driving dataset, trains a scenario-type baseline, and checks that baseline from a standalone C++ harness.

Each scenario is an ego vehicle and surrounding agents sampled for 8 seconds. The curation pipeline validates the trajectories, assigns type, maneuver, and difficulty, drops duplicates, and writes a deterministic train/validation/test split. A PyTorch MLP trained only on the train split predicts the scenario type from the ego trajectory. The C++ harness reloads those weights, repeats the held-out evaluation, and reports accuracy and latency.

The published test accuracy is 12/12. That score is real for this dataset and it is also a weak stress test: the four scenario types are separate kinematic templates. The nearest misses, the cases with the lowest confidence, and the holes in the test split are written up in [docs/failure_analysis.md](docs/failure_analysis.md). Design choices and limits are in [NOTES.md](NOTES.md).

Package version: 0.4.0.

## Dataset and curation

The published build is `data/curated/` from dataset seed `0` and split seed `0`, with 20 scenarios of each type.

| | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Lane following | 14 | 3 | 3 | 20 |
| Lane change | 14 | 3 | 3 | 20 |
| Intersection approach | 14 | 3 | 3 | 20 |
| Pullover | 14 | 3 | 3 | 20 |
| All types | 56 | 12 | 12 | 80 |

Difficulty on the full set is 28 easy, 28 medium, and 24 hard. Maneuvers are 20 `keep_lane`, 16 `change_right`, 4 `change_left`, 13 `approach_stop`, 7 `yield`, and 20 `pullover_right`. `pullover_left` is 0. Curation dropped 0 invalid rows and 0 duplicates. Automatic labels agree with the generator's intended type on every row.

Generation draws an ego trajectory and at least one other vehicle. Curation then:

1. Rejects records that break the schema or the kinematic limits (non-finite state, inconsistent `v * dt`, speed above `30 m/s`, acceleration above `12 m/s²`, yaw rate above `1.5 rad/s`).
2. Assigns `labels.scenario_type` from the map and the ego motion. An intersection with a speed drop above `4 m/s` is `intersection_approach`. A finish more than `1.5 m` right of the rightmost lane center, with a speed drop above `3 m/s`, is `pullover`. A lane-index change with a lateral shift above `0.6` lane widths is `lane_change`. Anything else is `lane_following`.
3. Assigns a maneuver (`keep_lane`, `change_left`, `change_right`, `approach_stop`, `yield`, `pullover_right`, `pullover_left`) and a difficulty from clearance, peak ego acceleration, and agent count.
4. Removes exact duplicates and near-duplicates within `0.02 m` and `0.02 m/s`.
5. Writes a stratified 70/15/15 split. Within each type, order is a SHA-256 permutation of the split seed, the type, and the scenario id.

The world frame is `+x` forward and `+y` left. Lane `0` is the rightmost travel lane. Samples are `dt = 0.1 s` for `8.0 s` (81 steps). The on-disk format, label thresholds, and physical checks are specified in [docs/scenario_schema.md](docs/scenario_schema.md). Counts for this build are in `data/curated/summary.json`.

## Baseline model and evaluation

The model reads 16 evenly spaced ego states and predicts `labels.scenario_type`. Each state contributes `(dx, dy, vx, vy, heading)` relative to the first sample, 80 inputs total. Agents, the intersection flag, and the difficulty label are not inputs.

The network is `Linear(80, 64)`, ReLU, `Linear(64, 64)`, ReLU, `Linear(64, 4)`. Training is Adam at learning rate `1e-2`, batch size 16, seed 0, for 80 epochs on CPU. Feature mean and standard deviation are computed on the train split only. Validation is reported and is not used to fit weights or to pick a checkpoint.

Published results from `artifacts/baseline/metrics.json` (per-type accuracy is the fraction of scenarios of that true type predicted as that type):

| Split | Accuracy | Lane following | Lane change | Intersection approach | Pullover |
| --- | --- | --- | --- | --- | --- |
| Train | 56/56 | 14/14 | 14/14 | 14/14 | 14/14 |
| Validation | 12/12 | 3/3 | 3/3 | 3/3 | 3/3 |
| Test | 12/12 | 3/3 | 3/3 | 3/3 | 3/3 |

Final train loss is `5.833e-7`. The smallest test logit margin (top class minus runner-up) is `12.491`, on the two identical easy intersection yields. The smallest margin in the whole dataset is `11.248`, on training scenario `scn-00022`, a hard left lane change. Both are correct. Details, including why several "hard" cases are the most confident, are in [docs/failure_analysis.md](docs/failure_analysis.md).

Artifacts:

- `artifacts/baseline/model.pt` — state dict, train-set mean and standard deviation, class names, hyperparameters
- `artifacts/baseline/weights.json` — the same network as portable JSON for the C++ harness
- `artifacts/baseline/metrics.json` — accuracy, confusion, per-type counts, and per-scenario predictions

## C++ harness

`cpp/` builds `plannerrl_eval` with CMake (C++17). The executable loads scenarios and `weights.json`, runs the MLP in float32, and times feature extraction plus the forward pass. It does not link PyTorch.

Build and run the checks:

```bash
make test-cpp
```

That configures `cpp/build` in Release, builds `plannerrl_eval` and `plannerrl_eval_tests`, then runs CTest. The unit test checks JSON parsing, the 16 sample indices, and the accuracy breakdown. The second test runs the harness on `data/curated/test.jsonl` against `artifacts/baseline/metrics.json`. The test passes only when the output contains `matches reference: yes` and the process exits 0.

Run it directly and write a local report:

```bash
make eval-cpp
```

which is:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
./cpp/build/plannerrl_eval \
  --scenarios data/curated/test.jsonl \
  --weights artifacts/baseline/weights.json \
  --reference artifacts/baseline/metrics.json \
  --split test \
  --out artifacts/cpp_eval/test_report.json \
  --repeats 100
```

On the published checkpoint the accuracy block is:

```text
test accuracy 1.000 (12/12)
  lane_following: 3/3 (1.000)
  lane_change: 3/3 (1.000)
  intersection_approach: 3/3 (1.000)
  pullover: 3/3 (1.000)
matches reference: yes
```

Latency is printed on the same run as mean and p50 microseconds per scenario, the repeat count, and the total milliseconds. A Release build on the development machine (Apple Clang, arm64), 100 repeats, reported mean `4.314 µs` per scenario, p50 `4.042 µs`, and `5.177 ms` total. Those timings move with the machine and the load. `artifacts/cpp_eval/` is gitignored. `cpp/build/` is gitignored by the `build/` rule.

`--reference` is optional. With it, the process exits 0 only when the per-scenario predictions, the true labels, and the per-type counts match the chosen split in `metrics.json`, and the measured latency is positive.

## Reproduce

Requirements: Python 3.10 or newer, NumPy, PyTorch, pytest, a C++17 compiler, and CMake 3.16 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Rebuild the published dataset, retrain the baseline, export weights, and evaluate:

```bash
python -m plannerrl build \
  --seed 0 --split-seed 0 --num-per-type 20 --out data/curated

python -m plannerrl train \
  --train data/curated/train.jsonl \
  --val data/curated/val.jsonl \
  --test data/curated/test.jsonl \
  --out artifacts/baseline \
  --seed 0 --epochs 80 --lr 1e-2 --hidden 64 --batch-size 16

python -m plannerrl evaluate \
  --checkpoint artifacts/baseline/model.pt \
  --split data/curated/test.jsonl

python -m plannerrl export-cpp \
  --checkpoint artifacts/baseline/model.pt \
  --out artifacts/baseline/weights.json

make test-cpp
```

`train` already writes `weights.json` next to `model.pt` and `metrics.json`. `export-cpp` rewrites the JSON from a checkpoint without training. The same seeds reproduce the curated JSONL. Retraining with the command above matches the published predictions; the loss is a floating-point quantity from PyTorch.

Generate and curate in two steps, if you want the unlabeled file:

```bash
python -m plannerrl generate --seed 0 --num-per-type 20 --out data/raw/scenarios.jsonl
python -m plannerrl curate --raw data/raw/scenarios.jsonl --out data/curated --split-seed 0
```

`data/raw/` is gitignored.

Tests:

```bash
pytest
make test-cpp
```

## Repository structure

| Path | What it is |
| --- | --- |
| `src/plannerrl/` | Generator, curation, features, baseline, and CLI |
| `data/curated/` | Published `train.jsonl`, `val.jsonl`, `test.jsonl`, and `summary.json` |
| `artifacts/baseline/` | `model.pt`, `weights.json`, `metrics.json` |
| `cpp/` | Harness library, `plannerrl_eval`, CMake, and C++ tests |
| `Makefile` | `make test-cpp` and `make eval-cpp` |
| `tests/` | pytest for the dataset, splits, training, and weight export |
| `docs/scenario_schema.md` | Schema 1.0.0, label rules, validation |
| `docs/failure_analysis.md` | Per-type margins, hardest cases, and coverage holes |
| `NOTES.md` | Design decisions, trade-offs, limitations, and future work |

CLI entry point: `python -m plannerrl` with `generate`, `curate`, `build`, `train`, `evaluate`, and `export-cpp`.
