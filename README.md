# PlannerRL Lab

PlannerRL Lab is a PyTorch project for planning-style model training and evaluation on simulated driving data.

Phase 1 builds and curates the scenario dataset. Phase 2 trains a baseline classifier on the curated train split and evaluates it on the held-out test split. Phase 3 is a C++ harness that runs that baseline and reports accuracy and latency. The next phase is not in this version.

Simulated scenarios contain an ego vehicle and surrounding agents, with position, velocity, and heading at each time step. A curation pipeline validates the trajectories, drops malformed or physically impossible records, assigns automatic labels, removes duplicates, and writes a deterministic train/val/test split.

## Layout

- `src/plannerrl/` — generator, curation, scenario-type baseline, and the CLI
- `docs/scenario_schema.md` — on-disk scenario format
- `data/curated/` — published dataset (`train.jsonl`, `val.jsonl`, `test.jsonl`, `summary.json`)
- `artifacts/baseline/` — trained checkpoint, portable weights, and evaluation metrics
- `cpp/` — C++ evaluation harness (`plannerrl_eval`) and its tests
- `tests/` — dataset tests plus training and evaluation tests

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Runtime dependencies are NumPy and PyTorch. Scenario generation uses NumPy. The Phase 2 baseline is a PyTorch MLP.

## Build the dataset

The published files under `data/curated/` were produced with:

```bash
python -m plannerrl build --seed 0 --split-seed 0 --num-per-type 20 --out data/curated
```

That command generates 20 scenarios of each type (lane following, lane change, intersection approach, pullover), then curates them. The same seeds reproduce the same JSONL and `summary.json`.

Raw unlabeled JSONL, if you want it separately:

```bash
python -m plannerrl generate --seed 0 --num-per-type 20 --out data/raw/scenarios.jsonl
python -m plannerrl curate --raw data/raw/scenarios.jsonl --out data/curated --split-seed 0
```

## Baseline model

The Phase 2 baseline reads a downsampled ego trajectory and predicts `labels.scenario_type`. Weights and feature normalization are fit only on `data/curated/train.jsonl`. The validation split is scored and is not used for fitting or checkpoint selection. The test split is held out for the reported evaluation.

Artifacts:

- `artifacts/baseline/model.pt` — state dict, train-set mean and standard deviation, class names, and hyperparameters
- `artifacts/baseline/weights.json` — the same network as portable JSON for the C++ harness
- `artifacts/baseline/metrics.json` — train, validation, and test accuracy, plus a per-scenario-type breakdown (`correct`, `total`, and accuracy for each true type)

Per-type accuracy is the fraction of scenarios of that true type that were predicted as that type. The published files were produced with:

```bash
python -m plannerrl train \
  --train data/curated/train.jsonl \
  --val data/curated/val.jsonl \
  --test data/curated/test.jsonl \
  --out artifacts/baseline \
  --seed 0 --epochs 80 --lr 1e-2 --hidden 64 --batch-size 16
```

Score the saved checkpoint again with:

```bash
python -m plannerrl evaluate \
  --checkpoint artifacts/baseline/model.pt \
  --split data/curated/test.jsonl
```

Regenerate the portable weights from the checkpoint with:

```bash
python -m plannerrl export-cpp \
  --checkpoint artifacts/baseline/model.pt \
  --out artifacts/baseline/weights.json
```

## C++ evaluation harness

`cpp/` builds `plannerrl_eval`. It loads scenarios from `data/curated`, runs the exported baseline, and checks the accuracy against `artifacts/baseline/metrics.json`. The timed section is feature extraction plus the forward pass. Per-type accuracy uses the same definition as the Python report.

```bash
make test-cpp
make eval-cpp
```

`make test-cpp` builds in Release mode and runs the unit tests plus the held-out test split. The harness exits successfully only when its counts match the saved baseline metrics, and it prints mean and p50 latency in microseconds per scenario. `make eval-cpp` writes `artifacts/cpp_eval/test_report.json` (that directory is gitignored).

## Tests

```bash
pytest
make test-cpp
```

## Data format

See [docs/scenario_schema.md](docs/scenario_schema.md). Counts for the published build are in `data/curated/summary.json`.
