# PlannerRL Lab

Phase 1 of PlannerRL Lab: a PyTorch project for planning-style model training and evaluation on simulated driving data. This version builds and curates the scenario dataset. Training and evaluation loops are not included yet.

Simulated scenarios contain an ego vehicle and surrounding agents, with position, velocity, and heading at each time step. A curation pipeline validates the trajectories, drops malformed or physically impossible records, assigns automatic labels, removes duplicates, and writes a deterministic train/val/test split.

## Layout

- `src/plannerrl/` — generator, schema checks, labeling, splits, and the CLI
- `docs/scenario_schema.md` — on-disk scenario format
- `data/curated/` — published dataset (`train.jsonl`, `val.jsonl`, `test.jsonl`, `summary.json`)
- `tests/` — generation determinism, schema validation, labeling, and split integrity

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Runtime dependencies are NumPy and PyTorch. Phase 1 simulation and curation use NumPy. PyTorch is pinned for later training phases.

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

## Tests

```bash
pytest
```

## Data format

See [docs/scenario_schema.md](docs/scenario_schema.md). Counts for the published build are in `data/curated/summary.json`.
