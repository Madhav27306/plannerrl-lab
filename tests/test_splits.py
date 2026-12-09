"""Split integrity, summary counts, CLI, and the published dataset."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from plannerrl.constants import SCENARIO_TYPES, SPLIT_NAMES
from plannerrl.curation import curate_scenarios, split_counts, stable_shuffle
from plannerrl.generator import generate_dataset
from plannerrl.io_util import dump_scenario
from plannerrl.schema import validate_scenario

ROOT = Path(__file__).resolve().parents[1]


def test_split_counts_use_largest_remainder():
    assert split_counts(0) == (0, 0, 0)
    assert split_counts(1) == (1, 0, 0)
    assert split_counts(2) == (2, 0, 0)
    assert split_counts(20) == (14, 3, 3)
    assert split_counts(30) == (21, 5, 4)
    for n in range(0, 50):
        counts = split_counts(n)
        assert sum(counts) == n
        assert all(c >= 0 for c in counts)


def test_stable_shuffle_is_deterministic_and_seed_dependent():
    items = [{"scenario_id": f"scn-{i:05d}"} for i in range(10)]
    first = [s["scenario_id"] for s in stable_shuffle(items, 1, "lane_following")]
    assert first == [s["scenario_id"] for s in stable_shuffle(items, 1, "lane_following")]
    assert first != [s["scenario_id"] for s in stable_shuffle(items, 2, "lane_following")]
    assert sorted(first) == [s["scenario_id"] for s in items]


def test_published_build_split_integrity_and_labels():
    raw = generate_dataset(num_per_type=20, seed=0)
    result = curate_scenarios(
        raw,
        split_seed=0,
        dataset_seed=0,
        num_per_type_requested=20,
    )
    summary = result.summary
    assert summary["num_raw"] == 80
    assert summary["num_dropped_invalid"] == 0
    assert summary["num_dropped_duplicate"] == 0
    assert summary["num_curated"] == 80
    assert summary["num_type_mismatches"] == 0
    assert summary["difficulty_intent_agreement"] == 1.0
    assert summary["counts_by_split"] == {"train": 56, "val": 12, "test": 12}
    assert summary["counts_by_type"] == {name: 20 for name in SCENARIO_TYPES}
    assert summary["counts_by_difficulty"] == {"easy": 28, "medium": 28, "hard": 24}
    assert summary["counts_by_maneuver"]["keep_lane"] == 20
    assert summary["counts_by_maneuver"]["pullover_right"] == 20
    assert summary["counts_by_maneuver"]["pullover_left"] == 0
    assert summary["counts_by_maneuver"]["yield"] == 7
    assert summary["counts_by_maneuver"]["approach_stop"] == 13
    assert summary["counts_by_maneuver"]["change_left"] + summary["counts_by_maneuver"]["change_right"] == 20

    for scenario_type in SCENARIO_TYPES:
        assert summary["counts_by_split_and_type"]["train"][scenario_type] == 14
        assert summary["counts_by_split_and_type"]["val"][scenario_type] == 3
        assert summary["counts_by_split_and_type"]["test"][scenario_type] == 3

    membership = {name: [s["scenario_id"] for s in result.splits[name]] for name in SPLIT_NAMES}
    assert len(set(membership["train"])) == 56
    assert set(membership["train"]).isdisjoint(membership["val"])
    assert set(membership["train"]).isdisjoint(membership["test"])
    assert set(membership["val"]).isdisjoint(membership["test"])
    assert len(set().union(*membership.values())) == 80
    for name in SPLIT_NAMES:
        assert membership[name] == sorted(membership[name])
        for scenario in result.splits[name]:
            assert validate_scenario(scenario) == []
            assert scenario["labels"]["scenario_type"] in SCENARIO_TYPES

    again = curate_scenarios(raw, split_seed=0, dataset_seed=0, num_per_type_requested=20)
    assert again.summary == summary
    assert membership == {name: [s["scenario_id"] for s in again.splits[name]] for name in SPLIT_NAMES}

    other = curate_scenarios(raw, split_seed=1, dataset_seed=0, num_per_type_requested=20)
    assert other.summary["counts_by_split"] == summary["counts_by_split"]
    assert [s["scenario_id"] for s in other.splits["train"]] != membership["train"]


def test_cli_build_writes_summary(tmp_path: Path):
    out = tmp_path / "curated"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plannerrl",
            "build",
            "--seed",
            "0",
            "--split-seed",
            "0",
            "--num-per-type",
            "2",
            "--out",
            str(out),
        ],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["num_curated"] == 8
    assert summary["num_dropped_invalid"] == 0
    assert summary["counts_by_split"]["train"] == 8
    assert summary["counts_by_split"]["val"] == 0
    assert summary["counts_by_split"]["test"] == 0
    for name in SPLIT_NAMES:
        assert (out / f"{name}.jsonl").is_file()


def test_published_dataset_matches_generator():
    out = ROOT / "data" / "curated"
    summary_path = out / "summary.json"
    assert summary_path.is_file(), "data/curated is missing; build the published dataset"
    result = curate_scenarios(
        generate_dataset(num_per_type=20, seed=0),
        split_seed=0,
        dataset_seed=0,
        num_per_type_requested=20,
    )
    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk == result.summary
    for name in SPLIT_NAMES:
        disk = (out / f"{name}.jsonl").read_text(encoding="utf-8")
        fresh = "".join(dump_scenario(s) + "\n" for s in result.splits[name])
        assert disk == fresh
