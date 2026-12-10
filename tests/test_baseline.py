"""Training and evaluation for the scenario-type baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from plannerrl.baseline import (
    classification_report,
    evaluate,
    export_cpp_weights,
    load_baseline,
    predict,
    save_baseline,
    scenario_label,
    train_baseline,
)
from plannerrl.constants import SCENARIO_TYPES
from plannerrl.features import INPUT_DIM, featurize, sample_indices
from plannerrl.generator import generate_dataset, generate_scenario
from plannerrl.io_util import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "curated" / "train.jsonl"
TEST_PATH = ROOT / "data" / "curated" / "test.jsonl"
CHECKPOINT = ROOT / "artifacts" / "baseline" / "model.pt"
METRICS = ROOT / "artifacts" / "baseline" / "metrics.json"
WEIGHTS = ROOT / "artifacts" / "baseline" / "weights.json"


def test_sample_indices_cover_the_horizon():
    indices = sample_indices(81, 16)
    assert indices[0] == 0
    assert indices[-1] == 80
    assert indices == sorted(indices)
    assert len(indices) == 16


def test_featurize_is_finite_and_ignores_labels():
    scenario = generate_scenario("lane_change", seed=3, index=1, difficulty_intent="medium", dataset_seed=0)
    first = featurize(scenario)
    assert first.shape == (INPUT_DIM,)
    assert first.dtype.name == "float64"
    assert torch.tensor(first).isfinite().all()
    labeled = dict(scenario)
    labeled["labels"] = {
        "scenario_type": "pullover",
        "maneuver": "pullover_right",
        "difficulty": "hard",
        "label_version": "1.0.0",
    }
    assert featurize(labeled).tolist() == first.tolist()
    assert scenario_label(labeled) == "pullover"
    assert scenario_label(scenario) == "lane_change"


def test_classification_report_per_type_breakdown():
    truth = ["lane_following", "lane_following", "pullover", "intersection_approach"]
    predicted = ["lane_following", "lane_change", "pullover", "intersection_approach"]
    report = classification_report(truth, predicted)
    assert report["num_scenarios"] == 4
    assert report["num_correct"] == 3
    assert math.isclose(report["accuracy"], 0.75)
    lane = report["per_scenario_type"]["lane_following"]
    assert lane == {"correct": 1, "total": 2, "accuracy": 0.5}
    assert report["per_scenario_type"]["lane_change"]["total"] == 0
    assert report["per_scenario_type"]["lane_change"]["accuracy"] is None
    assert report["per_scenario_type"]["pullover"]["correct"] == 1
    assert report["confusion"]["lane_following"]["lane_change"] == 1
    assert set(report["per_scenario_type"]) == set(SCENARIO_TYPES)


def test_training_decreases_loss_and_checkpoint_roundtrip(tmp_path: Path):
    scenarios = generate_dataset(num_per_type=6, seed=0)
    fitted = train_baseline(scenarios, epochs=40, lr=1e-2, seed=0, hidden=32, batch_size=12)
    assert all(math.isfinite(loss) for loss in fitted.losses)
    assert fitted.losses[-1] < fitted.losses[0]
    report = evaluate(fitted, scenarios)
    assert report["num_scenarios"] == len(scenarios)
    assert report["accuracy"] >= 0.9

    path = tmp_path / "model.pt"
    save_baseline(fitted, path)
    loaded = load_baseline(path)
    assert predict(loaded, scenarios) == predict(fitted, scenarios)
    held_out = generate_dataset(num_per_type=2, seed=1)
    held_report = evaluate(loaded, held_out)
    assert held_report["num_scenarios"] == len(held_out)
    assert 0.0 <= held_report["accuracy"] <= 1.0
    assert sum(row["total"] for row in held_report["per_scenario_type"].values()) == len(held_out)


def test_logits_match_the_class_count():
    scenarios = generate_dataset(num_per_type=1, seed=2)
    fitted = train_baseline(scenarios, epochs=1, lr=1e-2, seed=2, hidden=8, batch_size=4)
    logits = fitted.model(torch.zeros(3, fitted.config["input_dim"]))
    assert logits.shape == (3, len(SCENARIO_TYPES))


def test_published_checkpoint_matches_test_metrics():
    assert CHECKPOINT.is_file(), "artifacts/baseline/model.pt is missing"
    assert METRICS.is_file(), "artifacts/baseline/metrics.json is missing"
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    train_scenarios = read_jsonl(TRAIN_PATH)
    test_scenarios = read_jsonl(TEST_PATH)
    train_ids = {scenario["scenario_id"] for scenario in train_scenarios}
    test_ids = {scenario["scenario_id"] for scenario in test_scenarios}
    assert train_ids.isdisjoint(test_ids)
    assert metrics["train_split"].endswith("data/curated/train.jsonl")
    assert metrics["test_split"].endswith("data/curated/test.jsonl")
    assert metrics["num_train"] == len(train_scenarios)
    assert metrics["test"]["num_scenarios"] == len(test_scenarios)

    fitted = load_baseline(CHECKPOINT)
    fresh = evaluate(fitted, test_scenarios)
    assert fresh["num_correct"] == metrics["test"]["num_correct"]
    assert fresh["num_scenarios"] == metrics["test"]["num_scenarios"]
    assert fresh["predictions"] == metrics["test"]["predictions"]
    for name in SCENARIO_TYPES:
        saved = metrics["test"]["per_scenario_type"][name]
        assert fresh["per_scenario_type"][name]["correct"] == saved["correct"]
        assert fresh["per_scenario_type"][name]["total"] == saved["total"]
        assert saved["total"] > 0

    train_features = torch.stack(
        [torch.tensor(featurize(scenario), dtype=torch.float32) for scenario in train_scenarios]
    )
    train_mean = train_features.mean(dim=0)
    assert torch.allclose(fitted.mean, train_mean, atol=1e-5)
    combined = torch.stack(
        [torch.tensor(featurize(scenario), dtype=torch.float32) for scenario in train_scenarios + test_scenarios]
    ).mean(dim=0)
    assert not torch.equal(fitted.mean, combined)


def _predict_exported(payload: dict, scenario: dict) -> str:
    activation = featurize(scenario).astype(np.float32)
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    activation = (activation - mean) / std
    layers = payload["layers"]
    for index, layer in enumerate(layers):
        weight = np.asarray(layer["weight"], dtype=np.float32).reshape(layer["out_features"], layer["in_features"])
        bias = np.asarray(layer["bias"], dtype=np.float32)
        activation = weight @ activation + bias
        if index + 1 != len(layers):
            activation = np.maximum(activation, 0.0)
    return payload["class_names"][int(np.argmax(activation))]


def test_exported_cpp_weights_match_pytorch_predictions(tmp_path: Path):
    fitted = load_baseline(CHECKPOINT)
    exported = tmp_path / "weights.json"
    export_cpp_weights(fitted, exported)
    payload = json.loads(exported.read_text(encoding="utf-8"))
    published = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    scenarios = read_jsonl(TEST_PATH)
    torch_predictions = predict(fitted, scenarios)
    assert [_predict_exported(payload, scenario) for scenario in scenarios] == torch_predictions
    assert [_predict_exported(published, scenario) for scenario in scenarios] == torch_predictions
    assert payload["input_dim"] == 80
    assert [layer["out_features"] for layer in payload["layers"]] == [64, 64, 4]
