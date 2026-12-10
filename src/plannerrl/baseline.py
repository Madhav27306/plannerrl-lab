"""Train and evaluate the Phase 2 scenario-type baseline.

The model is a multilayer perceptron. It is fit only on the scenarios passed
to ``train_baseline``. Normalization statistics come from that same set.
Held-out scenarios are used only by ``evaluate``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from plannerrl.constants import SCENARIO_TYPES
from plannerrl.features import FEATURE_VERSION, INPUT_DIM, featurize

MODEL_NAME = "ego-trajectory-mlp"


class ScenarioTypeMLP(nn.Module):
    """Classify scenario type from a featurized ego trajectory."""

    def __init__(self, input_dim: int, num_classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden = int(hidden)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, self.num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


@dataclass
class FittedBaseline:
    """A trained network plus the train-split normalization it expects."""

    model: ScenarioTypeMLP
    mean: torch.Tensor
    std: torch.Tensor
    class_names: tuple[str, ...]
    losses: list[float]
    config: dict


def scenario_label(scenario: dict) -> str:
    """Curated ``labels.scenario_type`` when present, otherwise the declared type."""
    labels = scenario.get("labels")
    if isinstance(labels, dict) and labels.get("scenario_type") in SCENARIO_TYPES:
        return labels["scenario_type"]
    declared = scenario.get("scenario_type")
    if declared in SCENARIO_TYPES:
        return declared
    raise ValueError("scenario is missing a scenario type")


def classification_report(y_true: list[str], y_pred: list[str]) -> dict:
    """Accuracy and a per-true-type breakdown.

    ``per_scenario_type[name].accuracy`` is the fraction of scenarios whose true
    type is ``name`` that were predicted as ``name``.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    for name in y_true + y_pred:
        if name not in SCENARIO_TYPES:
            raise ValueError(f"unknown scenario type {name!r}")
    confusion = {true_name: {pred_name: 0 for pred_name in SCENARIO_TYPES} for true_name in SCENARIO_TYPES}
    per_type: dict[str, dict] = {}
    correct = 0
    for true_name, pred_name in zip(y_true, y_pred, strict=True):
        confusion[true_name][pred_name] += 1
        if true_name == pred_name:
            correct += 1
    for name in SCENARIO_TYPES:
        total = sum(confusion[name].values())
        hit = confusion[name][name]
        per_type[name] = {
            "correct": hit,
            "total": total,
            "accuracy": (hit / total) if total else None,
        }
    n = len(y_true)
    return {
        "accuracy": (correct / n) if n else None,
        "num_correct": correct,
        "num_scenarios": n,
        "per_scenario_type": per_type,
        "confusion": confusion,
    }


def _feature_matrix(scenarios: list[dict]) -> torch.Tensor:
    if not scenarios:
        return torch.empty((0, INPUT_DIM), dtype=torch.float32)
    raw = np.stack([featurize(scenario) for scenario in scenarios]).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(raw))


def train_baseline(
    scenarios: list[dict],
    *,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 0,
    hidden: int = 64,
    batch_size: int = 16,
) -> FittedBaseline:
    """Fit the MLP on ``scenarios``. The caller must not pass the test split."""
    if not scenarios:
        raise ValueError("train_baseline requires at least one scenario")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if hidden < 1:
        raise ValueError("hidden must be >= 1")

    torch.manual_seed(seed)
    class_names = SCENARIO_TYPES
    features = _feature_matrix(scenarios)
    labels = torch.tensor([class_names.index(scenario_label(scenario)) for scenario in scenarios], dtype=torch.long)
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    normalized = (features - mean) / std

    model = ScenarioTypeMLP(int(normalized.shape[1]), len(class_names), hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    shuffle = torch.Generator()
    shuffle.manual_seed(seed)
    losses: list[float] = []
    model.train()
    count = int(normalized.shape[0])
    for _epoch in range(epochs):
        order = torch.randperm(count, generator=shuffle)
        total = 0.0
        for start in range(0, count, batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(normalized[batch]), labels[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * int(batch.shape[0])
        losses.append(total / count)
    model.eval()
    config = {
        "input_dim": int(normalized.shape[1]),
        "hidden": int(hidden),
        "num_classes": len(class_names),
        "seed": int(seed),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "feature_version": FEATURE_VERSION,
        "model_name": MODEL_NAME,
    }
    return FittedBaseline(
        model=model,
        mean=mean.detach().cpu(),
        std=std.detach().cpu(),
        class_names=class_names,
        losses=losses,
        config=config,
    )


@torch.no_grad()
def predict(fitted: FittedBaseline, scenarios: list[dict]) -> list[str]:
    """Predict scenario type. Labels are not read."""
    if not scenarios:
        return []
    fitted.model.eval()
    features = _feature_matrix(scenarios)
    normalized = (features - fitted.mean) / fitted.std
    indices = fitted.model(normalized).argmax(dim=1).tolist()
    return [fitted.class_names[index] for index in indices]


def evaluate(fitted: FittedBaseline, scenarios: list[dict]) -> dict:
    """Score ``scenarios`` with a model that was already trained."""
    predicted = predict(fitted, scenarios)
    truth = [scenario_label(scenario) for scenario in scenarios]
    report = classification_report(truth, predicted)
    report["predictions"] = [
        {
            "scenario_id": scenario.get("scenario_id"),
            "true": true_name,
            "predicted": pred_name,
        }
        for scenario, true_name, pred_name in zip(scenarios, truth, predicted, strict=True)
    ]
    return report


def _flat_float32(tensor: torch.Tensor) -> list[float]:
    array = tensor.detach().cpu().contiguous().float().reshape(-1).numpy()
    return [float(np.float32(value)) for value in array]


def export_cpp_weights(fitted: FittedBaseline, path: Path) -> None:
    """Write the MLP as JSON the C++ harness can run without libtorch.

    Each linear layer stores row-major ``weight`` of shape ``(out, in)`` and a
    ``bias`` of length ``out``. Hidden layers use ReLU. The last layer is logits.
    """
    state = fitted.model.state_dict()
    layers = []
    for prefix in ("net.0", "net.2", "net.4"):
        weight = state[f"{prefix}.weight"]
        layers.append(
            {
                "in_features": int(weight.shape[1]),
                "out_features": int(weight.shape[0]),
                "weight": _flat_float32(weight),
                "bias": _flat_float32(state[f"{prefix}.bias"]),
            }
        )
    payload = {
        "model_name": MODEL_NAME,
        "feature_version": FEATURE_VERSION,
        "class_names": list(fitted.class_names),
        "input_dim": int(fitted.config["input_dim"]),
        "hidden": int(fitted.config["hidden"]),
        "mean": _flat_float32(fitted.mean),
        "std": _flat_float32(fitted.std),
        "activation": "relu",
        "layers": layers,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def save_baseline(fitted: FittedBaseline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": fitted.model.state_dict(),
            "mean": fitted.mean,
            "std": fitted.std,
            "class_names": list(fitted.class_names),
            "losses": fitted.losses,
            "config": fitted.config,
            "feature_version": FEATURE_VERSION,
            "model_name": MODEL_NAME,
        },
        path,
    )


def load_baseline(path: Path) -> FittedBaseline:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    config = blob["config"]
    model = ScenarioTypeMLP(config["input_dim"], config["num_classes"], hidden=config["hidden"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return FittedBaseline(
        model=model,
        mean=blob["mean"].detach().cpu().float(),
        std=blob["std"].detach().cpu().float(),
        class_names=tuple(blob["class_names"]),
        losses=[float(value) for value in blob.get("losses", [])],
        config=config,
    )


def format_report(split_name: str, report: dict) -> str:
    accuracy = report["accuracy"]
    shown = "n/a" if accuracy is None else f"{accuracy:.3f}"
    lines = [f"{split_name} accuracy {shown} ({report['num_correct']}/{report['num_scenarios']})"]
    for name, row in report["per_scenario_type"].items():
        row_acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.3f}"
        lines.append(f"  {name}: {row['correct']}/{row['total']} ({row_acc})")
    return "\n".join(lines)


def write_metrics(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def train_and_write(
    train_scenarios: list[dict],
    test_scenarios: list[dict],
    out_dir: Path,
    *,
    val_scenarios: list[dict] | None = None,
    train_split: str,
    val_split: str | None,
    test_split: str,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 0,
    hidden: int = 64,
    batch_size: int = 16,
) -> dict:
    """Train on the train scenarios, then score train, val, and test."""
    fitted = train_baseline(
        train_scenarios,
        epochs=epochs,
        lr=lr,
        seed=seed,
        hidden=hidden,
        batch_size=batch_size,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "model.pt"
    save_baseline(fitted, checkpoint)
    export_cpp_weights(fitted, out_dir / "weights.json")
    payload = {
        "phase": 2,
        "task": "scenario_type_classification",
        "model_name": MODEL_NAME,
        "feature_version": FEATURE_VERSION,
        "per_type_accuracy_definition": (
            "Among scenarios with this true type, the fraction predicted as that type."
        ),
        "checkpoint": checkpoint.as_posix(),
        "train_split": train_split,
        "val_split": val_split,
        "test_split": test_split,
        "seed": int(seed),
        "epochs": int(epochs),
        "learning_rate": float(lr),
        "hidden": int(hidden),
        "batch_size": int(batch_size),
        "num_train": len(train_scenarios),
        "train_loss_per_epoch": fitted.losses,
        "final_train_loss": fitted.losses[-1] if fitted.losses else None,
        "train": evaluate(fitted, train_scenarios),
        "val": evaluate(fitted, val_scenarios) if val_scenarios else None,
        "test": evaluate(fitted, test_scenarios),
    }
    write_metrics(out_dir / "metrics.json", payload)
    return payload
