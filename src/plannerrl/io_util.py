"""JSONL scenario IO and canonical serialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plannerrl.constants import SPLIT_NAMES


def to_builtin(obj: object) -> object:
    """Convert NumPy containers into JSON-friendly Python values."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer) and not isinstance(obj, np.bool_):
        return int(obj)
    return obj


def round6(obj: object) -> object:
    """Round floats to 6 decimal places and normalize signed zero."""
    if isinstance(obj, dict):
        return {str(k): round6(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round6(v) for v in obj]
    if isinstance(obj, float):
        value = round(obj, 6)
        if value == 0.0:
            return 0.0
        return float(value)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    raise TypeError(f"cannot serialize {type(obj).__name__}")


def dump_scenario(scenario: dict) -> str:
    """Canonical one-line JSON for a scenario."""
    payload = round6(to_builtin(scenario))
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_jsonl(path: Path, scenarios: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not scenarios:
        path.write_text("", encoding="utf-8")
        return
    text = "\n".join(dump_scenario(s) for s in scenarios) + "\n"
    path.write_text(text, encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    scenarios: list[dict] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line:
            scenarios.append(json.loads(line))
    return scenarios


def write_dataset(result: object, out_dir: Path) -> None:
    """Write ``train.jsonl``, ``val.jsonl``, ``test.jsonl``, and ``summary.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = result.splits
    for name in SPLIT_NAMES:
        write_jsonl(out_dir / f"{name}.jsonl", splits[name])
    summary_text = json.dumps(result.summary, indent=2, sort_keys=True) + "\n"
    (out_dir / "summary.json").write_text(summary_text, encoding="utf-8")
