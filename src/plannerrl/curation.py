"""Validation, deduplication, labeling, and deterministic splits."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from plannerrl.constants import (
    DATASET_NAME,
    DIFFICULTIES,
    GENERATOR_VERSION,
    LABEL_VERSION,
    MANEUVERS,
    NEAR_DUP_SPEED_TOL_MPS,
    NEAR_DUP_TOL_M,
    SCENARIO_TYPES,
    SCHEMA_VERSION,
    SPLIT_NAMES,
    SPLIT_WEIGHTS,
)
from plannerrl.io_util import dump_scenario, round6, to_builtin
from plannerrl.labels import label_scenario
from plannerrl.schema import validate_scenario


@dataclass
class CurationResult:
    """Curated splits plus the dataset summary."""

    splits: dict[str, list[dict]]
    summary: dict


def split_counts(n: int, weights: tuple[int, int, int] = SPLIT_WEIGHTS) -> tuple[int, int, int]:
    """Largest-remainder allocation of ``n`` items.

    Ties in the remainder go to the earlier split: train, then val, then test.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights must sum to a positive integer")
    raw = [n * w for w in weights]
    floors = [value // total for value in raw]
    remainders = [value % total for value in raw]
    left = n - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (-remainders[i], i))
    for k in range(left):
        floors[order[k]] += 1
    return floors[0], floors[1], floors[2]


def stable_shuffle(items: list[dict], seed: int, stratum: str) -> list[dict]:
    """Permute ``items`` by a SHA-256 key of ``(seed, stratum, scenario_id)``."""

    def sort_key(item: dict) -> str:
        payload = f"{seed}|{stratum}|{item['scenario_id']}"
        return hashlib.sha256(payload.encode()).hexdigest()

    return sorted(items, key=sort_key)


def content_fingerprint(scenario: dict) -> str:
    """Hash of scenario content, ignoring id, labels, seed, and index."""
    payload = copy.deepcopy(scenario)
    payload.pop("scenario_id", None)
    payload.pop("labels", None)
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        metadata = dict(metadata)
        metadata.pop("seed", None)
        metadata.pop("scenario_index", None)
        payload["metadata"] = metadata
    encoded = json.dumps(round6(to_builtin(payload)), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def geometry_signature(scenario: dict) -> tuple:
    """Sampled ego polyline plus each agent's start pose, used for near-duplicates."""
    ego_states = scenario["ego"]["states"]
    points = tuple(
        (float(ego_states[i]["x"]), float(ego_states[i]["y"])) for i in range(0, len(ego_states), 10)
    )
    agents = []
    for agent in scenario["agents"]:
        start = agent["states"][0]
        speed = math.hypot(float(start["vx"]), float(start["vy"]))
        agents.append((agent["agent_class"], float(start["x"]), float(start["y"]), speed))
    return (scenario["scenario_type"], points, tuple(agents))


def is_near_duplicate(left: dict, right: dict) -> bool:
    """True when two scenarios stay within 2 cm and 0.02 m/s on the coarse samples.

    Samples are the ego ``(x, y)`` every 10 steps and each agent's class, start
    position, and start speed. This catches a translated or noisy copy without
    collapsing independently sampled drives that differ by more than that.
    """
    left_type, left_points, left_agents = geometry_signature(left)
    right_type, right_points, right_agents = geometry_signature(right)
    if left_type != right_type or len(left_points) != len(right_points) or len(left_agents) != len(right_agents):
        return False
    for (x1, y1), (x2, y2) in zip(left_points, right_points, strict=True):
        if abs(x1 - x2) > NEAR_DUP_TOL_M or abs(y1 - y2) > NEAR_DUP_TOL_M:
            return False
    for (c1, x1, y1, s1), (c2, x2, y2, s2) in zip(left_agents, right_agents, strict=True):
        if c1 != c2:
            return False
        if abs(x1 - x2) > NEAR_DUP_TOL_M or abs(y1 - y2) > NEAR_DUP_TOL_M:
            return False
        if abs(s1 - s2) > NEAR_DUP_SPEED_TOL_MPS:
            return False
    return True


def curate_scenarios(
    scenarios: list[dict],
    split_seed: int = 0,
    dataset_seed: int | None = None,
    num_per_type_requested: int | None = None,
) -> CurationResult:
    """Drop invalid and duplicate scenarios, label the rest, and split them.

    The input list is not modified.
    """
    dropped_invalid: list[dict] = []
    reason_counts: Counter[str] = Counter()
    valid: list[dict] = []
    for scenario in scenarios:
        reasons = validate_scenario(scenario)
        if reasons:
            scenario_id = scenario.get("scenario_id") if isinstance(scenario, dict) else None
            dropped_invalid.append(
                {
                    "scenario_id": scenario_id if isinstance(scenario_id, str) else "?",
                    "reasons": reasons,
                }
            )
            reason_counts.update(reasons)
            continue
        valid.append(scenario)

    dropped_duplicate_ids: list[str] = []
    unique: list[dict] = []
    seen_exact: set[str] = set()
    for scenario in valid:
        exact = content_fingerprint(scenario)
        if exact in seen_exact or any(is_near_duplicate(scenario, kept) for kept in unique):
            dropped_duplicate_ids.append(scenario["scenario_id"])
            continue
        seen_exact.add(exact)
        unique.append(scenario)

    labeled = [label_scenario(scenario) for scenario in unique]
    splits = _split_labeled(labeled, split_seed)
    summary = _summarize(
        num_raw=len(scenarios),
        labeled=labeled,
        splits=splits,
        dropped_invalid=dropped_invalid,
        reason_counts=reason_counts,
        dropped_duplicate_ids=dropped_duplicate_ids,
        split_seed=split_seed,
        dataset_seed=dataset_seed,
        num_per_type_requested=num_per_type_requested,
    )
    return CurationResult(splits=splits, summary=summary)


def _split_labeled(scenarios: list[dict], split_seed: int) -> dict[str, list[dict]]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for scenario in scenarios:
        by_type[scenario["labels"]["scenario_type"]].append(scenario)
    splits: dict[str, list[dict]] = {name: [] for name in SPLIT_NAMES}
    for scenario_type in sorted(by_type):
        group = stable_shuffle(by_type[scenario_type], split_seed, scenario_type)
        counts = split_counts(len(group))
        start = 0
        for name, count in zip(SPLIT_NAMES, counts, strict=True):
            splits[name].extend(group[start : start + count])
            start += count
    for name in SPLIT_NAMES:
        splits[name] = sorted(splits[name], key=lambda s: s["scenario_id"])
    return splits


def _count_labels(scenarios: list[dict], field: str, universe: tuple[str, ...]) -> dict[str, int]:
    counts = {name: 0 for name in universe}
    for scenario in scenarios:
        label = scenario["labels"][field]
        counts[label] = counts.get(label, 0) + 1
    return counts


def _summarize(
    num_raw: int,
    labeled: list[dict],
    splits: dict[str, list[dict]],
    dropped_invalid: list[dict],
    reason_counts: Counter[str],
    dropped_duplicate_ids: list[str],
    split_seed: int,
    dataset_seed: int | None,
    num_per_type_requested: int | None,
) -> dict:
    curated = [scenario for name in SPLIT_NAMES for scenario in splits[name]]
    mismatches = sum(scenario["scenario_type"] != scenario["labels"]["scenario_type"] for scenario in curated)
    if curated:
        agreed = sum(
            scenario["metadata"].get("difficulty_intent") == scenario["labels"]["difficulty"]
            for scenario in curated
        )
        agreement = agreed / len(curated)
    else:
        agreement = 1.0

    counts_by_split_and_type = {
        name: _count_labels(splits[name], "scenario_type", SCENARIO_TYPES) for name in SPLIT_NAMES
    }
    counts_by_type_and_difficulty = {
        scenario_type: {difficulty: 0 for difficulty in DIFFICULTIES} for scenario_type in SCENARIO_TYPES
    }
    for scenario in curated:
        scenario_type = scenario["labels"]["scenario_type"]
        difficulty = scenario["labels"]["difficulty"]
        bucket = counts_by_type_and_difficulty.setdefault(scenario_type, {})
        bucket[difficulty] = bucket.get(difficulty, 0) + 1

    return {
        "dataset_name": DATASET_NAME,
        "phase": 1,
        "schema_version": SCHEMA_VERSION,
        "label_version": LABEL_VERSION,
        "generator_version": GENERATOR_VERSION,
        "dataset_seed": dataset_seed,
        "split_seed": int(split_seed),
        "num_per_type_requested": num_per_type_requested,
        "split_weights": {name: weight for name, weight in zip(SPLIT_NAMES, SPLIT_WEIGHTS, strict=True)},
        "num_raw": num_raw,
        "num_dropped_invalid": len(dropped_invalid),
        "num_dropped_duplicate": len(dropped_duplicate_ids),
        "num_curated": len(curated),
        "invalid_reason_counts": dict(sorted(reason_counts.items())),
        "dropped_invalid": dropped_invalid,
        "dropped_duplicate_ids": dropped_duplicate_ids,
        "counts_by_type": _count_labels(curated, "scenario_type", SCENARIO_TYPES),
        "counts_by_maneuver": _count_labels(curated, "maneuver", MANEUVERS),
        "counts_by_difficulty": _count_labels(curated, "difficulty", DIFFICULTIES),
        "counts_by_split": {name: len(splits[name]) for name in SPLIT_NAMES},
        "counts_by_split_and_type": counts_by_split_and_type,
        "counts_by_type_and_difficulty": counts_by_type_and_difficulty,
        "num_type_mismatches": mismatches,
        "difficulty_intent_agreement": agreement,
    }


def canonical_dump(scenario: dict) -> str:
    """Serialize a scenario the same way dataset files do."""
    return dump_scenario(scenario)
