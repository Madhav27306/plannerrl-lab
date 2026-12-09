"""Cleaning, automatic labels, and deduplication."""

from __future__ import annotations

import copy
import math

from plannerrl.constants import EGO_LENGTH_M, EGO_WIDTH_M
from plannerrl.curation import content_fingerprint, curate_scenarios, is_near_duplicate
from plannerrl.generator import generate_dataset, generate_scenario
from plannerrl.labels import infer_difficulty, infer_maneuver, infer_scenario_type, label_scenario


def _map(intersection: bool = False) -> dict:
    return {
        "frame": "world",
        "lane_width_m": 3.7,
        "lane_ids": [0, 1, 2],
        "lane_centers_y_m": [-3.7, 0.0, 3.7],
        "speed_limit_mps": 15.0,
        "shoulder_center_y_m": -6.4,
        "intersection": None
        if not intersection
        else {"stop_line_x_m": 40.0, "cross_street_axis": "y"},
    }


def _body(agent_id: str, states: list[dict], length: float = 4.5, width: float = 1.8) -> dict:
    return {
        "agent_id": agent_id,
        "agent_class": "vehicle",
        "length_m": length,
        "width_m": width,
        "states": states,
    }


def _const_states(x: float, y: float, vx: float, vy: float = 0.0, n: int = 5, dt: float = 0.1) -> list[dict]:
    states = []
    heading = math.atan2(vy, vx) if math.hypot(vx, vy) >= 0.25 else 0.0
    for i in range(n):
        states.append(
            {
                "t": i * dt,
                "x": x + vx * i * dt,
                "y": y + vy * i * dt,
                "vx": vx,
                "vy": vy,
                "heading": heading,
                "lane_id": 1,
            }
        )
    return states


def _scenario(
    ego_states: list[dict],
    agents: list[dict],
    intersection: bool = False,
    scenario_type: str = "lane_following",
) -> dict:
    return {
        "dt": 0.1,
        "scenario_type": scenario_type,
        "map": _map(intersection),
        "ego": _body("ego", ego_states, EGO_LENGTH_M, EGO_WIDTH_M),
        "agents": agents,
    }


def test_lane_follow_and_lane_change_labels():
    ego = _const_states(0.0, 0.0, 12.0)
    far = _body("agent-00", _const_states(30.0, 0.0, 12.0))
    straight = _scenario(ego, [far])
    assert infer_scenario_type(straight) == "lane_following"
    assert infer_maneuver(straight, "lane_following") == "keep_lane"
    assert infer_difficulty(straight) == "easy"

    left = _scenario(
        [
            {**state, "y": 3.7 * i / 4.0}
            for i, state in enumerate(_const_states(0.0, 0.0, 12.0))
        ],
        [far],
    )
    # Rebuild kinematics-free labels only; y was overwritten without vy.
    # The classifier reads endpoints, not the intermediate dynamics.
    assert infer_scenario_type(left) == "lane_change"
    assert infer_maneuver(left, "lane_change") == "change_left"

    right_states = _const_states(0.0, 0.0, 12.0)
    for i, state in enumerate(right_states):
        state["y"] = -3.7 * i / 4.0
    right = _scenario(right_states, [_body("agent-00", _const_states(30.0, 0.0, 12.0))])
    assert infer_scenario_type(right) == "lane_change"
    assert infer_maneuver(right, "lane_change") == "change_right"


def test_intersection_stop_and_yield_labels():
    stopping = _const_states(0.0, 0.0, 12.0)
    stopping[-1]["vx"] = 0.0
    stop = _scenario(stopping, [_body("agent-00", _const_states(40.0, -20.0, 0.0, 5.0))], intersection=True)
    assert infer_scenario_type(stop) == "intersection_approach"
    assert infer_maneuver(stop, "intersection_approach") == "approach_stop"

    yielding = _const_states(0.0, 0.0, 12.0)
    yielding[-1]["vx"] = 3.0
    yielded = _scenario(yielding, [_body("agent-00", _const_states(40.0, -20.0, 0.0, 5.0))], intersection=True)
    assert infer_scenario_type(yielded) == "intersection_approach"
    assert infer_maneuver(yielded, "intersection_approach") == "yield"


def test_pullover_label():
    states = _const_states(0.0, -3.7, 10.0)
    states[-1]["y"] = -6.4
    states[-1]["vx"] = 4.0
    scenario = _scenario(states, [_body("agent-00", _const_states(30.0, -3.7, 10.0))])
    assert infer_scenario_type(scenario) == "pullover"
    assert infer_maneuver(scenario, "pullover") == "pullover_right"


def test_difficulty_buckets_from_gap_accel_and_count():
    far = _body("agent-00", _const_states(40.0, 0.0, 12.0))
    easy = _scenario(_const_states(0.0, 0.0, 12.0), [far])
    assert infer_difficulty(easy) == "easy"

    close_states = _const_states(0.0, 0.0, 12.0)
    # Center gap of half-lengths + 0.7 m is inside the hard clearance threshold.
    close = _body("agent-00", _const_states((4.8 + 4.5) / 2.0 + 0.7, 0.0, 12.0))
    hard_gap = _scenario(close_states, [close])
    assert infer_difficulty(hard_gap) == "hard"

    braking = _const_states(0.0, 0.0, 12.0)
    for state in braking:
        state["vx"] = max(0.0, 12.0 - 4.0 * state["t"])
    hard_brake = _scenario(braking, [far])
    assert infer_difficulty(hard_brake) == "hard"

    crowd = [_body(f"agent-{i:02d}", _const_states(30.0 + 20.0 * i, 3.7, 12.0)) for i in range(5)]
    hard_count = _scenario(_const_states(0.0, 0.0, 12.0), crowd)
    assert infer_difficulty(hard_count) == "hard"

    medium_lead = _body("agent-00", _const_states((4.8 + 4.5) / 2.0 + 4.0, 0.0, 12.0))
    medium = _scenario(_const_states(0.0, 0.0, 12.0), [medium_lead, far])
    assert infer_difficulty(medium) == "medium"


def test_label_scenario_fills_labels_without_mutating():
    raw = generate_scenario("lane_following", seed=1, index=0, difficulty_intent="easy", dataset_seed=0)
    labeled = label_scenario(raw)
    assert raw["labels"] is None
    assert labeled["labels"]["scenario_type"] == "lane_following"
    assert labeled["labels"]["maneuver"] == "keep_lane"
    assert labeled["labels"]["difficulty"] == "easy"
    assert labeled["labels"]["label_version"] == "1.0.0"


def test_invalid_and_exact_duplicate_are_dropped():
    raw = generate_dataset(num_per_type=1, seed=5)
    broken = copy.deepcopy(raw[0])
    broken["scenario_id"] = "scn-bad"
    broken["ego"]["states"][0]["x"] = float("nan")
    duplicate = copy.deepcopy(raw[1])
    duplicate["scenario_id"] = "scn-dup"
    duplicate["metadata"]["seed"] = 123456
    duplicate["metadata"]["scenario_index"] = 999
    result = curate_scenarios(raw + [broken, duplicate], split_seed=5, dataset_seed=5, num_per_type_requested=1)
    assert result.summary["num_raw"] == len(raw) + 2
    assert result.summary["num_dropped_invalid"] == 1
    assert result.summary["num_dropped_duplicate"] == 1
    assert result.summary["invalid_reason_counts"]["non_finite"] == 1
    kept = [s["scenario_id"] for split in result.splits.values() for s in split]
    assert sorted(kept) == sorted(s["scenario_id"] for s in raw)
    assert "scn-dup" not in kept
    assert "scn-bad" not in kept
    assert all(s["labels"]["label_version"] == "1.0.0" for split in result.splits.values() for s in split)
    assert raw[0]["labels"] is None


def _translate(scenario: dict, dx: float, scenario_id: str) -> dict:
    shifted = copy.deepcopy(scenario)
    shifted["scenario_id"] = scenario_id
    shifted["metadata"]["seed"] = 1
    shifted["metadata"]["scenario_index"] = 1
    for state in shifted["ego"]["states"]:
        state["x"] += dx
    for agent in shifted["agents"]:
        for state in agent["states"]:
            state["x"] += dx
    return shifted


def test_near_duplicate_translation_is_dropped():
    chosen = next(s for s in generate_dataset(num_per_type=1, seed=0) if s["scenario_type"] == "lane_following")
    shifted = _translate(chosen, 0.01, "scn-shift")
    distinct = _translate(chosen, 1.0, "scn-distinct")

    assert content_fingerprint(chosen) != content_fingerprint(shifted)
    assert is_near_duplicate(chosen, shifted)
    assert not is_near_duplicate(chosen, distinct)

    near = curate_scenarios([chosen, shifted], split_seed=0, dataset_seed=0)
    assert near.summary["num_dropped_invalid"] == 0
    assert near.summary["num_dropped_duplicate"] == 1
    assert near.summary["num_curated"] == 1

    kept = curate_scenarios([chosen, distinct], split_seed=0, dataset_seed=0)
    assert kept.summary["num_dropped_duplicate"] == 0
    assert kept.summary["num_curated"] == 2
