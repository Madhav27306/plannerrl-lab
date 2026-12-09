"""Schema and physical validation."""

from __future__ import annotations

import copy
import math

from plannerrl.generator import generate_scenario
from plannerrl.io_util import dump_scenario
from plannerrl.schema import validate_scenario


def _easy_follow() -> dict:
    return generate_scenario(
        scenario_type="lane_following",
        seed=11,
        index=0,
        difficulty_intent="easy",
        dataset_seed=0,
    )


def test_generator_output_is_valid():
    scenario = _easy_follow()
    assert validate_scenario(scenario) == []
    assert scenario["labels"] is None


def test_json_roundtrip_stays_valid():
    scenario = _easy_follow()
    loaded = __import__("json").loads(dump_scenario(scenario))
    assert validate_scenario(loaded) == []


def test_missing_ego_is_rejected():
    scenario = _easy_follow()
    del scenario["ego"]
    errors = validate_scenario(scenario)
    assert "missing_field:ego" in errors
    assert "non_finite" not in errors


def test_bad_scenario_type_is_rejected():
    scenario = _easy_follow()
    scenario["scenario_type"] = "u_turn"
    assert "bad_enum:scenario_type" in validate_scenario(scenario)


def test_state_length_mismatch_is_rejected():
    scenario = _easy_follow()
    scenario["ego"]["states"].pop()
    assert "bad_length:ego.states" in validate_scenario(scenario)


def test_non_finite_state_is_rejected():
    scenario = _easy_follow()
    scenario["ego"]["states"][3]["x"] = float("nan")
    assert validate_scenario(scenario) == ["non_finite"]


def test_timebase_is_rejected():
    scenario = _easy_follow()
    scenario["ego"]["states"][1]["t"] = 5.0
    assert "timebase" in validate_scenario(scenario)


def test_kinematics_mismatch_is_rejected():
    scenario = _easy_follow()
    scenario["ego"]["states"][0]["vx"] += 0.5
    assert "kinematics" in validate_scenario(scenario)


def test_impossible_speed_is_rejected():
    scenario = _easy_follow()
    state = scenario["ego"]["states"][-1]
    state["vx"] = 40.0
    state["heading"] = math.atan2(state["vy"], state["vx"])
    assert "speed" in validate_scenario(scenario)


def test_impossible_acceleration_is_rejected():
    scenario = _easy_follow()
    state = scenario["ego"]["states"][-1]
    state["vx"] = state["vx"] + 2.0
    state["heading"] = math.atan2(state["vy"], state["vx"])
    errors = validate_scenario(scenario)
    assert "acceleration" in errors
    assert "speed" not in errors
    assert "kinematics" not in errors


def test_yaw_spike_is_rejected():
    scenario = _easy_follow()
    dt = scenario["dt"]
    states = scenario["ego"]["states"]
    x = states[0]["x"]
    y = states[0]["y"]
    for i, state in enumerate(states):
        if i > 0:
            x = x + 0.2 * dt
        state["x"] = x
        state["y"] = y
        state["vx"] = 0.2
        state["vy"] = 0.0
        state["heading"] = 0.0
    states[len(states) // 2]["heading"] = math.pi
    errors = validate_scenario(scenario)
    assert "yaw_rate" in errors
    assert "heading" not in errors


def test_overlap_is_rejected():
    scenario = _easy_follow()
    ego_states = scenario["ego"]["states"]
    agent = scenario["agents"][0]
    shifted = copy.deepcopy(ego_states)
    for state in shifted:
        state["x"] = state["x"] + 0.3
    agent["states"] = shifted
    assert "overlap" in validate_scenario(scenario)


def test_heading_out_of_range_is_rejected():
    scenario = _easy_follow()
    scenario["ego"]["states"][0]["vx"] = 0.0
    scenario["ego"]["states"][0]["vy"] = 0.0
    scenario["ego"]["states"][0]["heading"] = 4.0
    assert "heading" in validate_scenario(scenario)
