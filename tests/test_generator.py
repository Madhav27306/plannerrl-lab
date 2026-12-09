"""Generation determinism and template quality."""

from __future__ import annotations

import pytest

from plannerrl.constants import SCENARIO_TYPES
from plannerrl.generator import generate_dataset, generate_scenario
from plannerrl.geometry import min_bbox_gap, peak_speed_accel
from plannerrl.io_util import dump_scenario
from plannerrl.labels import infer_difficulty, infer_scenario_type
from plannerrl.schema import validate_scenario


def _dump_all(scenarios: list[dict]) -> list[str]:
    return [dump_scenario(s) for s in scenarios]


def test_same_seed_is_byte_identical():
    first = generate_dataset(num_per_type=3, seed=42)
    second = generate_dataset(num_per_type=3, seed=42)
    assert _dump_all(first) == _dump_all(second)


def test_different_seeds_change_the_dataset():
    first = generate_dataset(num_per_type=1, seed=1)
    second = generate_dataset(num_per_type=1, seed=2)
    assert _dump_all(first) != _dump_all(second)


def test_all_scenario_types_are_produced():
    scenarios = generate_dataset(num_per_type=1, seed=0)
    assert {s["scenario_type"] for s in scenarios} == set(SCENARIO_TYPES)
    assert len({s["scenario_id"] for s in scenarios}) == len(scenarios)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_generated_scenarios_match_schema_and_intent(seed: int):
    for scenario in generate_dataset(num_per_type=3, seed=seed):
        errors = validate_scenario(scenario)
        assert errors == [], (scenario["scenario_id"], errors)
        inferred = infer_scenario_type(scenario)
        difficulty = infer_difficulty(scenario)
        assert inferred == scenario["scenario_type"], (scenario["scenario_id"], inferred)
        assert difficulty == scenario["metadata"]["difficulty_intent"], (
            scenario["scenario_id"],
            scenario["scenario_type"],
            scenario["metadata"]["difficulty_intent"],
            difficulty,
            min_bbox_gap(scenario),
            peak_speed_accel(scenario["ego"]["states"], scenario["dt"]),
        )


def test_direct_scenario_call_is_deterministic():
    kwargs = {
        "scenario_type": "pullover",
        "seed": 99,
        "index": 4,
        "difficulty_intent": "hard",
        "dataset_seed": 3,
    }
    assert dump_scenario(generate_scenario(**kwargs)) == dump_scenario(generate_scenario(**kwargs))
