"""Fixed-length ego features for the Phase 2 scenario-type baseline.

Each scenario becomes an 80-dimensional vector: 16 evenly spaced ego states,
each with position relative to the first sample, velocity, and heading. Labels
are not read.
"""

from __future__ import annotations

import numpy as np

FEATURE_VERSION = "1.0.0"
FEATURE_SAMPLES = 16
FEATURE_CHANNELS = 5
INPUT_DIM = FEATURE_SAMPLES * FEATURE_CHANNELS


def sample_indices(num_steps: int, num_samples: int = FEATURE_SAMPLES) -> list[int]:
    """Inclusive, deterministic indices from the first state to the last."""
    if num_steps < 2:
        raise ValueError("a scenario needs at least two states")
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    last = num_steps - 1
    span = num_samples - 1
    return [min(last, int(round(i * last / span))) for i in range(num_samples)]


def featurize(scenario: dict) -> np.ndarray:
    """Return the ego trajectory feature vector for one scenario."""
    states = scenario["ego"]["states"]
    indices = sample_indices(len(states), FEATURE_SAMPLES)
    origin_x = float(states[0]["x"])
    origin_y = float(states[0]["y"])
    values: list[float] = []
    for index in indices:
        state = states[index]
        values.extend(
            (
                float(state["x"]) - origin_x,
                float(state["y"]) - origin_y,
                float(state["vx"]),
                float(state["vy"]),
                float(state["heading"]),
            )
        )
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (INPUT_DIM,):
        raise RuntimeError(f"expected feature shape {(INPUT_DIM,)}, got {array.shape}")
    return array
