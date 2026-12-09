"""Deterministic generator for simulated driving planning scenarios.

Each scenario is a fixed-horizon trajectory of an ego vehicle and surrounding
agents. The per-scenario seed is mixed from the dataset seed and the scenario
index, then consumed by a NumPy Generator. The same ``(num_per_type, seed)``
pair always yields the same records.

``metadata.difficulty_intent`` is the template the generator aimed for. The
curation pipeline recomputes the official difficulty label from the trajectory.
"""

from __future__ import annotations

import math

import numpy as np

from plannerrl.constants import (
    AGENT_LENGTH_M,
    AGENT_WIDTH_M,
    DT,
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    GENERATOR_NAME,
    GENERATOR_VERSION,
    HORIZON_S,
    LANE_CENTERS_Y_M,
    LANE_WIDTH_M,
    NUM_STEPS,
    SCENARIO_TYPES,
    SCHEMA_VERSION,
    SHOULDER_CENTER_Y_M,
    SPEED_LIMIT_MPS,
)
from plannerrl.geometry import lane_id_at_y

DIFFICULTY_INTENTS = ("easy", "medium", "hard")
_LONG_HALF_M = (EGO_LENGTH_M + AGENT_LENGTH_M) / 2.0

assert NUM_STEPS == int(round(HORIZON_S / DT)) + 1


def mix_seed(dataset_seed: int, index: int) -> int:
    """Stable 32-bit seed for scenario ``index`` under ``dataset_seed``."""
    z = (int(dataset_seed) + 0x9E3779B97F4A7C15 * (int(index) + 1)) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return int(z & 0xFFFFFFFF)


def generate_dataset(num_per_type: int = 20, seed: int = 0) -> list[dict]:
    """Generate a balanced list of scenarios, cycling easy/medium/hard within each type."""
    if num_per_type < 0:
        raise ValueError("num_per_type must be >= 0")
    scenarios: list[dict] = []
    index = 0
    for scenario_type in SCENARIO_TYPES:
        for j in range(num_per_type):
            intent = DIFFICULTY_INTENTS[j % 3]
            scenarios.append(
                generate_scenario(
                    scenario_type=scenario_type,
                    seed=mix_seed(seed, index),
                    index=index,
                    difficulty_intent=intent,
                    dataset_seed=seed,
                )
            )
            index += 1
    return scenarios


def generate_scenario(
    scenario_type: str,
    seed: int,
    index: int,
    difficulty_intent: str,
    dataset_seed: int,
) -> dict:
    """Generate one scenario. ``seed`` fully determines the random draws."""
    if scenario_type not in SCENARIO_TYPES:
        raise ValueError(f"unknown scenario_type {scenario_type!r}")
    if difficulty_intent not in DIFFICULTY_INTENTS:
        raise ValueError(f"unknown difficulty_intent {difficulty_intent!r}")

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    times = _times()
    if scenario_type == "lane_following":
        ego_states, agents, map_obj = _lane_following(rng, times, difficulty_intent)
    elif scenario_type == "lane_change":
        ego_states, agents, map_obj = _lane_change(rng, times, difficulty_intent)
    elif scenario_type == "intersection_approach":
        ego_states, agents, map_obj = _intersection(rng, times, difficulty_intent)
    else:
        ego_states, agents, map_obj = _pullover(rng, times, difficulty_intent)

    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": f"scn-{index:05d}",
        "scenario_type": scenario_type,
        "dt": float(DT),
        "horizon_s": float(HORIZON_S),
        "num_steps": int(NUM_STEPS),
        "map": map_obj,
        "ego": _body("ego", EGO_LENGTH_M, EGO_WIDTH_M, ego_states),
        "agents": agents,
        "labels": None,
        "metadata": {
            "generator": GENERATOR_NAME,
            "generator_version": GENERATOR_VERSION,
            "dataset_seed": int(dataset_seed),
            "seed": int(seed) & 0xFFFFFFFF,
            "scenario_index": int(index),
            "difficulty_intent": difficulty_intent,
        },
    }


def _times() -> np.ndarray:
    return np.arange(NUM_STEPS, dtype=np.float64) * np.float64(DT)


def _smoothstep(u: np.ndarray) -> np.ndarray:
    clipped = np.clip(u, 0.0, 1.0)
    return 6.0 * clipped**5 - 15.0 * clipped**4 + 10.0 * clipped**3


def _lead_center_dx(clearance_m: float) -> float:
    return _LONG_HALF_M + clearance_m


def _base_map(intersection: dict | None = None) -> dict:
    return {
        "frame": "world",
        "lane_width_m": float(LANE_WIDTH_M),
        "lane_ids": [0, 1, 2],
        "lane_centers_y_m": [float(c) for c in LANE_CENTERS_Y_M],
        "speed_limit_mps": float(SPEED_LIMIT_MPS),
        "shoulder_center_y_m": float(SHOULDER_CENTER_Y_M),
        "intersection": intersection,
    }


def _integrate(x0: float, y0: float, vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(vx)
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    x[0] = x0
    y[0] = y0
    dt = float(DT)
    for k in range(n - 1):
        x[k + 1] = x[k] + float(vx[k]) * dt
        y[k + 1] = y[k] + float(vy[k]) * dt
    return x, y


def _vy_from_y(y: np.ndarray) -> np.ndarray:
    """Forward differences so stored ``vy`` reproduces ``y`` under ``DT``."""
    vy = np.zeros(len(y), dtype=np.float64)
    vy[:-1] = np.diff(y) / float(DT)
    vy[-1] = vy[-2]
    return vy


def _pack_states(
    times: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    map_obj: dict,
    lane_override: int | None = None,
) -> list[dict]:
    centers = map_obj["lane_centers_y_m"]
    width = float(map_obj["lane_width_m"])
    states: list[dict] = []
    heading = 0.0
    for i in range(len(times)):
        svx = float(vx[i])
        svy = float(vy[i])
        speed = math.hypot(svx, svy)
        if speed >= 0.25:
            heading = math.atan2(svy, svx)
        sy = float(y[i])
        if lane_override is None:
            lane_id = lane_id_at_y(sy, centers, width)
        else:
            lane_id = lane_override
        states.append(
            {
                "t": float(i * DT),
                "x": float(x[i]),
                "y": sy,
                "vx": svx,
                "vy": svy,
                "heading": float(heading),
                "lane_id": int(lane_id),
            }
        )
    return states


def _body(agent_id: str, length: float, width: float, states: list[dict]) -> dict:
    return {
        "agent_id": agent_id,
        "agent_class": "vehicle",
        "length_m": float(length),
        "width_m": float(width),
        "states": states,
    }


def _constant_agent(
    agent_id: str,
    x0: float,
    y0: float,
    vx: float,
    vy: float,
    times: np.ndarray,
    map_obj: dict,
    lane_override: int | None = None,
) -> dict:
    n = len(times)
    vx_arr = np.full(n, float(vx), dtype=np.float64)
    vy_arr = np.full(n, float(vy), dtype=np.float64)
    x, y = _integrate(x0, y0, vx_arr, vy_arr)
    states = _pack_states(times, x, y, vx_arr, vy_arr, map_obj, lane_override=lane_override)
    return _body(agent_id, AGENT_LENGTH_M, AGENT_WIDTH_M, states)


def _straight_ego(
    times: np.ndarray,
    x0: float,
    y: float,
    speed: np.ndarray,
    map_obj: dict,
) -> list[dict]:
    vx = np.asarray(speed, dtype=np.float64).copy()
    vy = np.zeros(len(times), dtype=np.float64)
    x, y_arr = _integrate(x0, y, vx, vy)
    return _pack_states(times, x, y_arr, vx, vy, map_obj)


def _lane_following(rng: np.random.Generator, times: np.ndarray, intent: str) -> tuple[list[dict], list[dict], dict]:
    map_obj = _base_map()
    lane = int(rng.integers(0, 3))
    x0 = float(rng.uniform(0.0, 20.0))
    v = float(rng.uniform(11.0, 13.0))
    y = float(LANE_CENTERS_Y_M[lane])
    speed = np.full(len(times), v, dtype=np.float64)
    ego = _straight_ego(times, x0, y, speed, map_obj)
    agents: list[dict] = []
    if intent == "easy":
        agents.append(_constant_agent("agent-00", x0 + _lead_center_dx(20.0), y, v, 0.0, times, map_obj))
    elif intent == "medium":
        agents.append(_constant_agent("agent-00", x0 + _lead_center_dx(4.0), y, v, 0.0, times, map_obj))
        agents.append(_constant_agent("agent-01", x0 - _lead_center_dx(15.0), y, v, 0.0, times, map_obj))
    else:
        v_rel = 1.4
        dx_final = _lead_center_dx(0.75)
        agents.append(
            _constant_agent(
                "agent-00",
                x0 + dx_final + v_rel * HORIZON_S,
                y,
                v - v_rel,
                0.0,
                times,
                map_obj,
            )
        )
        agents.append(_constant_agent("agent-01", x0 - _lead_center_dx(15.0), y, v, 0.0, times, map_obj))
    return ego, agents, map_obj


def _lane_change(rng: np.random.Generator, times: np.ndarray, intent: str) -> tuple[list[dict], list[dict], dict]:
    map_obj = _base_map()
    start = int(rng.integers(0, 3))
    choice = float(rng.random())
    x0 = float(rng.uniform(0.0, 20.0))
    v = float(rng.uniform(11.0, 13.0))
    if start == 0:
        target = 1
    elif start == 2:
        target = 1
    else:
        target = 0 if choice < 0.5 else 2
    y0 = float(LANE_CENTERS_Y_M[start])
    y1 = float(LANE_CENTERS_Y_M[target])
    t0 = 1.0
    duration = 5.0
    y = y0 + (y1 - y0) * _smoothstep((times - t0) / duration)
    vx = np.full(len(times), v, dtype=np.float64)
    vy = _vy_from_y(y)
    x, _ = _integrate(x0, y0, vx, np.zeros(len(times), dtype=np.float64))
    ego = _pack_states(times, x, y, vx, vy, map_obj)

    agents: list[dict] = []
    if intent == "hard":
        v_rel = 1.2
        dx_final = _lead_center_dx(0.75)
        agents.append(
            _constant_agent(
                "agent-00",
                x0 + dx_final + v_rel * HORIZON_S,
                y1,
                v - v_rel,
                0.0,
                times,
                map_obj,
            )
        )
    elif intent == "medium":
        agents.append(_constant_agent("agent-00", x0 + _lead_center_dx(4.0), y0, v, 0.0, times, map_obj))
        other = min({0, 1, 2} - {start, target})
        agents.append(
            _constant_agent(
                "agent-01",
                x0 - _lead_center_dx(18.0),
                float(LANE_CENTERS_Y_M[other]),
                v,
                0.0,
                times,
                map_obj,
            )
        )
    else:
        agents.append(_constant_agent("agent-00", x0 + _lead_center_dx(20.0), y0, v, 0.0, times, map_obj))
    return ego, agents, map_obj


def _intersection(rng: np.random.Generator, times: np.ndarray, intent: str) -> tuple[list[dict], list[dict], dict]:
    # Fixed braking profiles keep the automatic difficulty bucket stable.
    # Easy yields through the intersection; medium and hard come to a stop.
    if intent == "easy":
        v0, accel = 12.0, -1.2
    elif intent == "medium":
        v0, accel = 13.0, -2.3
    else:
        v0, accel = 14.0, -3.4
    x0 = float(rng.uniform(0.0, 15.0))
    y = float(LANE_CENTERS_Y_M[1])
    speed = np.maximum(0.0, v0 + accel * times)
    vx = np.asarray(speed, dtype=np.float64)
    vy = np.zeros(len(times), dtype=np.float64)
    x, y_arr = _integrate(x0, y, vx, vy)
    final_x = float(x[-1])
    stop_line = final_x + 8.0 if intent == "easy" else final_x
    map_obj = _base_map(
        intersection={
            "stop_line_x_m": float(stop_line),
            "cross_street_axis": "y",
        }
    )
    ego = _pack_states(times, x, y_arr, vx, vy, map_obj)
    # Cross traffic stays ahead of the stopped (or still-moving) ego, so the
    # longitudinal gap stays comfortable and difficulty comes from braking.
    agents = [
        _constant_agent(
            "agent-00",
            final_x + 12.0,
            -30.0,
            0.0,
            6.0,
            times,
            map_obj,
            lane_override=-1,
        )
    ]
    return ego, agents, map_obj


def _pullover(rng: np.random.Generator, times: np.ndarray, intent: str) -> tuple[list[dict], list[dict], dict]:
    map_obj = _base_map()
    x0 = float(rng.uniform(0.0, 20.0))
    y0 = float(LANE_CENTERS_Y_M[0])
    y1 = float(SHOULDER_CENTER_Y_M)
    t0 = 0.4
    if intent == "easy":
        v0, vf, duration = 9.0, 5.0, 7.0
    elif intent == "medium":
        v0, vf, duration = 13.0, 5.0, 7.0
    else:
        v0, vf, duration = 14.0, 3.0, 5.5
    blend = _smoothstep((times - t0) / duration)
    speed = vf + (v0 - vf) * (1.0 - blend)
    y = y0 + (y1 - y0) * blend
    vx = np.asarray(speed, dtype=np.float64)
    vy = _vy_from_y(y)
    x, _ = _integrate(x0, y0, vx, np.zeros(len(times), dtype=np.float64))
    ego = _pack_states(times, x, y, vx, vy, map_obj)
    agents = [
        _constant_agent("agent-00", x0 + _lead_center_dx(20.0), y0, v0, 0.0, times, map_obj),
    ]
    return ego, agents, map_obj
