"""Automatic scenario labels derived from the trajectory, not the generator tag."""

from __future__ import annotations

import copy
import math

from plannerrl.constants import (
    EASY_ACCEL_MPS2,
    EASY_GAP_M,
    EASY_MAX_AGENTS,
    HARD_ACCEL_MPS2,
    HARD_GAP_M,
    HARD_MIN_AGENTS,
    INTERSECTION_MIN_SPEED_DROP_MPS,
    LABEL_VERSION,
    LANE_CHANGE_MIN_SHIFT_FRACTION,
    PULLOVER_MIN_SHOULDER_OFFSET_M,
    PULLOVER_MIN_SPEED_DROP_MPS,
    STOP_SPEED_MPS,
)
from plannerrl.geometry import min_bbox_gap, nearest_lane_index, peak_speed_accel


def _speed(state: dict) -> float:
    return math.hypot(state["vx"], state["vy"])


def infer_scenario_type(scenario: dict) -> str:
    """Classify a scenario from map context and the ego trajectory."""
    ego = scenario["ego"]["states"]
    y0 = float(ego[0]["y"])
    y1 = float(ego[-1]["y"])
    drop = _speed(ego[0]) - _speed(ego[-1])
    centers = scenario["map"]["lane_centers_y_m"]
    lane_width = float(scenario["map"]["lane_width_m"])
    rightmost = min(centers)
    if scenario["map"]["intersection"] is not None and drop > INTERSECTION_MIN_SPEED_DROP_MPS:
        return "intersection_approach"
    if (rightmost - y1) > PULLOVER_MIN_SHOULDER_OFFSET_M and drop > PULLOVER_MIN_SPEED_DROP_MPS:
        return "pullover"
    lane_delta = abs(nearest_lane_index(y1, centers) - nearest_lane_index(y0, centers))
    if lane_delta >= 1 and abs(y1 - y0) > LANE_CHANGE_MIN_SHIFT_FRACTION * lane_width:
        return "lane_change"
    return "lane_following"


def infer_maneuver(scenario: dict, scenario_type: str) -> str:
    """Maneuver label for an already classified scenario type."""
    ego = scenario["ego"]["states"]
    y0 = float(ego[0]["y"])
    y1 = float(ego[-1]["y"])
    if scenario_type == "lane_following":
        return "keep_lane"
    if scenario_type == "lane_change":
        return "change_left" if y1 > y0 else "change_right"
    if scenario_type == "intersection_approach":
        return "approach_stop" if _speed(ego[-1]) < STOP_SPEED_MPS else "yield"
    if scenario_type == "pullover":
        return "pullover_right" if y1 <= y0 else "pullover_left"
    raise ValueError(f"unknown scenario_type {scenario_type!r}")


def infer_difficulty(scenario: dict) -> str:
    """Bucket difficulty from clearance, ego speed change, and agent count.

    Hard if the minimum bounding-box gap is below ``HARD_GAP_M``, the peak
    ego speed acceleration is at least ``HARD_ACCEL_MPS2``, or there are at
    least ``HARD_MIN_AGENTS`` agents. Easy if the gap is at least ``EASY_GAP_M``,
    peak acceleration is below ``EASY_ACCEL_MPS2``, and the agent count is at
    most ``EASY_MAX_AGENTS``. Everything else is medium.
    """
    gap = min_bbox_gap(scenario)
    accel = peak_speed_accel(scenario["ego"]["states"], float(scenario["dt"]))
    n_agents = len(scenario["agents"])
    if gap < HARD_GAP_M or accel >= HARD_ACCEL_MPS2 or n_agents >= HARD_MIN_AGENTS:
        return "hard"
    if gap >= EASY_GAP_M and accel < EASY_ACCEL_MPS2 and n_agents <= EASY_MAX_AGENTS:
        return "easy"
    return "medium"


def label_scenario(scenario: dict) -> dict:
    """Return a copy of ``scenario`` with automatic ``labels`` filled in."""
    labeled = copy.deepcopy(scenario)
    scenario_type = infer_scenario_type(labeled)
    labeled["labels"] = {
        "scenario_type": scenario_type,
        "maneuver": infer_maneuver(labeled, scenario_type),
        "difficulty": infer_difficulty(labeled),
        "label_version": LABEL_VERSION,
    }
    return labeled
