"""Structural and physical validation for scenario records."""

from __future__ import annotations

import math

from plannerrl.constants import (
    AGENT_CLASSES,
    BODY_KEYS,
    DIFFICULTIES,
    HEADING_MATCH_MIN_SPEED_MPS,
    HEADING_TOL_RAD,
    KINEMATIC_TOL_M,
    LABEL_KEYS,
    LABEL_VERSION,
    MANEUVERS,
    MAP_KEYS,
    MAX_ABS_ACCEL_MPS2,
    MAX_ABS_X_M,
    MAX_ABS_Y_M,
    MAX_ABS_YAW_RATE_RADPS,
    MAX_AGENTS,
    MAX_SPEED_MPS,
    MAX_STEPS,
    METADATA_KEYS,
    MIN_AGENTS,
    MIN_STEPS,
    OVERLAP_EPS_M,
    SCENARIO_TYPES,
    SCHEMA_VERSION,
    STATE_KEYS,
    TIME_TOL_S,
    TOP_LEVEL_KEYS,
)
from plannerrl.geometry import min_bbox_gap, wrap_angle


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return _is_real(value) and math.isfinite(float(value))


def validate_scenario(scenario: object) -> list[str]:
    """Return sorted error codes. An empty list means the scenario is usable."""
    errors = _validate_structure(scenario)
    if errors or not isinstance(scenario, dict):
        return errors
    errors.extend(_validate_physics(scenario))
    return sorted(set(errors))


def _validate_structure(scenario: object) -> list[str]:
    if not isinstance(scenario, dict):
        return ["bad_type:scenario"]
    errors: list[str] = []
    keys = set(scenario)
    for key in TOP_LEVEL_KEYS:
        if key not in keys:
            errors.append(f"missing_field:{key}")
    for key in sorted(keys - set(TOP_LEVEL_KEYS)):
        errors.append(f"unknown_field:{key}")
    if errors:
        return sorted(set(errors))

    if scenario["schema_version"] != SCHEMA_VERSION:
        errors.append("bad_value:schema_version")
    if not isinstance(scenario["scenario_id"], str) or not scenario["scenario_id"]:
        errors.append("bad_type:scenario_id")
    elif len(scenario["scenario_id"]) > 128:
        errors.append("bad_value:scenario_id")
    if scenario["scenario_type"] not in SCENARIO_TYPES:
        errors.append("bad_enum:scenario_type")
    if not _is_real(scenario["dt"]) or not 0.0 < float(scenario["dt"]) <= 1.0:
        errors.append("bad_value:dt")
    if not _is_int(scenario["num_steps"]) or not MIN_STEPS <= scenario["num_steps"] <= MAX_STEPS:
        errors.append("bad_value:num_steps")
    if _is_real(scenario["dt"]) and _is_int(scenario["num_steps"]) and _is_real(scenario["horizon_s"]):
        expected = (scenario["num_steps"] - 1) * float(scenario["dt"])
        if abs(float(scenario["horizon_s"]) - expected) > TIME_TOL_S:
            errors.append("bad_value:horizon_s")
    elif not _is_real(scenario["horizon_s"]):
        errors.append("bad_type:horizon_s")

    errors.extend(_validate_map(scenario.get("map")))
    errors.extend(_validate_labels(scenario.get("labels")))
    errors.extend(_validate_metadata(scenario.get("metadata")))

    map_obj = scenario["map"] if isinstance(scenario["map"], dict) else None
    lane_ids = set()
    if isinstance(map_obj, dict) and isinstance(map_obj.get("lane_ids"), list):
        lane_ids = {v for v in map_obj["lane_ids"] if _is_int(v)}

    if isinstance(scenario["ego"], dict):
        errors.extend(_validate_body(scenario["ego"], "ego", scenario, lane_ids, require_ego_id=True))
    else:
        errors.append("bad_type:ego")

    agents = scenario["agents"]
    if not isinstance(agents, list):
        errors.append("bad_type:agents")
    elif not MIN_AGENTS <= len(agents) <= MAX_AGENTS:
        errors.append("bad_length:agents")
    else:
        for i, agent in enumerate(agents):
            if not isinstance(agent, dict):
                errors.append(f"bad_type:agents[{i}]")
                continue
            errors.extend(_validate_body(agent, f"agents[{i}]", scenario, lane_ids, require_ego_id=False))

    if errors:
        return sorted(set(errors))

    ids = [scenario["ego"]["agent_id"]] + [agent["agent_id"] for agent in scenario["agents"]]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_id")
    return sorted(set(errors))


def _validate_map(map_obj: object) -> list[str]:
    if not isinstance(map_obj, dict):
        return ["bad_type:map"]
    errors: list[str] = []
    keys = set(map_obj)
    for key in MAP_KEYS:
        if key not in keys:
            errors.append(f"missing_field:map.{key}")
    for key in sorted(keys - set(MAP_KEYS)):
        errors.append(f"unknown_field:map.{key}")
    if errors:
        return errors
    if map_obj["frame"] != "world":
        errors.append("bad_enum:map.frame")
    if not _is_finite_real(map_obj["lane_width_m"]) or float(map_obj["lane_width_m"]) <= 0.0:
        errors.append("bad_value:map.lane_width_m")
    if not _is_finite_real(map_obj["speed_limit_mps"]) or float(map_obj["speed_limit_mps"]) <= 0.0:
        errors.append("bad_value:map.speed_limit_mps")
    if not _is_finite_real(map_obj["shoulder_center_y_m"]):
        errors.append("bad_value:map.shoulder_center_y_m")
    centers = map_obj["lane_centers_y_m"]
    lane_ids = map_obj["lane_ids"]
    if not isinstance(centers, list) or not centers or not all(_is_finite_real(c) for c in centers):
        errors.append("bad_type:map.lane_centers_y_m")
    if not isinstance(lane_ids, list) or not all(_is_int(v) for v in lane_ids):
        errors.append("bad_type:map.lane_ids")
    elif isinstance(centers, list) and lane_ids != list(range(len(centers))):
        errors.append("bad_value:map.lane_ids")
    intersection = map_obj["intersection"]
    if intersection is None:
        return errors
    if not isinstance(intersection, dict):
        errors.append("bad_type:map.intersection")
        return errors
    allowed = {"stop_line_x_m", "cross_street_axis"}
    if set(intersection) != allowed:
        errors.append("bad_value:map.intersection")
        return errors
    if not _is_finite_real(intersection["stop_line_x_m"]):
        errors.append("bad_value:map.intersection.stop_line_x_m")
    if intersection["cross_street_axis"] != "y":
        errors.append("bad_enum:map.intersection.cross_street_axis")
    return errors


def _validate_labels(labels: object) -> list[str]:
    if labels is None:
        return []
    if not isinstance(labels, dict):
        return ["bad_type:labels"]
    errors: list[str] = []
    if set(labels) != set(LABEL_KEYS):
        errors.append("bad_value:labels")
        return errors
    if labels["scenario_type"] not in SCENARIO_TYPES:
        errors.append("bad_enum:labels.scenario_type")
    if labels["maneuver"] not in MANEUVERS:
        errors.append("bad_enum:labels.maneuver")
    if labels["difficulty"] not in DIFFICULTIES:
        errors.append("bad_enum:labels.difficulty")
    if labels["label_version"] != LABEL_VERSION:
        errors.append("bad_value:labels.label_version")
    return errors


def _validate_metadata(metadata: object) -> list[str]:
    if not isinstance(metadata, dict):
        return ["bad_type:metadata"]
    if set(metadata) != set(METADATA_KEYS):
        return ["bad_value:metadata"]
    errors: list[str] = []
    if not isinstance(metadata["generator"], str) or not metadata["generator"]:
        errors.append("bad_type:metadata.generator")
    if not isinstance(metadata["generator_version"], str) or not metadata["generator_version"]:
        errors.append("bad_type:metadata.generator_version")
    if not _is_int(metadata["dataset_seed"]):
        errors.append("bad_type:metadata.dataset_seed")
    if not _is_int(metadata["seed"]):
        errors.append("bad_type:metadata.seed")
    if not _is_int(metadata["scenario_index"]) or metadata["scenario_index"] < 0:
        errors.append("bad_value:metadata.scenario_index")
    if metadata["difficulty_intent"] not in DIFFICULTIES:
        errors.append("bad_enum:metadata.difficulty_intent")
    return errors


def _validate_body(
    body: dict,
    path: str,
    scenario: dict,
    lane_ids: set[int],
    require_ego_id: bool,
) -> list[str]:
    errors: list[str] = []
    keys = set(body)
    for key in BODY_KEYS:
        if key not in keys:
            errors.append(f"missing_field:{path}.{key}")
    for key in sorted(keys - set(BODY_KEYS)):
        errors.append(f"unknown_field:{path}.{key}")
    if errors:
        return errors
    if not isinstance(body["agent_id"], str) or not body["agent_id"]:
        errors.append(f"bad_type:{path}.agent_id")
    if require_ego_id and body["agent_id"] != "ego":
        errors.append("bad_value:ego.agent_id")
    if not require_ego_id and body["agent_id"] == "ego":
        errors.append(f"bad_value:{path}.agent_id")
    if body["agent_class"] not in AGENT_CLASSES:
        errors.append(f"bad_enum:{path}.agent_class")
    length = body["length_m"]
    width = body["width_m"]
    if not _is_finite_real(length) or not 0.4 <= float(length) <= 15.0:
        errors.append(f"bad_value:{path}.length_m")
    if not _is_finite_real(width) or not 0.3 <= float(width) <= 4.0:
        errors.append(f"bad_value:{path}.width_m")
    states = body["states"]
    num_steps = scenario["num_steps"] if _is_int(scenario.get("num_steps")) else None
    if not isinstance(states, list):
        errors.append(f"bad_type:{path}.states")
        return errors
    if num_steps is None or len(states) != num_steps:
        errors.append(f"bad_length:{path}.states")
        return errors
    for i, state in enumerate(states):
        if not isinstance(state, dict):
            errors.append(f"bad_type:{path}.states[{i}]")
            continue
        if set(state) != set(STATE_KEYS):
            errors.append(f"bad_value:{path}.states[{i}]")
            continue
        for key in ("t", "x", "y", "vx", "vy", "heading"):
            if not _is_real(state[key]):
                errors.append(f"bad_type:{path}.states[{i}].{key}")
        if not _is_int(state["lane_id"]):
            errors.append(f"bad_type:{path}.states[{i}].lane_id")
        elif lane_ids and state["lane_id"] != -1 and state["lane_id"] not in lane_ids:
            errors.append(f"bad_value:{path}.states[{i}].lane_id")
    return errors


def _validate_physics(scenario: dict) -> list[str]:
    bodies = [scenario["ego"], *scenario["agents"]]
    if any(_body_has_non_finite(body) for body in bodies):
        return ["non_finite"]

    errors: set[str] = set()
    dt = float(scenario["dt"])
    for body in bodies:
        states = body["states"]
        for i, state in enumerate(states):
            if abs(float(state["t"]) - i * dt) > TIME_TOL_S:
                errors.add("timebase")
            if abs(float(state["x"])) > MAX_ABS_X_M or abs(float(state["y"])) > MAX_ABS_Y_M:
                errors.add("bounds")
            speed = math.hypot(float(state["vx"]), float(state["vy"]))
            if speed > MAX_SPEED_MPS:
                errors.add("speed")
            heading = float(state["heading"])
            if heading < -math.pi - 1e-6 or heading > math.pi + 1e-6:
                errors.add("heading")
            elif speed > HEADING_MATCH_MIN_SPEED_MPS:
                expected = math.atan2(float(state["vy"]), float(state["vx"]))
                if abs(wrap_angle(heading - expected)) > HEADING_TOL_RAD:
                    errors.add("heading")
        for k in range(len(states) - 1):
            cur = states[k]
            nxt = states[k + 1]
            pred_x = float(cur["x"]) + float(cur["vx"]) * dt
            pred_y = float(cur["y"]) + float(cur["vy"]) * dt
            if abs(float(nxt["x"]) - pred_x) > KINEMATIC_TOL_M or abs(float(nxt["y"]) - pred_y) > KINEMATIC_TOL_M:
                errors.add("kinematics")
            speed_cur = math.hypot(float(cur["vx"]), float(cur["vy"]))
            speed_nxt = math.hypot(float(nxt["vx"]), float(nxt["vy"]))
            if abs(speed_nxt - speed_cur) / dt > MAX_ABS_ACCEL_MPS2:
                errors.add("acceleration")
            yaw = abs(wrap_angle(float(nxt["heading"]) - float(cur["heading"]))) / dt
            if yaw > MAX_ABS_YAW_RATE_RADPS:
                errors.add("yaw_rate")
    if min_bbox_gap(scenario) < -OVERLAP_EPS_M:
        errors.add("overlap")
    return sorted(errors)


def _body_has_non_finite(body: dict) -> bool:
    for state in body["states"]:
        for key in ("t", "x", "y", "vx", "vy", "heading"):
            value = state[key]
            if not _is_real(value) or not math.isfinite(float(value)):
                return True
    return False
