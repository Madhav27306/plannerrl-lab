"""Shared versions, road geometry, label thresholds, and physical limits."""

from __future__ import annotations

SCHEMA_VERSION = "1.0.0"
LABEL_VERSION = "1.0.0"
GENERATOR_VERSION = "1.0.0"
GENERATOR_NAME = "plannerrl.generator"
DATASET_NAME = "plannerrl-sim-driving-v1"

# Inclusive sample times t = 0, dt, ..., horizon.
DT = 0.1
HORIZON_S = 8.0
NUM_STEPS = 81

LANE_WIDTH_M = 3.7
# Index 0 is the rightmost travel lane. +y is left.
LANE_CENTERS_Y_M = (-3.7, 0.0, 3.7)
SHOULDER_CENTER_Y_M = -6.4
SPEED_LIMIT_MPS = 15.0

EGO_LENGTH_M = 4.8
EGO_WIDTH_M = 1.9
AGENT_LENGTH_M = 4.5
AGENT_WIDTH_M = 1.8

SCENARIO_TYPES = (
    "lane_following",
    "lane_change",
    "intersection_approach",
    "pullover",
)
MANEUVERS = (
    "keep_lane",
    "change_left",
    "change_right",
    "approach_stop",
    "yield",
    "pullover_right",
    "pullover_left",
)
DIFFICULTIES = ("easy", "medium", "hard")
AGENT_CLASSES = ("vehicle", "cyclist", "pedestrian")

# Automatic difficulty. Hard wins over easy if both could match.
HARD_GAP_M = 1.2
EASY_GAP_M = 6.0
HARD_ACCEL_MPS2 = 3.0
EASY_ACCEL_MPS2 = 1.8
HARD_MIN_AGENTS = 5
EASY_MAX_AGENTS = 2

INTERSECTION_MIN_SPEED_DROP_MPS = 4.0
PULLOVER_MIN_SPEED_DROP_MPS = 3.0
PULLOVER_MIN_SHOULDER_OFFSET_M = 1.5
LANE_CHANGE_MIN_SHIFT_FRACTION = 0.6
STOP_SPEED_MPS = 1.0

MAX_SPEED_MPS = 30.0
MAX_ABS_ACCEL_MPS2 = 12.0
MAX_ABS_YAW_RATE_RADPS = 1.5
MAX_ABS_X_M = 5000.0
MAX_ABS_Y_M = 500.0
KINEMATIC_TOL_M = 1e-4
HEADING_TOL_RAD = 1e-3
HEADING_MATCH_MIN_SPEED_MPS = 0.5
TIME_TOL_S = 1e-6
OVERLAP_EPS_M = 1e-4
MIN_AGENTS = 1
MAX_AGENTS = 32
MIN_STEPS = 2
MAX_STEPS = 4096

SPLIT_NAMES = ("train", "val", "test")
# Largest-remainder weights. Must sum to 100.
SPLIT_WEIGHTS = (70, 15, 15)

# Near-duplicate tolerance on sampled ego positions and agent starts.
NEAR_DUP_TOL_M = 0.02
NEAR_DUP_SPEED_TOL_MPS = 0.02

METADATA_KEYS = (
    "generator",
    "generator_version",
    "dataset_seed",
    "seed",
    "scenario_index",
    "difficulty_intent",
)
LABEL_KEYS = ("scenario_type", "maneuver", "difficulty", "label_version")
TOP_LEVEL_KEYS = (
    "schema_version",
    "scenario_id",
    "scenario_type",
    "dt",
    "horizon_s",
    "num_steps",
    "map",
    "ego",
    "agents",
    "labels",
    "metadata",
)
MAP_KEYS = (
    "frame",
    "lane_width_m",
    "lane_ids",
    "lane_centers_y_m",
    "speed_limit_mps",
    "shoulder_center_y_m",
    "intersection",
)
BODY_KEYS = ("agent_id", "agent_class", "length_m", "width_m", "states")
STATE_KEYS = ("t", "x", "y", "vx", "vy", "heading", "lane_id")
