# Scenario schema 1.0.0

Scenarios are JSON objects. A dataset split is a UTF-8 JSONL file: one object per line, keys sorted, floats rounded to 6 decimal places. The curated dataset is written as:

- `train.jsonl`, `val.jsonl`, `test.jsonl` — labeled scenarios
- `summary.json` — counts, drop statistics, and the seeds used to build the files

Units are SI. The world frame has `+x` along the road and `+y` to the left. Heading is radians, `0` along `+x`, counterclockwise, stored in `[-pi, pi]`. Lane index `0` is the rightmost travel lane; the index increases to the left. Lane id `-1` means the right shoulder or any off-lane body (cross traffic).

Time samples are `t = 0, dt, ..., horizon_s` with `horizon_s = (num_steps - 1) * dt`. The generator uses `dt = 0.1` s, `horizon_s = 8.0` s, and `num_steps = 81`.

## Object

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | Must be `"1.0.0"`. |
| `scenario_id` | string | Unique id inside a generated dataset (`scn-00000`). |
| `scenario_type` | enum | Declared type: `lane_following`, `lane_change`, `intersection_approach`, `pullover`. |
| `dt` | number | Sample period in seconds, in `(0, 1]`. |
| `horizon_s` | number | `(num_steps - 1) * dt`. |
| `num_steps` | int | Length of every `states` array. At least 2. |
| `map` | object | Road geometry. |
| `ego` | body | The planned vehicle. `agent_id` is `"ego"`. |
| `agents` | body[] | One or more surrounding agents. |
| `labels` | object or null | `null` before curation. See below after labeling. |
| `metadata` | object | Generator bookkeeping. |

### `map`

| Field | Type | Meaning |
| --- | --- | --- |
| `frame` | string | `"world"`. |
| `lane_width_m` | number | Lane width. The generator uses `3.7`. |
| `lane_ids` | int[] | `0 .. N-1`, aligned with `lane_centers_y_m`. |
| `lane_centers_y_m` | number[] | Lateral center of each travel lane. |
| `speed_limit_mps` | number | Posted limit. Not itself a rejection threshold. |
| `shoulder_center_y_m` | number | Right-shoulder reference line. The generator uses `-6.4`. |
| `intersection` | object or null | `null` off an intersection. Otherwise `stop_line_x_m` (ego-center target) and `cross_street_axis` (`"y"`). |

### Body

`agent_id` (string), `agent_class` (`vehicle`, `cyclist`, or `pedestrian`), `length_m`, `width_m`, and `states`.

Each state has `t`, `x`, `y`, `vx`, `vy`, `heading`, and `lane_id`. Velocities are world-frame meters per second. For every step `k` except the last:

```text
x[k+1] = x[k] + vx[k] * dt
y[k+1] = y[k] + vy[k] * dt
```

The final velocity is the velocity at the last sample. It is not required to generate another position.

### `metadata`

`generator`, `generator_version`, `dataset_seed`, `seed` (per-scenario), `scenario_index`, and `difficulty_intent` (`easy`, `medium`, or `hard`). The intent is the template the generator tried to build. It is not the official label.

### `labels`

Written by the curation pipeline, label version `1.0.0`:

| Field | How it is assigned |
| --- | --- |
| `scenario_type` | Intersection if the map has an intersection and ego speed drops by more than `4 m/s`. Otherwise pullover if the final lateral position is more than `1.5 m` to the right of the rightmost lane center and speed drops by more than `3 m/s`. Otherwise lane change if the nearest lane index changes and the lateral shift exceeds `0.6` lane widths. Otherwise lane following. |
| `maneuver` | `keep_lane`; `change_left` or `change_right` from the sign of the lateral shift (`+y` is left); `approach_stop` if intersection speed ends below `1 m/s`, else `yield`; `pullover_right` or `pullover_left`. |
| `difficulty` | **Hard** if the minimum bounding-box gap is `< 1.2 m`, or peak ego speed acceleration is `>= 3.0 m/s^2`, or there are at least 5 agents. **Easy** if the gap is `>= 6 m`, peak acceleration is `< 1.8 m/s^2`, and there are at most 2 agents. Otherwise **medium**. |

The gap is the minimum, over time and body pairs, of the separation between heading-aligned axis-aligned boxes. A negative gap is an overlap.

## Validation

Structural checks reject unknown or missing fields, bad enums, and inconsistent lengths. Physical checks then reject a scenario when any of the following is true:

- a non-finite number appears in a state
- sample times are not `k * dt`
- a step disagrees with `vx, vy` by more than `1e-4 m`
- speed exceeds `30 m/s`
- the speed change between samples exceeds `12 m/s^2`
- yaw rate exceeds `1.5 rad/s`
- heading is outside `[-pi, pi]`, or disagrees with `atan2(vy, vx)` by more than `1e-3 rad` when speed is above `0.5 m/s`
- any position is outside `[-5000, 5000]` m in `x` or `[-500, 500]` m in `y`
- any pair of boxes overlaps

## Deduplication and splits

Exact duplicates are the SHA-256 of the canonical JSON after removing `scenario_id`, `labels`, `metadata.seed`, and `metadata.scenario_index`, with floats rounded to 6 decimals. Near duplicates have the same scenario type and agent classes, and every compared sample differs by at most `0.02 m` (and `0.02 m/s` for agent start speed). Compared samples are the ego `(x, y)` every 10 steps and each agent's start `(x, y)`. The first scenario in input order is kept.

Remaining scenarios are labeled, then split **by labeled scenario type**. Inside a type, order is a SHA-256 permutation of `split_seed`, the type name, and `scenario_id`. Counts use the largest-remainder method with weights train/val/test = `70/15/15`. Remainder ties go to train, then val, then test. For 20 scenarios of one type this is 14/3/3.

## Truncated example

Real files contain `num_steps` states. This fragment only shows the shape:

```json
{
  "schema_version": "1.0.0",
  "scenario_id": "scn-00000",
  "scenario_type": "lane_following",
  "dt": 0.1,
  "horizon_s": 8.0,
  "num_steps": 81,
  "map": {
    "frame": "world",
    "lane_width_m": 3.7,
    "lane_ids": [0, 1, 2],
    "lane_centers_y_m": [-3.7, 0.0, 3.7],
    "speed_limit_mps": 15.0,
    "shoulder_center_y_m": -6.4,
    "intersection": null
  },
  "ego": {
    "agent_id": "ego",
    "agent_class": "vehicle",
    "length_m": 4.8,
    "width_m": 1.9,
    "states": [{"t": 0.0, "x": 0.0, "y": 0.0, "vx": 12.0, "vy": 0.0, "heading": 0.0, "lane_id": 1}]
  },
  "agents": [],
  "labels": null,
  "metadata": {
    "generator": "plannerrl.generator",
    "generator_version": "1.0.0",
    "dataset_seed": 0,
    "seed": 0,
    "scenario_index": 0,
    "difficulty_intent": "easy"
  }
}
```

The example is illustrative. A valid scenario has a full `states` array and at least one agent.
