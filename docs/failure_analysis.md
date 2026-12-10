# Failure analysis

The published baseline classifies every curated scenario correctly: 56/56 train, 12/12 validation, and 12/12 test, including 3/3 on each scenario type in the held-out split. There is no off-diagonal cell in the confusion matrices in `artifacts/baseline/metrics.json`. This note triages the closest calls, the cases the dataset calls hard, and the coverage holes that a perfect accuracy number hides.

## How the margins were measured

Scores come from `artifacts/baseline/model.pt`, the ego-trajectory MLP trained only on `data/curated/train.jsonl`. Each scenario is the same 80-dimensional feature vector used in training: 16 ego states, each `(dx, dy, vx, vy, heading)` relative to the first sample. Logits are float32. The margin is the top logit minus the second logit. The runner-up is the class with the second logit. Top-class probabilities are softmax over the four logits.

Final training loss on the published run is `5.833e-7`. Every scenario in all three splits has a top-class probability of at least `0.999987`. The smallest margin in the dataset is `11.248` logits. The smallest margin on the test split is `12.491`.

## Why every call is still easy

The four generator templates barely overlap in the features the model sees.

| Type | Lateral shift | Speed change | Distinct ego profiles in the 80 scenarios |
| --- | --- | --- | --- |
| Lane following | `0 m` | `0 m/s` | 20, one per scenario |
| Lane change | `±3.7 m` (one lane) | speed stays near the initial `11–13 m/s` | 20 |
| Intersection approach | `0 m` | drop of `9.6`, `13.0`, or `14.0 m/s` | 3, one per difficulty |
| Pullover | `-2.7 m` (right shoulder) | drop of `4`, `8`, or `11 m/s` | margins collapse to one value per difficulty |

Lane following is constant speed in a lane. A lane change is that same speed plus a one-lane lateral move. An intersection approach is straight braking. A pullover is a rightward move onto the shoulder while slowing down. Those four signatures are far apart for an MLP, so accuracy saturates. Of the 80 scenarios, 51 have a unique feature vector. The other 29 repeat an intersection or pullover profile, because those templates fix the speed and lateral path and the features discard the random initial `x`.

The test split has 11 unique feature vectors out of 12 rows. `scn-00046` and `scn-00058` are the same easy yield profile.

Difficulty does not mean "harder to classify." The label is hard when the bounding-box gap is under `1.2 m`, peak ego speed acceleration is at least `3.0 m/s²`, or there are at least 5 agents. The network never receives agents, the gap, or the intersection flag. A close lead vehicle cannot move the logits. Stronger braking, which is what makes an intersection or pullover "hard," makes the speed signature larger and the margin bigger.

## Lane following

All 20 are `keep_lane`: `dy = 0`, speed drop `0`, one or two agents, no intersection. The runner-up is `lane_change` on every one. Margins sit in a narrow band.

| Split | Minimum margin | Median margin |
| --- | --- | --- |
| Train | 16.038 (`scn-00019`, medium) | 17.509 |
| Validation | 17.818 (`scn-00009`, easy) | 18.395 |
| Test | 18.577 (`scn-00008`, hard) | 19.032 |

Test rows:

| Scenario | Difficulty | Speed | Gap | Margin | Top probability |
| --- | --- | --- | --- | --- | --- |
| `scn-00008` | hard | `12.322 m/s` | `0.75 m` | 18.577 | 1.000000 |
| `scn-00006` | easy | `12.530 m/s` | `20 m` | 19.032 | 1.000000 |
| `scn-00007` | medium | `12.861 m/s` | `4 m` | 19.779 | 1.000000 |

`scn-00008` is the closest lane-following case in the test set, and it is the one with a `0.75 m` lead gap. That gap is invisible to the model. Across the whole dataset the lowest lane-following margin is the slowest medium case (`scn-00019`, `11.275 m/s`, margin `16.038`), and easy, medium, and hard margins overlap (`16.0` to `19.8`). Interaction stress and classification confidence are different axes here.

The structural limit is that any real lane-following trace with a small drift, a speed change, or a gentle curve would leave this template. The model has only seen constant `vx`, zero `vy`, and zero heading.

## Lane change

Sixteen changes go right and four go left. A left change happens only when the generator starts in the center lane and draws the left target. Outer lanes always move inward. Validation contains no left change. The test split contains one (`scn-00023`).

The runner-up is `lane_following` on 19 of 20 changes. The exception is `scn-00020`, an easy left change at `11.160 m/s`, whose runner-up is `intersection_approach` with a still-large margin of `18.649`.

The lowest margin in the entire dataset is a lane change, and it is not in the test split:

| Scenario | Split | Maneuver | Difficulty | Speed | Peak heading | Gap | Margin | Top probability | Runner-up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scn-00022` | train | `change_left` | hard | `12.622 m/s` | `0.109 rad` | `0.75 m` | 11.248 | 0.999987 | `lane_following` |

Right changes at similar or higher speed stay near an 18 logit gap (`scn-00025` is `12.899 m/s` with margin `18.074`). `scn-00022` is the fastest of the four left changes, so the heading during the maneuver is the smallest (`atan2(vy, vx)` shrinks as `vx` grows; peak `|vy|` is `1.386 m/s` on every lane change). Combined with only four left examples, that is the nearest the dataset comes to a keep-lane trajectory. It is still a confident correct call.

Test rows, all correct, runner-up `lane_following`:

| Scenario | Maneuver | Difficulty | Speed | Gap | Margin |
| --- | --- | --- | --- | --- | --- |
| `scn-00021` | `change_right` | medium | `12.815 m/s` | `3.91 m` | 18.173 |
| `scn-00023` | `change_left` | easy | `11.626 m/s` | `19.90 m` | 18.297 |
| `scn-00031` | `change_right` | hard | `12.416 m/s` | `0.75 m` | 18.753 |

The hard test change has a larger margin than the easy one. The `0.75 m` lead in the target lane does not enter the features. Lateral shift is one full lane on every sample, so the model never sees a partial, aborted, or multi-lane change.

## Intersection approach

Braking is one of three fixed profiles. Randomness is only the initial `x`, which the features remove, so each difficulty is a single repeated vector.

| Difficulty | Profile | Margin on every copy | Count |
| --- | --- | --- | --- |
| Easy | `12.0 → 2.4 m/s`, accel `-1.2 m/s²`, maneuver `yield` | 12.491 | 7 |
| Medium | `13.0 → 0 m/s`, accel `-2.3 m/s²`, maneuver `approach_stop` | 24.193 | 7 |
| Hard | `14.0 → 0 m/s`, accel `-3.4 m/s²`, maneuver `approach_stop` | 30.414 | 6 |

The runner-up is `lane_change` on all 20. The easy yield is the closest intersection to the rest of the dataset: straight driving, a `9.6 m/s` speed drop, and a final speed of `2.4 m/s` that does not count as a stop (the stop threshold is `1 m/s`). Its top probability is `0.999996` and the runner-up probability is `3.76e-6`.

Two of the three test intersections are that easy yield, and they are the same feature vector:

| Scenario | Difficulty | Maneuver | Margin |
| --- | --- | --- | --- |
| `scn-00046` | easy | `yield` | 12.491 |
| `scn-00058` | easy | `yield` | 12.491 |
| `scn-00056` | medium | `approach_stop` | 24.193 |

`scn-00046` and `scn-00058` are the lowest-margin test cases of any type. The test split contains no hard intersection. Validation contains only the medium stop. A reader who looks only at test accuracy never sees the harder braking profile, and also double-counts the easiest one.

The label uses the map intersection flag plus a speed drop above `4 m/s`. The model only sees the braking. A straight slowdown on an open road, or an intersection the ego crosses at constant speed, is outside the training support. Cross traffic is one vehicle on `y = -30 m` and does not affect the score.

## Pullover

Every pullover is `pullover_right`: start in the rightmost lane (`y = -3.7 m`) and end on the shoulder (`y = -6.4 m`), so `dy = -2.7 m`. `pullover_left` has count 0. The lead vehicle is about `20 m` ahead, so the gap stays near `20 m` and difficulty comes from the speed profile.

| Difficulty | Speed | Margin on every copy |
| --- | --- | --- |
| Easy | `9 → 5 m/s` | 28.715 |
| Medium | `13 → 5 m/s` | 29.752 |
| Hard | `14 → 3 m/s` | 34.081 |

The runner-up is `lane_change` on all 20. Pullover is the most separated class because it is the only template that both moves right of the travel lanes and slows down.

The entire test slice is the easy profile. `scn-00060`, `scn-00063`, and `scn-00075` share margin `28.715`, top probability `1.000000`, and runner-up probability about `3.4e-13`. Validation has one easy and two medium pullovers and no hard pullover. The largest speed drop (`11 m/s`, hard) is a train-only pattern.

A pullover that ended in lane, or a left pull-off, would not match this template. The shoulder offset that the label rule uses (`1.5 m` right of the rightmost center) is always `2.7 m` in the data.

## What to take from the perfect score

Held-out accuracy is 12/12 because the test rows are the same four kinematic templates as the train rows, with two of the twelve test rows identical. The nearest miss anywhere is still a left lane change the model has barely seen, and that miss is `11` logits away from the runner-up. The cases labeled hard are often the most confident, because hardness was defined with agents and braking, and only the braking shows up in the input.

A useful next dataset would put the classes closer together: a lane change of less than a full lane, a slowdown that is not an intersection, a pullover with a smaller shoulder offset, and leftward maneuvers in both the lane-change and pullover templates. Until then, the per-type margins above are the right reading of this baseline, and the accuracy table is the coarse one.
