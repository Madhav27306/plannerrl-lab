# Design notes

Decisions that are easy to miss from the code alone, plus the limits of this version. The measured nearest-miss cases are in [docs/failure_analysis.md](docs/failure_analysis.md).

## Dataset

Scenarios are synthetic and deterministic. Seed `0` and split seed `0` rebuild `data/curated/` byte for byte, including scenario ids. Templates are analytical so the automatic label agrees with the generator's intended type and difficulty on this build (`difficulty_intent_agreement` is `1.0`, and `num_type_mismatches` is `0`). The label functions still ignore the generator tag. They read the map and the trajectory, which is what a later real log would have.

The four types are separate procedures rather than one behavior model. Lane following holds a constant speed. A lane change keeps `vx` constant and moves one lane with a smoothstep from `t = 1 s` over `5 s`. An intersection uses one of three fixed braking profiles. A pullover blends speed and lateral position onto the right shoulder. That keeps the physics checks and the labels stable. It also makes the classes easy to separate from ego motion alone.

Difficulty is an interaction bucket, not a classification bucket. Hard means a bounding-box gap under `1.2 m`, peak ego speed acceleration of at least `3.0 m/s²`, or at least five agents. On this build the hard intersection and hard pullover come from braking, and the hard lane following and hard lane change come from a `0.75 m` lead gap. Agent count never reaches five. The classifier's features do not include the gap or the agents, so a hard label is often a more obvious kinematic signature rather than a harder decision.

Lane changes store a constant `vx` and a nonzero `vy`, so speed rises slightly during the lateral move and heading is `atan2(vy, vx)`. Longitudinal position is the integral of `vx` only. The stored samples still satisfy the kinematic check `x[k+1] = x[k] + vx[k] * dt` and the same relation in `y`.

Left maneuvers are scarce by construction. From the rightmost or leftmost lane the change target is the center lane, so the move is inward. A left change is only the center-lane draw that picks the left target. That is 4 of 20 lane changes. Pullover always starts in the rightmost lane and ends at the shoulder center, so `pullover_left` is 0.

Splits are stratified by scenario type only. Within a type, a SHA-256 permutation of `split_seed|type|scenario_id` assigns the largest-remainder 70/15/15 counts. Remainder ties go to train, then validation, then test. Difficulty and maneuver are not stratification keys. On this seed the test pullovers are all easy, the test split has no hard intersection, and validation has no left lane change.

Near-duplicates use a tolerance of `0.02 m` and `0.02 m/s` on a sampled ego polyline and each agent's start state, after an exact hash that ignores id, labels, and the bookkeeping seed fields. A coarser `0.5 m` grid collided two hard intersection scenarios whose initial `x` differed by about `5 cm`. The tolerance keeps those.

Floats in the JSONL are rounded to 6 decimal places. Relative features then subtract the rounded first `x`. Fixed pullover profiles can differ in the last place across different initial positions. Their logit margins still match within each difficulty.

## Baseline

The task is scenario-type classification, not a driving action. The point of the baseline is to show a train/test loop on the curated files with a metric that can be checked from outside Python.

Inputs are ego kinematics. Surrounding agents, the intersection object, and the lane graph are in the scenario because the schema and the labels need them, and because a later model can use them. Putting them in this baseline would have mixed "can we read the file" with "can we use the traffic context." The published result is the first of those.

Normalization mean and standard deviation are fit on the train matrix only, with PyTorch's population standard deviation (`unbiased=False`). A zero-variance coordinate is replaced by 1. Validation is scored and does not select the checkpoint or stop training. The test file is read only at evaluation.

The MLP is `Linear(80, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 4)` with Adam at `1e-2` for 80 epochs, batch size 16, seed 0. Class order is `lane_following`, `lane_change`, `intersection_approach`, `pullover`. Eighty epochs is enough for this separable set: the published final train loss is about `5.83e-7`, and train, validation, and test are all correct. That loss is a property of these templates. It is not evidence the architecture is appropriate for logged driving.

## C++ harness

The harness does not link libtorch. `export-cpp` writes `artifacts/baseline/weights.json`: row-major float32 weights, biases, and the train mean and standard deviation. The C++ forward pass is a scalar float32 multiply-add with ReLU on the hidden layers. Feature positions are computed in double, then cast to float, matching NumPy `float64` values cast to `float32` before the PyTorch model.

A hand-written JSON reader keeps the build on C++17 and CMake, with no third-party package. Numbers go through `std::from_chars` so the parse does not depend on locale. The published weights are peaked (the smallest test margin is about `12.5` logits), so argument order in the dot product does not change the argmax on this checkpoint. The unit test checks the sample indices against the Python schedule `(0, 5, 11, ..., 80)`. The CTest harness run compares every test scenario id, true label, predicted label, and the per-type counts with `artifacts/baseline/metrics.json`.

Latency is wall time around feature extraction plus `predict`, using `std::chrono::steady_clock`, repeated and reported as a mean and a p50. It is not a CUDA or accelerator timing. The report under `artifacts/cpp_eval/` is gitignored because the numbers move from machine to machine. The weights file is committed so the harness runs without PyTorch.

## Known limitations

- Eighty scenarios from four templates. Perfect accuracy measures template separation.
- The test split double-counts one intersection profile and omits hard intersections and non-easy pullovers.
- The model cannot fail when a lead vehicle is close, because that vehicle is not an input.
- No left pullover, and only four left lane changes. The global minimum margin is the fastest of those four.
- Agents are vehicles only. The class enum allows cyclists and pedestrians; the generator does not emit them.
- One map: three lanes, a right shoulder, and at most one intersection with a single cross-traffic agent.
- The baseline predicts a type. It does not predict a trajectory, a maneuver, or a control.

## Future work

A next dataset should make the types overlap in ego kinematics and should stratify splits by difficulty and maneuver as well as type. Features for a model that is supposed to care about traffic need the surrounding agents and the map. The evaluation worth adding, once errors exist, is a calibration check on the logit margin and a per-maneuver breakdown with left and right both represented. A planning objective, with a closed-loop rollout, is a different project from this classifier.
