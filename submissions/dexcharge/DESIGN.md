# DexCharge Phase 1C Design

## Coordinate System

- +X is insertion.
- Y is horizontal correction.
- Z is vertical correction.
- Socket perturbations are compiled into deterministic per-episode scene variants before the first `mj_step`.

## Scene and Joint Hierarchy

The actuated chain is:

`stage_x -> stage_y -> stage_z -> stage_roll -> stage_pitch -> stage_yaw -> compliance_x -> compliance_y -> compliance_z -> compliance_roll -> compliance_pitch -> compliance_yaw -> dev_fixture -> connector`.

`compliance_x` is passive axial compliance with range `[-0.012, 0.004]`, stiffness `3600 N/m`, and damping `18.0 N s/m`. The wrist also includes passive Y/Z and roll/pitch/yaw compliance.

## Geometry Dimensions

- Connector nose half-size: X `0.014 m`, Y `0.0062 m`, Z `0.0062 m`.
- Connector body half-size: X `0.014 m`, Y `0.0090 m`, Z `0.0090 m`.
- Entrance lead-in rail centers taper from about `+/-0.0225 m` to `+/-0.0122 m`.
- Final side/top/bottom rail centers are about `+/-0.0122 m` with radius `0.0020 m`.
- Approximate final throat half-clearance is about `0.0102 m`.
- Insertion tunnel length is about `0.072 m`.
- Seating stop primitives are at socket-local X `0.056 m`.
- The asymmetric key rail is a primitive collision geom on the connector; a mirror-space wrong-key block remains collision-enabled.

## Collision Architecture

Only connector and socket primitives carry meaningful insertion contacts. Visual marks and the temporary fixture body are non-colliding. No equality weld joins connector and socket. Collision pairs are audited in `outputs/phase1b_contact_pairs.json`; no pair is disabled solely to improve score.

## Sensor Architecture

The model includes four named touch sensors, compliance joint position/velocity sensors including X, stage joint position/velocity sensors, actuator force sensors, and local wrist `force`/`torque` sensors at `wrist_wrench_site`. MuJoCo reports the wrist wrench in the local sensor-site frame. Evaluator-only socket frame sensors are not included in controller observations.

## Metric Equations

The evaluator derives task metrics from relative connector/socket frames:

- `p_rel = R_socket^T * (p_connector_tip - p_socket_entrance)` for insertion depth.
- Insertion depth is `p_rel.x`.
- Lateral error is `sqrt(p_socket_frame_rel.y^2 + p_socket_frame_rel.z^2)`.
- Orientation error is from `R_socket^T * R_connector`, reported as socket-local pitch and yaw.
- Seat hold requires all success conditions to remain true for `0.25 s`.

## Controller Firewall

`ControllerObservation` contains simulation time, safe stage state, compliance state, touch readings, local wrist wrench, actuator forces, connector-side contact count, estimated robot-side insertion progress, and finite-state status. It contains no true perturbation, socket pose, socket frame sensor values, evaluator-local error, evaluator success flag, seed lookup, or raw sensordata.

## State Machine

`BlindTactileController` uses:

`APPROACH -> PRELOAD -> SEARCH -> TRANSLATION_ALIGN -> ROTATION_ALIGN -> INSERT -> SEAT_VERIFY -> JAM_BACKOFF`

The controller performs a 25-point Y/Z raster over `{-8, -4, 0, +4, +8} mm`, adds bounded yaw bias from the active Y hypothesis, and runs a second cycle without the first-cycle pitch bias if seating is not confirmed. This is deterministic blind structured search, not learning and not seed lookup.

## Force Policy

- Hard evaluator threshold: `120 N`.
- Controller soft force threshold: `42 N`.
- Controller soft torque threshold: `0.30 N m`.
- Final full evaluation hard-threshold violations: `0`.
- Worst recorded full-evaluation peak force: `22.11633815 N`.

## Final Phase 1B Result

- Open-loop baseline: `4/16`.
- Blind tactile controller: `13/16`.
- Paired improvement: `+9`.
- Failed tactile seeds: `112`, `115`, `116`.
- Sensor-active tactile episodes: `15/16`.
- Finite-state pass count: `32/32`.
- Deterministic replay: `PASS`.

The temporary `dev_fixture` is a Phase 1 development fixture only. It is not a dexterous hand and is not presented as the final competition embodiment.

## Phase 1C Evidence Integrity Additions

Phase 1C does not alter the normal `models/dexcharge_phase1.xml`, `configs/phase1.json`, controller behavior, perturbation envelope, or success criteria.

- Wrong-key control: `SceneVariant(wrong_key=True)` is diagnostic-only. It compiles a connector rotated 180 degrees about +X before `mj_step`; the controller receives no flag. The task result is false, final depth is `0.02739141 m`, and the negative control status is `PASS`.
- Four-direction touch calibration: each side uses a separate legal pre-step stage command and MuJoCo dynamics. PASS requires the expected touch sensor to be active, dominant, at least `1.5x` the opposite sensor, and supported by a physical contact pair for that side. Current left/right/top/bottom status is `PASS`.
- Deterministic replay: all tactile seeds `101..116` are replayed twice. The comparison includes success, failure reason, final metrics, peak force, recovery count, state-transition sequence hash, and command-stream hash. Current status is `PASS`.
- Demo narrative: seed `105` is selected because current paired evidence has baseline `FAIL` (`lateral_error_too_high`) and tactile `PASS` (`success`) under the same perturbation.
- Source integrity: validation performs a static AST/source scan for forbidden direct pose writes in Python sources. It is not a runtime teleport detector.

## Baseline Methodology

`OpenLoopBaseline` uses the same scene, actuator limits, command-rate limits, and time budget. It performs a straight nominal insertion without tactile correction. It succeeds in 4/16 randomized paired seeds and passes nominal sanity.

## Tuning Summary

Phase 1B repairs:

- Added passive axial `compliance_x` and local wrist force/torque sensing.
- Removed fixture collision so only connector/socket geometry determines insertion.
- Reduced actuator gains and force limits to stay well below the 120 N hard threshold.
- Reworked socket lead-in and final rails with rounded primitive capsules.
- Corrected deflection sign for tactile Y/Z feedback.
- Replaced discontinuous search jumps with per-axis rate limits.
- Added symmetric raster search and two-cycle pitch/yaw hypothesis search.

Detailed experiment records are in `outputs/phase1b_tuning_history.jsonl`.

## Phase 2 Hand Integration Interface

`dev_fixture` is the replacement boundary. Phase 2 should replace it with a hand palm/finger chain, convert connector pickup into a free-body manipulation task, and reuse the connector/socket sites, telemetry, evaluator metrics, force thresholds, and evidence pipeline.

## Future Latch And Tug-Test

Add a latch detent primitive near the seating stop, detect latch contact state, then command a bounded reverse-X tug. Success should require that the connector remains seated during the tug.
