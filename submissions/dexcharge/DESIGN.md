# DexCharge Phase 1E and Phase 2A Design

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
- The asymmetric key rail is a primitive collision geom on the connector. Phase 1E replaces the ineffective lower wrong-key block with the permanent normal-socket `socket_anti_rotation_rib`.
- `connector_key_rail` half-size is X `0.014 m`, Y `0.0016 m`, Z `0.0026 m`.
- `socket_anti_rotation_rib` is socket-local at X `0.000 m`, Y `-0.0070 m`, Z `-0.0118 m`, half-size X `0.0060 m`, Y `0.0013 m`, Z `0.0011 m`.
- Correct key-path clearance is `8.9 mm`; inverted-key geometric interference is `0.7 mm`.
- The pre-Phase-1E block left about `1.7 mm` Z clearance to the inverted key rail, so the original key was non-exclusive.

## Collision Architecture

Only connector and socket primitives carry meaningful insertion contacts. Visual marks and the temporary fixture body are non-colliding. No equality weld joins connector and socket. Collision pairs are audited in `outputs/phase1b_contact_pairs.json`; no pair is disabled solely to improve score.

## Sensor Architecture

The model includes four named touch sensors, compliance joint position/velocity sensors including X, stage joint position/velocity sensors, actuator force sensors, and local wrist `force`/`torque` sensors at `wrist_wrench_site`. MuJoCo reports the wrist wrench in the local sensor-site frame. Evaluator-only socket frame sensors are not included in controller observations.

## Metric Equations

The evaluator derives task metrics from relative connector/socket frames:

- `p_rel = R_socket^T * (p_connector_tip - p_socket_entrance)` for insertion depth.
- Insertion depth is `p_rel.x`.
- Lateral error is `sqrt(p_socket_frame_rel.y^2 + p_socket_frame_rel.z^2)`.
- Orientation error is from `R_socket^T * R_connector`, decomposed with the model's XYZ convention and reported as socket-local roll, pitch, and yaw.
- Success requires `abs(roll_error_deg) <= 2.5`, `abs(pitch_error_deg) <= 2.5`, and `abs(yaw_error_deg) <= 2.5`.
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

## Final Phase 1E Result

- Open-loop baseline: `4/16`.
- Blind tactile controller: `13/16`.
- Paired improvement: `+9`.
- Failed tactile seeds: `112`, `115`, `116`.
- Sensor-active tactile episodes: `15/16`.
- Finite-state pass count: `32/32`.
- Deterministic replay: `PASS`.

The temporary `dev_fixture` is a Phase 1 development fixture only. It is not a dexterous hand and is not presented as the final competition embodiment.

## Phase 1E Functional Keying And Evidence Linkage

Phase 1E intentionally alters the normal primitive geometry and evaluator while preserving the perturbation envelope, existing depth/lateral/pitch/yaw/hold/force thresholds, and controller behavior.

- Wrong-key control: `SceneVariant(wrong_key=True)` compiles the same model with only the connector body rotated 180 degrees about +X before `mj_step`; the controller receives no flag. Normal and wrong-key variants have identical model counts, ordered geom names, and geom-name hashes.
- Physical wrong-key rejection: wrong-key nominal success is `0/3`, max wrong-key depth is `0.03038232 m`, and blocking contact is `connector_key_rail :: socket_anti_rotation_rib`.
- Semantic wrong-key rejection: `roll_error_deg` is approximately +/-180 degrees for the wrong-key cases and is now part of the success gate.
- Four-direction touch calibration: each side uses a separate legal pre-step stage command and MuJoCo dynamics. PASS requires the expected touch sensor to be active, dominant, at least `1.5x` the opposite sensor, and supported by a physical contact pair for that side. Current left/right/top/bottom status is `PASS`.
- Calibration scope: directional calibration is diagnostic-only. Touch outputs can aggregate normal force across multiple contacts, so calibration forces are not used as normal operating-force evidence.
- Deterministic replay: all tactile seeds `101..116` are replayed twice. The comparison includes success, failure reason, final metrics, peak force, recovery count, state-transition sequence hash, and command-stream hash. Current status is `PASS`.
- Demo narrative: seed `105` is selected because current paired evidence has baseline `FAIL` (`lateral_error_too_high`) and tactile `PASS` (`success`) under the same perturbation. The frames and terminal metrics are captured by a read-only observer attached to the same authoritative `run_episode` executions that produce `outputs/phase1_demo_records.json`.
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

## Phase 2A Free-Body Grasp Architecture

Phase 2A is isolated from the Phase 1E fixture insertion path. It uses:

- `models/dexcharge_phase2a_hand.xml`
- `configs/phase2a_grasp.json`
- `src/dexcharge/hand_*`
- `src/dexcharge/grasp_*`
- `src/dexcharge/render_grasp_demo.py`
- `src/dexcharge/phase2a_validate.py`

The Phase 1 figure `8.9 mm` means **correct-orientation clearance to the anti-rotation rib**. It is not a general key-path clearance.

The hand is a procedural MuJoCo primitive model with a palm, thumb, index, middle, ring, and little finger. It has exactly 20 independently actuated prismatic finger joints. The joint names use MCP/PIP/DIP labels for controller organization, but the current R2 robot must be described honestly as a **20-DOF five-digit prismatic tactile hand prototype**, not as an anatomically articulated hinge hand. The palm is mounted after a six-axis commanded stage and passive X/Y/Z/roll/pitch/yaw wrist compliance. The connector is not a child of this chain; it has a `connector_free` free joint.

The Phase 2A connector reuses the Phase 1E connector shoulder, body, nose, and key half-size dimensions in primitive geometry. It adds a shallow-ribbed rounded handle for grasping. `outputs/phase2a_connector_parity.json` records the Phase 1E/Phase 2A primitive half-size comparison and notes the frame-offset difference introduced by the handle/free-body layout.

## Phase 2A Sensors And Firewall

Phase 2A sensors include five fingertip touch sensors, optional palm touch, all 20 finger joint positions and velocities, 20 finger actuator-force sensors, stage state, passive compliance state, local wrist force/torque, palm frame pose, and evaluator-only connector/cradle/socket frame sensors.

`GraspObservation` is immutable and includes only simulation time, nominal stage targets, stage/compliance state, finger qpos/qvel, fingertip touch, palm touch, finger actuator force, wrist wrench, controller state/history, and contact-persistence counters. It excludes connector world pose/quaternion, hidden mass/friction/randomization, evaluator drift, evaluator success, raw sensordata, `MjModel`, and `MjData`.

The dataset separates controller observations/actions from evaluator labels and metadata. Connector mass/friction and success/lift/drift labels are stored outside the observation array.

## Phase 2A-R2 Load-Bearing Nominal Result

R2 changes the free-body grasp from the earlier non-lifting R1 state to a nominal load-bearing grasp:

- The cradle now begins with zero measured connector penetration and supports the connector through passive settle without floor contact.
- Non-thumb fingertip stations are separated by 12 mm, with zero touch-site overlap and precontact clearance 0.989..0.989 mm.
- Fingertip task contacts are intended on `connector_handle` or handle ribs, not the shoulder/nose/key rail.
- A flat open `palm_grip_pad` is added under the handle. It has no side walls, hooks, loops, undercuts, equality, weld, tendon, hidden joint, or magnetic support.
- `touch_palm` and `mj_contactForce` palm/connector pairs measure palm load transfer separately from fingertip touch.
- `LOAD_VERIFY` and `MICRO_LIFT` states precede lift, transport, and tug. Tug is applied only after physical lift, cradle clearance, four-finger contact, and transport prerequisites are met.
- Progressive lift is gated at 5, 15, 30, and 55 mm before transport.

Measured R2 nominal evidence:

- Object weight: 3.5316 N.
- Pre-lift total pad normal force: 1.72408 N.
- Pre-lift palm support force: 4.258622 N.
- Vertical load reserve: 2.084598.
- Combined tug load reserve: 1.681815.
- Micro-lift stages 5/15/30/55 mm: PASS.
- Nominal baseline: 3/3.
- Nominal adaptive: 3/3.
- Nominal tug successes: 6/6.
- Nominal max actual pad force: 1.102486 N.
- Nominal max total actual pad force: 2.231131 N.
- Premature tug requests: 0.
- Nominal deterministic replay: PASS.

## Phase 2A-R3 Tactile Centering And Pilot Gate

R3 keeps the R2 free connector, open palm support, cradle, force thresholds, and success thresholds, then repairs the randomized pilot failure modes:

- Transport and tug metrics use separate time windows. A stable connector-to-palm grasp reference is captured after the full 55 mm lift and 0.20 s hold. Transport drift is measured from TRANSPORT entry until before tug arming. Tug-induced drift is measured from a pre-tug reference and is not compared against the 8 mm transport-only gate.
- `TRANSPORT_VERIFY` now sits between `TRANSPORT` and `TUG_TEST`. The controller holds the transport target until stage motion is stable, four fingers including thumb remain active, palm contact is active, and wrist signals are stable. The evaluator arms the tug only after physical prerequisites remain valid for two control ticks.
- `adaptive_balance_increment` is nonzero (`0.00008 m` per control tick). Per-digit touch bands are derived from `outputs/phase2a_r2_touch_force_map.json` rather than the earlier oversized bands.
- The adaptive controller performs bounded tactile acquisition and pose normalization while the connector remains cradle-supported. It uses five touch signals, palm touch, wrist wrench, stage/compliance state, contact persistence, and command history; it still receives no connector pose, randomization values, evaluator drift, evaluator success, or seed lookup.
- During lift and transport, the controller holds the selected grasp target and permits only bounded slip-recovery corrections. Transport is split into 25/50/75/100 mm segments with verification holds.
- The open-loop baseline remains fixed and non-tactile. It receives the corrected metric windows and common physical phase ordering but no tactile pose normalization or adaptive slip recovery.

Measured R3 pilot evidence over seeds 201..208:

- Baseline: 6/8.
- Adaptive: 7/8.
- Adaptive-only wins: 2.
- Baseline-only wins: 1.
- Failed adaptive seed: 205.
- Adaptive drops: 0.
- Hard force violations: 0.
- Premature tug requests: 0.
- Maximum successful adaptive transport drift: 0.00207967 m.
- Maximum successful adaptive transport orientation drift: 6.02189781 degrees.
- Maximum successful adaptive tug-induced drift: 0.00604793 m.
- Seed 206 recovery: PASS.
- Pilot deterministic replay: PASS.
- Raw JSONL/CSV/metrics agreement: PASS.

The authoritative Phase 2A demo uses seed 204 because the baseline fails and the adaptive controller succeeds under the same hidden randomization. The displayed terminal outcomes and metrics come from telemetry-enabled executions and are checked against the current pilot source records.

## Phase 2A-R4 Fair Full Randomized Validation

R4 keeps the R2/R3 free connector, open palm support, cradle, randomization envelope, force gates, and success thresholds. It does not convert the hand to hinges; the robot remains a **20-DOF five-digit prismatic tactile hand prototype**.

Fair comparison contract:

- `OpenLoopGraspBaseline`, `AdaptiveNoTactileAblation`, and `AdaptiveTactileGraspController` share the same stage home pose, pregrasp pose, lift targets, transport endpoint, handoff endpoint, rate limits, episode time budget, and tug arming rules.
- `adaptive_transport_overshoot_m`, `baseline_transport_wrist_min_n`, and fixed `adaptive_power_squeeze_m` are removed.
- The no-tactile ablation shares the adaptive scene and common trajectory but disables per-digit tactile offsets, station adjustment, tactile stage bias, and transport recovery.
- Adaptive-only differences are bounded actions derived from allowed touch, palm, wrist, stage/compliance, and command-history observations.

Evaluator contact activation now uses calibrated per-digit thresholds from `evaluator_touch_activation_n` plus a calibrated palm threshold. These thresholds are above noise and below each digit's load-bearing controller band. The task gate no longer uses the old global `0.004 N` touch threshold.

The evaluator tug state is explicit:

`DISARMED -> ARMING -> ACTIVE -> COMPLETE/FAILED`

A successful rollout must contain exactly one contiguous 4 N tug block with 150 samples at `dt=0.002 s`. `data.xfrc_applied` is nonzero only during that active block.

Measured R4 full evidence over seeds `201..216`:

- Fair baseline: `13/16`.
- No-tactile ablation: `11/16`.
- Adaptive tactile: `16/16`.
- Adaptive-only wins over baseline: `3`.
- Baseline-only wins: `0`.
- Adaptive-only wins over ablation: `5`.
- Ablation-only wins: `0`.
- Adaptive drops: `0`.
- Adaptive hard-force violations: `0`.
- Adaptive premature tug requests: `0`.
- Adaptive tug successes: `16/16`.
- Failed adaptive seeds: none.
- Seed 205 recovery: `PASS`.
- Max successful adaptive transport drift: `0.0022535 m`.
- Max successful adaptive transport orientation drift: `7.40130367 deg`.
- Max successful adaptive tug-induced drift: `0.00995916 m`.
- Full deterministic replay: `PASS`.
- Cross-file JSONL/CSV/metrics audit: `PASS`.
- Phase 2A-R4 validator: `PASS`.

The authoritative Phase 2A demo uses seed `201` because fair baseline and no-tactile ablation fail while the adaptive tactile controller succeeds under the same hidden randomization. The displayed terminal outcomes and metrics come from telemetry-enabled authoritative executions and are checked against `outputs/phase2a_full_rollouts.jsonl`.

Connector insertion with the hand remains Phase 2B work.

## Phase 2B-A2/A4 Bridge Design Status

Phase 2B-A2 is additive. It uses `models/dexcharge_phase2b_bridge.xml`, `configs/phase2b_bridge.json`, and `src/dexcharge/bridge_*` modules. Frozen Phase 1E and Phase 2A-R4 source files are not edited.

The combined model starts from the Phase 2A-R4 free connector, five-digit prismatic tactile hand prototype, open palm support, cradle, six-axis stage, and passive wrist. It adds the complete Phase 1E keyed socket architecture:

- `socket_left_leadin`
- `socket_right_leadin`
- `socket_top_leadin`
- `socket_bottom_leadin`
- `socket_left_wall`
- `socket_right_wall`
- `socket_top_wall_left`
- `socket_top_wall_key_channel`
- `socket_bottom_wall`
- `socket_anti_rotation_rib`
- `socket_seating_stop_top`
- `socket_seating_stop_bottom`
- `socket_frame`
- `socket_entrance`
- `socket_seat`

Connector geometry parity is checked under one rigid frame offset of 3 mm in X, introduced by the Phase 2A handle frame. The connector remains a free body and there are no connector-hand equality constraints.

The bridge controller composes the frozen Phase 2A adaptive grasp controller through `bridge_grasp_adapter.py`. It runs the real Phase 2A pickup and lift sequence to a stable HOLD, then latches the final 26-actuator command vector and hands the 20 finger commands to the bridge controller. The measured handoff gate is 6/6 grasp acquisitions, 6/6 handoffs, and 6/6 nonzero finger-command handoffs.

The bridge controller is organized around the intended supervisors:

- `GripSupervisor`: sustain four fingers including thumb, monitor palm contact, and recover bounded grip loss.
- `InsertionSupervisor`: use nose touch, wrist wrench, compliance, and stage state for guarded contact and blind alignment.

The current implementation exposes a firewall-safe `BridgeObservation` with no connector pose, socket pose, hidden perturbation, evaluator error, evaluator success, raw sensordata, or seed lookup. The original timer-only scaffold and zeroed 26-actuator initialization are removed. Pickup perturbations are routed through the legal free-joint initializer. Socket perturbations are applied by compiling a transformed `socket_root` model variant before `MjData` creation; body, geom, and sensor name lists remain unchanged.

The A2 load-bearing handoff repair removes blind uniform preload. `BridgeGripSupervisor` starts from the exact Phase 2A handoff finger targets, preserves digit/station offsets from the handoff snapshot, and uses calibrated per-digit touch bands, palm touch, wrist load, finger state, actuator force, stage/compliance state, and command history. It applies bounded per-digit corrections and clamps each digit to at most 2.5 mm additional correction from handoff.

Measured A2 bridge gate:

- Stationary handoff hold: 6/6.
- 5 mm micro-transit: 6/6.
- Segmented preinsert sweep: 6/6.
- Measured preinsert tip gap: 15.30679..16.91933 mm.
- Nominal open-loop insertion: 3/3.
- Nominal tactile insertion: 3/3.
- Post-handoff cradle recontacts: 0.
- Minimum active fingers during insertion: 5.
- Minimum seated hold: 0.454 s.
- Worst successful connector/socket force: 1.62629506 N.
- Nose sensor calibration: left/right/top/bottom all PASS.
- Deterministic replay and cross-file audit: PASS.
- A4 pilot seeds 301..308: open-loop 3/8 and tactile 7/8.
- A4 tactile-only wins: 4; baseline-only wins: 0.
- A4 pilot drops, grip-force violations, and insertion-force violations: 0.
- A4 exact perturbation deterministic replay and raw/CSV/metrics cross-file audit: PASS.
- A4 replaces the old absolute wrist-force contact trigger with a preinsert wrench/compliance baseline. Contact localization uses persistent evidence from nose touch, delta wrist force, delta wrist torque, and compliance-X change.
- A4 removes the fixed positive-pitch orientation bias. The tactile controller now executes bounded stage hypotheses for translation, rotation, and sensor-gated axial insertion, and `JAM_BACKOFF` is physically exercised.
- The common nominal seat target is shared by open-loop and tactile controllers. It preserves nominal 3/3 + 3/3 and pilot 7/8, but its nominal true-depth margin remains small at about 33.20 mm rather than the requested 35-36 mm calibration target.
- A4 axis sweep status is 9/17. Failing diagnostics are dominated by endpoint/corner yaw, depth, and controller-completion cases.
- False-complete cleanup is not finished: 6 pilot rows still end in `COMPLETE` with zero true seated hold; the validator rejects them.
- Success video: not generated because A4 score readiness remains NO-GO.

Next engineering work is to eliminate false-complete states, improve endpoint/corner sweep recovery, and only then rerun the same seeds 301..308. Holdout seeds 309..324 remain untouched.

## Phase 2B-A5 Terminal And Search Hardening

A5 replaces the overloaded `COMPLETE` terminal with explicit terminal semantics:

- `ATTEMPT_FINISHED`: the controller has stopped issuing the planned command sequence but makes no seating claim.
- `SEAT_CONFIRMED`: the tactile controller claims continuous controller-side seating evidence.
- evaluator success: independently computed from true connector/socket depth, lateral error, roll/pitch/yaw, seated hold, grip validity, and force gates.

The measured pilot now has zero false controller seat claims. Failed seed 307 no longer receives a tactile seat claim; it fails as an unresolved controller/evaluator case.

The release hardening is still a NO-GO. The common seat target is shared by open-loop and tactile controllers, but the measured nominal depth remains below the requested 35-36.5 mm calibration window. The current tactile alignment path still contains the legacy coupled candidate offset search rather than genuine axis-separated negative/baseline/positive probes. The 17-case axis sweep remains 9/17, so endpoint and corner recovery is not score-ready.
