# Evidence Index

| Claim | Command | Source | Output | Video |
|---|---|---|---|---|
| Model compiles and named objects exist | `bash "submissions/dexcharge/run.sh" smoke` | `models/dexcharge_phase1.xml`, `src/dexcharge/scene.py` | smoke stdout | n/a |
| Passive axial compliance exists | `bash "submissions/dexcharge/run.sh" validate` | `models/dexcharge_phase1.xml`, `tests/test_model.py` | unittest output in `outputs/phase1_validation.json` | n/a |
| Wrist wrench is MuJoCo-generated | `bash "submissions/dexcharge/run.sh" diagnose` | `models/dexcharge_phase1.xml`, `src/dexcharge/sensors.py` | `outputs/phase1b_selected_traces.jsonl` | HUD wrench values |
| Controller has no evaluator socket pose | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/controller.py`, `src/dexcharge/episode.py` | `outputs/phase1_validation.json`, `phase1_metrics.json` firewall field | n/a |
| Force-safe contact repaired | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/evaluate.py`, `src/dexcharge/sensors.py` | `outputs/phase1_metrics.json` force statistics | final metrics card |
| Roll success gate active | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/sensors.py`, `src/dexcharge/episode.py`, `configs/phase1.json`, `tests/test_model.py` | `outputs/phase1_metrics.json`, `outputs/phase1_validation.json` | HUD roll/pitch/yaw |
| Paired tactile improvement | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/evaluate.py`, `src/dexcharge/episode.py` | `outputs/phase1_comparison.csv` | final metrics card |
| Raw rollout records | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/episode.py` | `outputs/phase1_rollouts.jsonl` | n/a |
| Validator pass | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/validate.py`, `tests/` | `outputs/phase1_validation.json` | n/a |
| Root-cause diagnostics | inspect artifact | `src/dexcharge/contact_audit.py`, `src/dexcharge/diagnose.py` | `outputs/phase1b_root_cause_report.json` | n/a |
| Axis sweep coverage | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/diagnose.py` | `outputs/phase1b_sweep.csv` | n/a |
| High-force contact pairs audited | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/contact_audit.py` | `outputs/phase1b_contact_pairs.json` | n/a |
| Sensor calibration recorded | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/diagnose.py` | `outputs/phase1b_sensor_calibration.json` | n/a |
| Four-direction sensor calibration PASS | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/diagnose.py`, `tests/test_model.py` | `outputs/phase1c_sensor_calibration.json`, `outputs/phase1_validation.json` | n/a |
| Original key non-exclusive root cause | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/keying.py`, `models/dexcharge_phase1.xml` | `outputs/phase1e_key_root_cause.json` | n/a |
| Permanent anti-rotation key geometry | `bash "submissions/dexcharge/run.sh" diagnose` | `models/dexcharge_phase1.xml`, `src/dexcharge/keying.py` | `outputs/phase1e_key_geometry.json` | n/a |
| Wrong-key negative control PASS and task fails | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/scene.py`, `src/dexcharge/keying.py`, `tests/test_model.py` | `outputs/phase1c_wrong_key_negative_control.json`, `outputs/phase1e_key_selectivity.json` | n/a |
| Command capture | review checkpoint command capture | `run.sh` | `outputs/phase1b_command_matrix.json` | n/a |
| Tuning history | inspect artifact | `models/dexcharge_phase1.xml`, `configs/phase1.json`, `src/dexcharge/controller.py` | `outputs/phase1b_tuning_history.jsonl` | n/a |
| Full 16-seed deterministic replay | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/evaluate.py` | `outputs/phase1_metrics.json` deterministic replay field | n/a |
| Generated demo evidence uses authoritative paired seed 105 executions | `bash "submissions/dexcharge/run.sh" demo` | `src/dexcharge/render_demo.py`, `src/dexcharge/episode.py` | `media/phase1_demo.mp4`, `media/phase1_keyframes.png`, `outputs/phase1_demo_manifest.json`, `outputs/phase1_demo_records.json` | full video |
| Demo/video manifest validated | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/validate.py` | `outputs/phase1_validation.json` video status | full video |
| Static source audit for forbidden pose writes | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/validate.py` | `outputs/phase1_validation.json` source integrity field | n/a |
| Fixture limitation disclosed | inspect docs | `README.md`, `DESIGN.md`, `JUDGE_BRIEF.md` | docs | title and overlay text |

## Phase 2A Free-Body Grasp Checkpoint

| Claim | Command | Source | Output | Video |
|---|---|---|---|---|
| Frozen Phase 1E behavior preserved | `bash "submissions/dexcharge/run.sh" phase1-regression` | `src/dexcharge/phase1_regression.py` | `outputs/phase1_metrics.json`, stdout | n/a |
| Phase 1E source/output hashes recorded | inspect artifact | `src/dexcharge/phase1_regression.py` | `outputs/phase1e_frozen_manifest.json` | n/a |
| Hand model compiles | `bash "submissions/dexcharge/run.sh" hand-smoke` | `models/dexcharge_phase2a_hand.xml`, `src/dexcharge/hand_model.py` | smoke stdout | n/a |
| Exactly 20 finger actuators and five fingertip sensors | `bash "submissions/dexcharge/run.sh" hand-smoke` | `src/dexcharge/hand_names.py`, `src/dexcharge/hand_model.py`, `tests/test_hand_model.py` | `outputs/phase2a_grasp_metrics.json` model counts | n/a |
| Connector is a free body with no hand equality attachment | `bash "submissions/dexcharge/run.sh" phase2a-validate` | `models/dexcharge_phase2a_hand.xml`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_grasp_validation.json` | n/a |
| Phase 2A connector primitive dimensions compared with Phase 1E | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_diagnose.py`, both model XML files | `outputs/phase2a_connector_parity.json` | n/a |
| Grasp diagnostics and selected traces | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_diagnose.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_contact_audit.json`, `outputs/phase2a_selected_traces.jsonl` | n/a |
| Fingertip sensor calibration PASS | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/hand_sensors.py` | `outputs/phase2a_sensor_calibration.json` | n/a |
| 4 N tug pathway applied only after physical prerequisites | `bash "submissions/dexcharge/run.sh" grasp-nominal`; `bash "submissions/dexcharge/run.sh" grasp-pilot` | `src/dexcharge/grasp_episode.py`, `src/dexcharge/grasp_controller.py` | `outputs/phase2a_tug_results.json`, `outputs/phase2a_r2_nominal_results.json`, `outputs/phase2a_r3_pilot_metrics.json` | terminal HUD |
| Paired randomized grasp metrics | `bash "submissions/dexcharge/run.sh" grasp-evaluate` | `src/dexcharge/grasp_evaluate.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_grasp_metrics.json`, `outputs/phase2a_grasp_comparison.csv`, `outputs/phase2a_grasp_rollouts.jsonl` | final Phase 2A WIP card |
| Dataset separates observations, actions, evaluator labels, and metadata | `bash "submissions/dexcharge/run.sh" grasp-dataset` | `src/dexcharge/grasp_dataset.py` | `outputs/phase2a_dataset.npz`, `outputs/phase2a_dataset_schema.json` | n/a |
| Phase 2A-R2 no initial penetration and passive settle | `bash "submissions/dexcharge/run.sh" grasp-settle-test` | `src/dexcharge/grasp_recovery.py`, `models/dexcharge_phase2a_hand.xml` | `outputs/phase2a_r2_initial_contacts.json`, `outputs/phase2a_r2_settle_results.json` | n/a |
| Phase 2A-R2 fingertip layout and precontact clearance | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/hand_model.py` | `outputs/phase2a_r2_fingertip_layout.json`, `outputs/phase2a_r2_closure_sweep.json` | n/a |
| Five physical fingertip calibrations PASS | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/hand_sensors.py` | `outputs/phase2a_sensor_calibration.json` | n/a |
| Open palm support is non-trapping and palm-only fails | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/hand_model.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r2_palm_geometry.json` | n/a |
| Load budget and pre-lift reserve | `bash "submissions/dexcharge/run.sh" grasp-load-budget` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r2_load_budget.json`, `outputs/phase2a_r2_contact_wrench_trace.jsonl` | n/a |
| Progressive 5/15/30/55 mm lift | `bash "submissions/dexcharge/run.sh" grasp-lift-sweep` | `src/dexcharge/grasp_controller.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r2_lift_sweep.json`, `outputs/phase2a_r2_lift_traces.jsonl` | n/a |
| Nominal baseline/adaptive 3/3 and 4 N tug 6/6 | `bash "submissions/dexcharge/run.sh" grasp-nominal` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r2_nominal_metrics.json`, `outputs/phase2a_r2_nominal_results.json`, `outputs/phase2a_r2_nominal_rollouts.jsonl`, `outputs/phase2a_r2_nominal_comparison.csv` | n/a |
| R3 metric windows separate transport drift from tug drift | `bash "submissions/dexcharge/run.sh" grasp-metric-window-test` | `src/dexcharge/grasp_episode.py`, `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r3_metric_window_validation.json` | n/a |
| R3 pilot reaches target on seeds 201..208 | `bash "submissions/dexcharge/run.sh" grasp-pilot` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r3_pilot_metrics.json`, `outputs/phase2a_r3_pilot_results.json`, `outputs/phase2a_r3_pilot_rollouts.jsonl`, `outputs/phase2a_r3_pilot_comparison.csv` | final Phase 2A-R3 card |
| R3 pilot forensic audit and failure matrix | `bash "submissions/dexcharge/run.sh" grasp-pilot` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r3_pilot_audit.json`, `outputs/phase2a_r3_pilot_traces.jsonl`, `outputs/phase2a_r3_failure_matrix.csv`, `outputs/phase2a_r3_failed_seed_traces.jsonl` | n/a |
| Nonzero adaptive tactile finger offsets observed | `bash "submissions/dexcharge/run.sh" grasp-pilot` | `src/dexcharge/grasp_controller.py` | `outputs/phase2a_r3_touch_controller_map.json`, `outputs/phase2a_r3_digit_offset_traces.jsonl`, `outputs/phase2a_r3_tactile_response_map.json` | adaptive segment HUD |
| Transport verification and recovery evidence | `bash "submissions/dexcharge/run.sh" grasp-pilot` | `src/dexcharge/grasp_controller.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r3_transport_recovery.jsonl`, `outputs/phase2a_r3_pilot_metrics.json` | adaptive segment HUD |
| Joint semantics are disclosed as prismatic | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/hand_model.py`, `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r2_joint_semantics.json` | n/a |
| Touch/actual-force mapping is per digit | `bash "submissions/dexcharge/run.sh" grasp-diagnose` | `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r2_touch_force_map.json` | n/a |
| R4 fairness contract removes asymmetric fixed advantages | `bash "submissions/dexcharge/run.sh" grasp-full` | `configs/phase2a_grasp.json`, `src/dexcharge/grasp_controller.py`, `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r4_fairness_contract.json` | n/a |
| R4 calibrated evaluator touch thresholds replace global 0.004 N success threshold | `bash "submissions/dexcharge/run.sh" grasp-full` | `configs/phase2a_grasp.json`, `src/dexcharge/grasp_episode.py`, `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r4_contact_thresholds.json` | n/a |
| R4 seed 205 adaptive recovery | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_controller.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_r4_seed205_diagnosis.json`, `outputs/phase2a_r4_transport_recovery.jsonl` | adaptive segment |
| R4 full 16-seed baseline/adaptive comparison | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_recovery.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_full_rollouts.jsonl`, `outputs/phase2a_full_comparison.csv`, `outputs/phase2a_full_metrics.json` | final card |
| R4 no-tactile ablation comparison | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_controller.py`, `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_full_ablation_comparison.csv`, `outputs/phase2a_full_metrics.json` | ablation segment |
| R4 one contiguous 4 N tug block | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_episode.py` | `outputs/phase2a_full_rollouts.jsonl`, `outputs/phase2a_full_metrics.json` continuous tug fields | adaptive terminal HUD |
| R4 deterministic replay all controllers/seeds | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_full_determinism.json` | n/a |
| R4 raw JSONL/CSV/metrics cross-file audit | `bash "submissions/dexcharge/run.sh" grasp-full` | `src/dexcharge/grasp_recovery.py` | `outputs/phase2a_r4_cross_file_audit.json` | n/a |
| Phase 2A-R4 validator enforces full gate | `bash "submissions/dexcharge/run.sh" phase2a-validate` | `src/dexcharge/phase2a_validate.py`, `tests/` | `outputs/phase2a_grasp_validation.json` | n/a |
| Authoritative R4 demo uses baseline-fail/ablation-fail/adaptive-pass seed 201 | `bash "submissions/dexcharge/run.sh" grasp-demo` | `src/dexcharge/render_grasp_demo.py`, `src/dexcharge/grasp_episode.py` | `outputs/phase2a_demo_manifest.json`, `outputs/phase2a_demo_records.json`, `media/phase2a_grasp_demo.mp4`, `media/phase2a_grasp_keyframes.png` | full video |

## Phase 2B-A Hand-Held Insertion Bridge Checkpoint

| Claim | Command | Source | Output | Video |
|---|---|---|---|---|
| Phase 1E and Phase 2A-R4 source hashes frozen | `bash "submissions/dexcharge/run.sh" phase2b-validate` | `src/dexcharge/phase2b_validate.py` | `outputs/phase2a_r4_frozen_manifest.json`, `outputs/phase2b_validation.json` | n/a |
| Phase 2A holdout characterization passes | `bash "submissions/dexcharge/run.sh" phase2a-holdout` | `src/dexcharge/phase2a_holdout.py` | `outputs/phase2a_r4_holdout_rollouts.jsonl`, `outputs/phase2a_r4_holdout_metrics.json`, `outputs/phase2a_r4_seed215_margin_stress.json` | n/a |
| Legacy `grasp-evaluate` delegates to canonical full evaluator | `bash "submissions/dexcharge/run.sh" grasp-evaluate` | `run.sh` | stdout deprecation notice and `outputs/phase2a_full_metrics.json` | n/a |
| Complete Phase 1E socket parity in bridge model | `bash "submissions/dexcharge/run.sh" phase2b-parity` | `models/dexcharge_phase2b_bridge.xml`, `src/dexcharge/bridge_model.py` | `outputs/phase2b_model_parity.json` | n/a |
| Connector remains free and no hand equality exists | `bash "submissions/dexcharge/run.sh" phase2b-parity` | `models/dexcharge_phase2b_bridge.xml`, `tests/test_bridge_model.py` | `outputs/phase2b_model_parity.json` | n/a |
| Four nose touch sensors exist | `bash "submissions/dexcharge/run.sh" phase2b-smoke` | `models/dexcharge_phase2b_bridge.xml`, `src/dexcharge/bridge_sensors.py` | `outputs/phase2b_smoke.json` | n/a |
| Bridge observation firewall | `bash "submissions/dexcharge/run.sh" phase2b-validate` | `src/dexcharge/bridge_controller.py`, `src/dexcharge/phase2b_validate.py`, `tests/test_bridge_firewall.py` | `outputs/phase2b_validation.json` | n/a |
| A1 root-cause report for scaffold defects and current blocker | `bash "submissions/dexcharge/run.sh" phase2b-handoff-diagnose` | `src/dexcharge/bridge_diagnose.py`, `src/dexcharge/bridge_episode.py` | `outputs/phase2b_a1_root_cause.json` | n/a |
| Frozen Phase 2A grasp controller is composed into bridge handoff | `bash "submissions/dexcharge/run.sh" phase2b-acquire` | `src/dexcharge/bridge_grasp_adapter.py`, `src/dexcharge/bridge_episode.py` | `outputs/phase2b_a1_grasp_handoff.json`, `outputs/phase2b_a1_grasp_handoff_traces.jsonl` | n/a |
| A1 reachability remains blocked before preinsert | `bash "submissions/dexcharge/run.sh" phase2b-handoff-diagnose` | `src/dexcharge/bridge_diagnose.py`, `configs/phase2b_bridge.json` | `outputs/phase2b_a1_reachability.json` | n/a |
| A1 nose sensor diagnostics deferred after nominal gate failure | `bash "submissions/dexcharge/run.sh" phase2b-handoff-diagnose` | `src/dexcharge/bridge_sensors.py`, `src/dexcharge/bridge_diagnose.py` | `outputs/phase2b_a1_nose_sensor_calibration.json` | n/a |
| Nominal bridge result is an honest WIP failure | `bash "submissions/dexcharge/run.sh" phase2b-nominal` | `src/dexcharge/bridge_episode.py`, `src/dexcharge/bridge_evaluate.py` | `outputs/phase2b_nominal_rollouts.jsonl`, `outputs/phase2b_nominal_comparison.csv`, `outputs/phase2b_nominal_metrics.json` | n/a |
| A1 nominal raw/CSV/metrics cross-file audit | `bash "submissions/dexcharge/run.sh" phase2b-nominal` | `src/dexcharge/bridge_evaluate.py` | `outputs/phase2b_a1_nominal_rollouts.jsonl`, `outputs/phase2b_a1_nominal_comparison.csv`, `outputs/phase2b_a1_nominal_metrics.json`, `outputs/phase2b_a1_nominal_cross_file_audit.json` | n/a |
| Pilot skipped after nominal gate failure | `bash "submissions/dexcharge/run.sh" phase2b-pilot` | `src/dexcharge/bridge_evaluate.py` | `outputs/phase2b_pilot_metrics.json` | n/a |
| No success-claim bridge video generated | `bash "submissions/dexcharge/run.sh" phase2b-demo` | `src/dexcharge/render_bridge_demo.py` | `outputs/phase2b_demo_manifest.json`, `outputs/phase2b_demo_records.json` | not run |
