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
