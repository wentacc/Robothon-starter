# Evidence Index

| Claim | Command | Source | Output | Video |
|---|---|---|---|---|
| Model compiles and named objects exist | `bash "submissions/dexcharge/run.sh" smoke` | `models/dexcharge_phase1.xml`, `src/dexcharge/scene.py` | smoke stdout | n/a |
| Passive axial compliance exists | `bash "submissions/dexcharge/run.sh" validate` | `models/dexcharge_phase1.xml`, `tests/test_model.py` | unittest output in `outputs/phase1_validation.json` | n/a |
| Wrist wrench is MuJoCo-generated | `bash "submissions/dexcharge/run.sh" diagnose` | `models/dexcharge_phase1.xml`, `src/dexcharge/sensors.py` | `outputs/phase1b_selected_traces.jsonl` | HUD wrench values |
| Controller has no evaluator socket pose | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/controller.py`, `src/dexcharge/episode.py` | `outputs/phase1_validation.json`, `phase1_metrics.json` firewall field | n/a |
| Force-safe contact repaired | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/evaluate.py`, `src/dexcharge/sensors.py` | `outputs/phase1_metrics.json` force statistics | final metrics card |
| Paired tactile improvement | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/evaluate.py`, `src/dexcharge/episode.py` | `outputs/phase1_comparison.csv` | final metrics card |
| Raw rollout records | `bash "submissions/dexcharge/run.sh" evaluate` | `src/dexcharge/episode.py` | `outputs/phase1_rollouts.jsonl` | n/a |
| Validator pass | `bash "submissions/dexcharge/run.sh" validate` | `src/dexcharge/validate.py`, `tests/` | `outputs/phase1_validation.json` | n/a |
| Root-cause diagnostics | inspect artifact | `src/dexcharge/contact_audit.py`, `src/dexcharge/diagnose.py` | `outputs/phase1b_root_cause_report.json` | n/a |
| Axis sweep coverage | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/diagnose.py` | `outputs/phase1b_sweep.csv` | n/a |
| High-force contact pairs audited | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/contact_audit.py` | `outputs/phase1b_contact_pairs.json` | n/a |
| Sensor calibration recorded | `bash "submissions/dexcharge/run.sh" diagnose` | `src/dexcharge/diagnose.py` | `outputs/phase1b_sensor_calibration.json` | n/a |
| Command capture | review checkpoint command capture | `run.sh` | `outputs/phase1b_command_matrix.json` | n/a |
| Tuning history | inspect artifact | `models/dexcharge_phase1.xml`, `configs/phase1.json`, `src/dexcharge/controller.py` | `outputs/phase1b_tuning_history.jsonl` | n/a |
| Generated demo evidence | `bash "submissions/dexcharge/run.sh" demo` | `src/dexcharge/render_demo.py` | `media/phase1_demo.mp4`, `media/phase1_keyframes.png` | full video |
| Fixture limitation disclosed | inspect docs | `README.md`, `DESIGN.md`, `JUDGE_BRIEF.md` | docs | title and overlay text |
