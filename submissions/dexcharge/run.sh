#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="$SCRIPT_DIR/.venv/bin/python"

cmd="${1:-help}"

case "$cmd" in
  setup)
    uv sync
    ;;
  smoke)
    "$PY" - <<'PY'
import json
from dexcharge.config import load_config
from dexcharge.episode import run_episode
from dexcharge.scene import load_model, model_counts, validate_required_objects

cfg = load_config()
model = load_model()
missing = validate_required_objects(model)
baseline = run_episode(seed=101, controller_name="baseline", config=cfg, record_telemetry=False)
tactile = run_episode(seed=101, controller_name="tactile", config=cfg, record_telemetry=False)
summary = {
    "model_counts": model_counts(model),
    "missing_required_objects": missing,
    "baseline_finite": baseline["finite_state"],
    "tactile_finite": tactile["finite_state"],
    "baseline_success": baseline["success"],
    "tactile_success": tactile["success"],
    "tactile_failure_reason": tactile["failure_reason"],
}
print(json.dumps(summary, indent=2, sort_keys=True))
raise SystemExit(0 if not missing and baseline["finite_state"] and tactile["finite_state"] else 1)
PY
    ;;
  evaluate)
    "$PY" -m dexcharge.evaluate --mode "${DEXCHARGE_EVAL_MODE:-full}"
    ;;
  diagnose)
    "$PY" -m dexcharge.diagnose
    ;;
  demo)
    "$PY" -m dexcharge.render_demo
    ;;
  validate)
    "$PY" -m dexcharge.validate
    ;;
  phase1-regression)
    "$PY" -m dexcharge.phase1_regression
    ;;
  grasp-settle-test)
    "$PY" -m dexcharge.grasp_recovery settle
    ;;
  hand-smoke)
    "$PY" - <<'PY'
import json
import mujoco
from dexcharge.hand_model import load_hand_model, model_counts, validate_hand_objects
from dexcharge.grasp_episode import initialize_episode_state, load_hand_config, nominal_randomization
from dexcharge.hand_sensors import finite_state

cfg = load_hand_config()
model = load_hand_model()
data = mujoco.MjData(model)
initialize_episode_state(model, data, cfg, nominal_randomization(0))
finite = True
for _ in range(5000):
    mujoco.mj_step(model, data)
    finite = finite and finite_state(data)
summary = {
    "model_counts": model_counts(model),
    "missing_required_objects": validate_hand_objects(model),
    "finite_5000_step_smoke": finite,
}
print(json.dumps(summary, indent=2, sort_keys=True))
raise SystemExit(0 if finite and not summary["missing_required_objects"] else 1)
PY
    ;;
  grasp-diagnose)
    "$PY" -m dexcharge.grasp_recovery diagnose
    ;;
  grasp-load-budget)
    "$PY" -m dexcharge.grasp_recovery load-budget
    ;;
  grasp-lift-sweep)
    "$PY" -m dexcharge.grasp_recovery lift-sweep
    ;;
  grasp-metric-window-test)
    "$PY" -m dexcharge.grasp_recovery metric-window-test
    ;;
  grasp-nominal)
    "$PY" -m dexcharge.grasp_recovery nominal
    ;;
  grasp-pilot)
    "$PY" -m dexcharge.grasp_recovery pilot
    ;;
  grasp-full)
    "$PY" -m dexcharge.grasp_recovery full
    ;;
  grasp-evaluate)
    echo "DEPRECATED: grasp-evaluate is legacy. Delegating to canonical grasp-full evidence."
    bash "$SCRIPT_DIR/run.sh" grasp-full
    ;;
  phase2a-holdout)
    "$PY" -m dexcharge.phase2a_holdout
    ;;
  phase2b-smoke)
    "$PY" -m dexcharge.bridge_evaluate smoke
    ;;
  phase2b-parity)
    "$PY" -m dexcharge.bridge_model
    ;;
  phase2b-diagnose)
    "$PY" -m dexcharge.bridge_diagnose
    ;;
  phase2b-handoff-diagnose)
    "$PY" -m dexcharge.bridge_diagnose root-cause
    "$PY" -m dexcharge.bridge_diagnose perturbation
    "$PY" -m dexcharge.bridge_diagnose a2-reachability
    "$PY" -m dexcharge.bridge_diagnose nose || true
    ;;
  phase2b-handoff-hold)
    "$PY" -m dexcharge.bridge_diagnose handoff-hold
    ;;
  phase2b-preinsert-sweep)
    "$PY" -m dexcharge.bridge_diagnose preinsert-sweep
    ;;
  phase2b-acquire)
    "$PY" -m dexcharge.bridge_diagnose acquire
    ;;
  phase2b-nominal)
    "$PY" -m dexcharge.bridge_evaluate nominal
    ;;
  phase2b-pilot)
    "$PY" -m dexcharge.bridge_evaluate pilot
    ;;
  phase2b-tactile-map)
    "$PY" -m dexcharge.bridge_diagnose a3-thresholds
    "$PY" -m dexcharge.bridge_diagnose tactile-map
    "$PY" -m dexcharge.bridge_diagnose a3-integrity
    ;;
  phase2b-contact-calibrate)
    "$PY" -m dexcharge.bridge_diagnose a5-contact-calibrate
    ;;
  phase2b-axis-sweep)
    "$PY" -m dexcharge.bridge_diagnose a5-axis-sweep
    ;;
  phase2b-demo)
    "$PY" -m dexcharge.render_bridge_demo
    ;;
  phase2b-validate)
    "$PY" -m dexcharge.bridge_diagnose a5-score || true
    "$PY" -m dexcharge.phase2b_validate
    ;;
  phase2b-all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" phase1-regression
    bash "$SCRIPT_DIR/run.sh" grasp-full
    bash "$SCRIPT_DIR/run.sh" grasp-demo
    bash "$SCRIPT_DIR/run.sh" phase2a-validate
    bash "$SCRIPT_DIR/run.sh" phase2a-holdout
    bash "$SCRIPT_DIR/run.sh" phase2b-smoke
    bash "$SCRIPT_DIR/run.sh" phase2b-parity
    bash "$SCRIPT_DIR/run.sh" phase2b-diagnose
    bash "$SCRIPT_DIR/run.sh" phase2b-handoff-hold
    bash "$SCRIPT_DIR/run.sh" phase2b-preinsert-sweep
    bash "$SCRIPT_DIR/run.sh" phase2b-nominal || true
    bash "$SCRIPT_DIR/run.sh" phase2b-tactile-map
    bash "$SCRIPT_DIR/run.sh" phase2b-contact-calibrate
    bash "$SCRIPT_DIR/run.sh" phase2b-axis-sweep
    bash "$SCRIPT_DIR/run.sh" phase2b-pilot || true
    bash "$SCRIPT_DIR/run.sh" phase2b-demo
    bash "$SCRIPT_DIR/run.sh" phase2b-validate
    ;;
  grasp-dataset)
    "$PY" -m dexcharge.grasp_dataset
    ;;
  grasp-demo)
    "$PY" -m dexcharge.render_grasp_demo
    ;;
  phase2a-validate)
    "$PY" -m dexcharge.phase2a_validate
    ;;
  phase2a-all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" phase1-regression
    bash "$SCRIPT_DIR/run.sh" hand-smoke
    bash "$SCRIPT_DIR/run.sh" grasp-diagnose
    bash "$SCRIPT_DIR/run.sh" grasp-load-budget
    bash "$SCRIPT_DIR/run.sh" grasp-lift-sweep
    bash "$SCRIPT_DIR/run.sh" grasp-nominal
    bash "$SCRIPT_DIR/run.sh" grasp-pilot
    bash "$SCRIPT_DIR/run.sh" grasp-metric-window-test
    bash "$SCRIPT_DIR/run.sh" grasp-full
    bash "$SCRIPT_DIR/run.sh" grasp-dataset
    bash "$SCRIPT_DIR/run.sh" grasp-demo
    bash "$SCRIPT_DIR/run.sh" phase2a-validate
    ;;
  all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" diagnose
    bash "$SCRIPT_DIR/run.sh" smoke
    bash "$SCRIPT_DIR/run.sh" evaluate
    bash "$SCRIPT_DIR/run.sh" demo
    bash "$SCRIPT_DIR/run.sh" validate
    ;;
  help|*)
    echo "usage: bash run.sh {setup|diagnose|smoke|evaluate|demo|validate|all|phase1-regression|grasp-settle-test|hand-smoke|grasp-diagnose|grasp-load-budget|grasp-lift-sweep|grasp-metric-window-test|grasp-nominal|grasp-pilot|grasp-full|grasp-evaluate|phase2a-holdout|grasp-dataset|grasp-demo|phase2a-validate|phase2a-all|phase2b-smoke|phase2b-parity|phase2b-diagnose|phase2b-handoff-hold|phase2b-preinsert-sweep|phase2b-handoff-diagnose|phase2b-acquire|phase2b-nominal|phase2b-tactile-map|phase2b-contact-calibrate|phase2b-axis-sweep|phase2b-pilot|phase2b-demo|phase2b-validate|phase2b-all}"
    ;;
esac
