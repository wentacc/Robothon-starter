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
  all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" diagnose
    bash "$SCRIPT_DIR/run.sh" smoke
    bash "$SCRIPT_DIR/run.sh" evaluate
    bash "$SCRIPT_DIR/run.sh" demo
    bash "$SCRIPT_DIR/run.sh" validate
    ;;
  help|*)
    echo "usage: bash run.sh {setup|diagnose|smoke|evaluate|demo|validate|all}"
    ;;
esac
