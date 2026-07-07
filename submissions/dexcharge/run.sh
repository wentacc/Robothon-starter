#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi
export PYTHONPATH="$SCRIPT_DIR/src:${PYTHONPATH:-}"
cmd="${1:-help}"

case "$cmd" in
  setup)
    uv sync
    PY="$SCRIPT_DIR/.venv/bin/python"
    "$PY" -m dexcharge.release mark setup
    ;;
  quick)
    "$PY" -m dexcharge.release quick
    ;;
  evaluate)
    "$PY" -m dexcharge.release evaluate
    ;;
  demo)
    "$PY" -m dexcharge.release demo
    ;;
  validate)
    "$PY" -m dexcharge.release validate
    ;;
  all)
    bash "$SCRIPT_DIR/run.sh" setup
    bash "$SCRIPT_DIR/run.sh" evaluate
    bash "$SCRIPT_DIR/run.sh" demo
    bash "$SCRIPT_DIR/run.sh" validate
    ;;
  v19-quick)
    "$PY" -m dexcharge.v19_evaluate quick
    ;;
  v19-calibrate)
    "$PY" -m dexcharge.v19_evaluate calibrate
    ;;
  v19-axis)
    "$PY" -m dexcharge.v19_evaluate axis
    ;;
  v19-evaluate)
    "$PY" -m dexcharge.v19_evaluate evaluate
    ;;
  v19-holdout)
    "$PY" -m dexcharge.v19_evaluate holdout
    ;;
  v19-latch-test)
    "$PY" -m dexcharge.v19_evaluate latch-test
    ;;
  v19-proof-test)
    "$PY" -m dexcharge.v19_evaluate proof-test
    ;;
  v19-dataset)
    "$PY" -m dexcharge.v19_dataset
    ;;
  v19-demo)
    "$PY" -m dexcharge.v19_render
    ;;
  v19-validate)
    "$PY" -m dexcharge.v19_validate
    ;;
  v20-quick)
    "$PY" -m dexcharge.v20_evaluate quick
    ;;
  v20-sensor-calibrate)
    "$PY" -m dexcharge.v20_evaluate sensor-calibrate
    ;;
  v20-contact-calibrate)
    "$PY" -m dexcharge.v20_evaluate contact-calibrate
    ;;
  v20-axis)
    "$PY" -m dexcharge.v20_evaluate axis
    ;;
  v20-development)
    "$PY" -m dexcharge.v20_evaluate development
    ;;
  v20-holdout)
    "$PY" -m dexcharge.v20_evaluate holdout
    ;;
  v20-validate)
    "$PY" -m dexcharge.v20_validate
    ;;
  v20-all)
    bash "$SCRIPT_DIR/run.sh" v20-quick
    bash "$SCRIPT_DIR/run.sh" v20-sensor-calibrate
    bash "$SCRIPT_DIR/run.sh" v20-contact-calibrate
    bash "$SCRIPT_DIR/run.sh" v20-axis
    bash "$SCRIPT_DIR/run.sh" v20-development || true
    bash "$SCRIPT_DIR/run.sh" v20-holdout || true
    bash "$SCRIPT_DIR/run.sh" v20-validate
    ;;
  v21-touch-calibrate)
    "$PY" -m dexcharge.v21_evaluate touch-calibrate
    ;;
  v21-score-calibrate)
    "$PY" -m dexcharge.v21_evaluate score-calibrate
    ;;
  v21-nominal)
    "$PY" -m dexcharge.v21_evaluate nominal
    ;;
  v21-axis)
    "$PY" -m dexcharge.v21_evaluate axis
    ;;
  v21-development)
    "$PY" -m dexcharge.v21_evaluate development
    ;;
  v21-holdout)
    "$PY" -m dexcharge.v21_evaluate holdout
    ;;
  v21-validate)
    "$PY" -m dexcharge.v21_validate
    ;;
  v21-all)
    bash "$SCRIPT_DIR/run.sh" v21-touch-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v21-score-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v21-nominal
    bash "$SCRIPT_DIR/run.sh" v21-validate || true
    bash "$SCRIPT_DIR/run.sh" v21-axis || true
    bash "$SCRIPT_DIR/run.sh" v21-validate || true
    bash "$SCRIPT_DIR/run.sh" v21-development || true
    bash "$SCRIPT_DIR/run.sh" v21-holdout || true
    bash "$SCRIPT_DIR/run.sh" v21-validate
    ;;
  v24-touch-calibrate)
    "$PY" -m dexcharge.v24_evaluate touch-calibrate
    ;;
  v24-progress-calibrate)
    "$PY" -m dexcharge.v24_evaluate progress-calibrate
    ;;
  v24-jam-calibrate)
    "$PY" -m dexcharge.v24_evaluate jam-calibrate
    ;;
  v24-nominal)
    "$PY" -m dexcharge.v24_evaluate nominal
    ;;
  v24-single-axis)
    "$PY" -m dexcharge.v24_evaluate single-axis
    ;;
  v24-corners)
    "$PY" -m dexcharge.v24_evaluate corners
    ;;
  v24-axis)
    "$PY" -m dexcharge.v24_evaluate axis
    ;;
  v24-development)
    "$PY" -m dexcharge.v24_evaluate development
    ;;
  v24-validate)
    "$PY" -m dexcharge.v24_validate
    ;;
  v24-all)
    bash "$SCRIPT_DIR/run.sh" v24-touch-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v24-progress-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v24-jam-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v24-nominal || true
    bash "$SCRIPT_DIR/run.sh" v24-validate || true
    ;;
  v25-quick)
    "$PY" -m dexcharge.v25_evaluate quick
    ;;
  v25-contact-cloud)
    "$PY" -m dexcharge.v25_evaluate contact-cloud
    ;;
  v25-touch-calibrate)
    "$PY" -m dexcharge.v25_evaluate touch-calibrate
    ;;
  v25-seat-calibrate)
    "$PY" -m dexcharge.v25_evaluate seat-calibrate
    ;;
  v25-nominal)
    "$PY" -m dexcharge.v25_evaluate nominal
    ;;
  v25-single-axis)
    "$PY" -m dexcharge.v25_evaluate single-axis
    ;;
  v25-corners)
    "$PY" -m dexcharge.v25_evaluate corners
    ;;
  v25-axis)
    "$PY" -m dexcharge.v25_evaluate axis
    ;;
  v25-development)
    "$PY" -m dexcharge.v25_evaluate development
    ;;
  v25-holdout)
    "$PY" -m dexcharge.v25_evaluate holdout
    ;;
  v25-validate)
    "$PY" -m dexcharge.v25_validate
    ;;
  v25-all)
    bash "$SCRIPT_DIR/run.sh" v25-contact-cloud || true
    bash "$SCRIPT_DIR/run.sh" v25-touch-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v25-seat-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v25-validate || true
    ;;
  v26-seat-label-audit)
    "$PY" -m dexcharge.v26_evaluate seat-label-audit
    ;;
  v26-active-seat-calibrate)
    "$PY" -m dexcharge.v26_evaluate active-seat-calibrate
    ;;
  v26-nominal)
    "$PY" -m dexcharge.v26_evaluate nominal
    ;;
  v26-single-axis)
    "$PY" -m dexcharge.v26_evaluate single-axis
    ;;
  v26-corners)
    "$PY" -m dexcharge.v26_evaluate corners
    ;;
  v26-axis)
    "$PY" -m dexcharge.v26_evaluate axis
    ;;
  v26-development)
    "$PY" -m dexcharge.v26_evaluate development
    ;;
  v26-validate)
    "$PY" -m dexcharge.v26_validate
    ;;
  v26-all)
    bash "$SCRIPT_DIR/run.sh" v26-seat-label-audit || true
    bash "$SCRIPT_DIR/run.sh" v26-active-seat-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v26-validate || true
    ;;
  v27-response-calibrate)
    "$PY" -m dexcharge.v27_evaluate response-calibrate
    ;;
  v27-impedance-calibrate)
    "$PY" -m dexcharge.v27_evaluate impedance-calibrate
    ;;
  v27-nominal)
    "$PY" -m dexcharge.v27_evaluate nominal
    ;;
  v27-single-axis)
    "$PY" -m dexcharge.v27_evaluate single-axis
    ;;
  v27-corners)
    "$PY" -m dexcharge.v27_evaluate corners
    ;;
  v27-axis)
    "$PY" -m dexcharge.v27_evaluate axis
    ;;
  v27-development)
    "$PY" -m dexcharge.v27_evaluate development
    ;;
  v27-validate)
    "$PY" -m dexcharge.v27_validate
    ;;
  v27-all)
    bash "$SCRIPT_DIR/run.sh" v27-response-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v27-impedance-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v27-validate || true
    ;;
  v28-quick)
    "$PY" -m dexcharge.v28_evaluate quick
    ;;
  v28-pin-geometry)
    "$PY" -m dexcharge.v28_evaluate pin-geometry
    ;;
  v28-pin-calibrate)
    "$PY" -m dexcharge.v28_evaluate pin-calibrate
    ;;
  v28-interlock-controls)
    "$PY" -m dexcharge.v28_evaluate interlock-controls
    ;;
  v28-nominal)
    "$PY" -m dexcharge.v28_evaluate nominal
    ;;
  v28-single-axis)
    "$PY" -m dexcharge.v28_evaluate single-axis
    ;;
  v28-corners)
    "$PY" -m dexcharge.v28_evaluate corners
    ;;
  v28-axis)
    "$PY" -m dexcharge.v28_evaluate axis
    ;;
  v28-development)
    "$PY" -m dexcharge.v28_evaluate development
    ;;
  v28-freeze)
    "$PY" -m dexcharge.v28_evaluate freeze
    ;;
  v28-holdout)
    "$PY" -m dexcharge.v28_evaluate holdout
    ;;
  v28-validate)
    "$PY" -m dexcharge.v28_validate
    ;;
  v28-all)
    bash "$SCRIPT_DIR/run.sh" v28-pin-geometry || true
    bash "$SCRIPT_DIR/run.sh" v28-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v28-interlock-controls || true
    bash "$SCRIPT_DIR/run.sh" v28-validate || true
    ;;
  v29-quick)
    "$PY" -m dexcharge.v29_evaluate quick
    ;;
  v29-success-plane)
    "$PY" -m dexcharge.v29_evaluate success-plane
    ;;
  v29-pin-direction)
    "$PY" -m dexcharge.v29_evaluate pin-direction
    ;;
  v29-geometry-sweep)
    "$PY" -m dexcharge.v29_evaluate geometry-sweep
    ;;
  v29-pin-geometry)
    "$PY" -m dexcharge.v29_evaluate pin-geometry
    ;;
  v29-pin-calibrate)
    "$PY" -m dexcharge.v29_evaluate pin-calibrate
    ;;
  v29-interlock-controls)
    "$PY" -m dexcharge.v29_evaluate interlock-controls
    ;;
  v29-nominal)
    "$PY" -m dexcharge.v29_evaluate nominal
    ;;
  v29-single-axis)
    "$PY" -m dexcharge.v29_evaluate single-axis
    ;;
  v29-corners)
    "$PY" -m dexcharge.v29_evaluate corners
    ;;
  v29-axis)
    "$PY" -m dexcharge.v29_evaluate axis
    ;;
  v29-development)
    "$PY" -m dexcharge.v29_evaluate development
    ;;
  v29-freeze)
    "$PY" -m dexcharge.v29_evaluate freeze
    ;;
  v29-holdout)
    "$PY" -m dexcharge.v29_evaluate holdout
    ;;
  v29-validate)
    "$PY" -m dexcharge.v29_validate
    ;;
  v29-all)
    bash "$SCRIPT_DIR/run.sh" v29-success-plane || true
    bash "$SCRIPT_DIR/run.sh" v29-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v29-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v29-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v29-interlock-controls || true
    bash "$SCRIPT_DIR/run.sh" v29-validate || true
    ;;
  v30-contact-cloud)
    "$PY" -m dexcharge.v30_evaluate contact-cloud
    ;;
  v30-geometry-sweep)
    "$PY" -m dexcharge.v30_evaluate geometry-sweep
    ;;
  v30-pin-direction)
    "$PY" -m dexcharge.v30_evaluate pin-direction
    ;;
  v30-pin-calibrate)
    "$PY" -m dexcharge.v30_evaluate pin-calibrate
    ;;
  v30-validate)
    "$PY" -m dexcharge.v30_validate
    ;;
  v30-nominal)
    "$PY" -m dexcharge.v30_evaluate nominal
    ;;
  v30-axis)
    "$PY" -m dexcharge.v30_evaluate axis
    ;;
  v30-development)
    "$PY" -m dexcharge.v30_evaluate development
    ;;
  v30-freeze)
    "$PY" -m dexcharge.v30_evaluate freeze
    ;;
  v30-holdout)
    "$PY" -m dexcharge.v30_evaluate holdout
    ;;
  v30-all)
    bash "$SCRIPT_DIR/run.sh" v30-contact-cloud || true
    bash "$SCRIPT_DIR/run.sh" v30-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v30-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v30-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v30-validate || true
    ;;
  v31-contact-cloud|v31-swept-volume)
    "$PY" -m dexcharge.v31_evaluate contact-cloud
    ;;
  v31-geometry-sweep)
    "$PY" -m dexcharge.v31_evaluate geometry-sweep
    ;;
  v31-pin-direction)
    "$PY" -m dexcharge.v31_evaluate pin-direction
    ;;
  v31-pin-calibrate)
    "$PY" -m dexcharge.v31_evaluate pin-calibrate
    ;;
  v31-validate)
    "$PY" -m dexcharge.v31_validate
    ;;
  v31-nominal)
    "$PY" -m dexcharge.v31_evaluate nominal
    ;;
  v31-axis)
    "$PY" -m dexcharge.v31_evaluate axis
    ;;
  v31-development)
    "$PY" -m dexcharge.v31_evaluate development
    ;;
  v31-freeze)
    "$PY" -m dexcharge.v31_evaluate freeze
    ;;
  v31-holdout)
    "$PY" -m dexcharge.v31_evaluate holdout
    ;;
  v31-all)
    bash "$SCRIPT_DIR/run.sh" v31-contact-cloud || true
    bash "$SCRIPT_DIR/run.sh" v31-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v31-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v31-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v31-validate || true
    ;;
  v32-contact-cloud|v32-swept-volume)
    "$PY" -m dexcharge.v32_evaluate contact-cloud
    ;;
  v32-geometry-sweep)
    "$PY" -m dexcharge.v32_evaluate geometry-sweep
    ;;
  v32-pin-direction)
    "$PY" -m dexcharge.v32_evaluate pin-direction
    ;;
  v32-pin-calibrate)
    "$PY" -m dexcharge.v32_evaluate pin-calibrate
    ;;
  v32-validate)
    "$PY" -m dexcharge.v32_validate
    ;;
  v32-nominal)
    "$PY" -m dexcharge.v32_evaluate nominal
    ;;
  v32-axis)
    "$PY" -m dexcharge.v32_evaluate axis
    ;;
  v32-development)
    "$PY" -m dexcharge.v32_evaluate development
    ;;
  v32-freeze)
    "$PY" -m dexcharge.v32_evaluate freeze
    ;;
  v32-holdout)
    "$PY" -m dexcharge.v32_evaluate holdout
    ;;
  v32-all)
    bash "$SCRIPT_DIR/run.sh" v32-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v32-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v32-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v32-validate || true
    ;;
  v33-contact-cloud|v33-swept-volume)
    "$PY" -m dexcharge.v33_evaluate contact-cloud
    ;;
  v33-geometry-sweep)
    "$PY" -m dexcharge.v33_evaluate geometry-sweep
    ;;
  v33-pin-direction)
    "$PY" -m dexcharge.v33_evaluate pin-direction
    ;;
  v33-pin-calibrate)
    "$PY" -m dexcharge.v33_evaluate pin-calibrate
    ;;
  v33-validate)
    "$PY" -m dexcharge.v33_validate
    ;;
  v33-nominal)
    "$PY" -m dexcharge.v33_evaluate nominal
    ;;
  v33-axis)
    "$PY" -m dexcharge.v33_evaluate axis
    ;;
  v33-development)
    "$PY" -m dexcharge.v33_evaluate development
    ;;
  v33-freeze)
    "$PY" -m dexcharge.v33_evaluate freeze
    ;;
  v33-holdout)
    "$PY" -m dexcharge.v33_evaluate holdout
    ;;
  v33-all)
    bash "$SCRIPT_DIR/run.sh" v33-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v33-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v33-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v33-validate || true
    ;;
  v34-contact-cloud|v34-swept-volume)
    "$PY" -m dexcharge.v34_evaluate contact-cloud
    ;;
  v34-near-seat-window)
    "$PY" -m dexcharge.v34_evaluate near-seat-window
    ;;
  v34-geometry-sweep)
    "$PY" -m dexcharge.v34_evaluate geometry-sweep
    ;;
  v34-pin-direction)
    "$PY" -m dexcharge.v34_evaluate pin-direction
    ;;
  v34-pin-calibrate)
    "$PY" -m dexcharge.v34_evaluate pin-calibrate
    ;;
  v34-validate)
    "$PY" -m dexcharge.v34_validate
    ;;
  v34-nominal)
    "$PY" -m dexcharge.v34_evaluate nominal
    ;;
  v34-axis)
    "$PY" -m dexcharge.v34_evaluate axis
    ;;
  v34-development)
    "$PY" -m dexcharge.v34_evaluate development
    ;;
  v34-freeze)
    "$PY" -m dexcharge.v34_evaluate freeze
    ;;
  v34-holdout)
    "$PY" -m dexcharge.v34_evaluate holdout
    ;;
  v34-all)
    bash "$SCRIPT_DIR/run.sh" v34-near-seat-window || true
    bash "$SCRIPT_DIR/run.sh" v34-geometry-sweep || true
    bash "$SCRIPT_DIR/run.sh" v34-pin-direction || true
    bash "$SCRIPT_DIR/run.sh" v34-pin-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v34-validate || true
    ;;
  v35-v34-forensics)
    "$PY" -m dexcharge.v35_evaluate v34-forensics
    ;;
  v35-pin-geometry)
    "$PY" -m dexcharge.v35_evaluate pin-geometry
    ;;
  v35-four-seat-calibrate)
    "$PY" -m dexcharge.v35_evaluate four-seat-calibrate
    ;;
  v35-key-strip-candidates)
    "$PY" -m dexcharge.v35_evaluate key-strip-candidates
    ;;
  v35-key-strip-calibrate)
    "$PY" -m dexcharge.v35_evaluate key-strip-calibrate
    ;;
  v35-combined-interlock)
    "$PY" -m dexcharge.v35_evaluate combined-interlock
    ;;
  v35-nominal)
    "$PY" -m dexcharge.v35_evaluate nominal
    ;;
  v35-single-axis)
    "$PY" -m dexcharge.v35_evaluate single-axis
    ;;
  v35-corners)
    "$PY" -m dexcharge.v35_evaluate corners
    ;;
  v35-axis)
    "$PY" -m dexcharge.v35_evaluate axis
    ;;
  v35-development)
    "$PY" -m dexcharge.v35_evaluate development
    ;;
  v35-freeze)
    "$PY" -m dexcharge.v35_evaluate freeze
    ;;
  v35-holdout)
    "$PY" -m dexcharge.v35_evaluate holdout
    ;;
  v35-validate)
    "$PY" -m dexcharge.v35_validate
    ;;
  v35-all)
    bash "$SCRIPT_DIR/run.sh" v35-v34-forensics || true
    bash "$SCRIPT_DIR/run.sh" v35-pin-geometry || true
    bash "$SCRIPT_DIR/run.sh" v35-four-seat-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v35-key-strip-candidates || true
    bash "$SCRIPT_DIR/run.sh" v35-key-strip-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v35-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v35-validate || true
    ;;
  v36-v35-forensics)
    "$PY" -m dexcharge.v36_evaluate v35-forensics
    ;;
  v36-pin-geometry)
    "$PY" -m dexcharge.v36_evaluate pin-geometry
    ;;
  v36-four-seat-calibrate)
    "$PY" -m dexcharge.v36_evaluate four-seat-calibrate
    ;;
  v36-key-strip-candidates)
    "$PY" -m dexcharge.v36_evaluate key-strip-candidates
    ;;
  v36-key-strip-calibrate)
    "$PY" -m dexcharge.v36_evaluate key-strip-calibrate
    ;;
  v36-combined-interlock)
    "$PY" -m dexcharge.v36_evaluate combined-interlock
    ;;
  v36-nominal)
    "$PY" -m dexcharge.v36_evaluate nominal
    ;;
  v36-single-axis)
    "$PY" -m dexcharge.v36_evaluate single-axis
    ;;
  v36-corners)
    "$PY" -m dexcharge.v36_evaluate corners
    ;;
  v36-axis)
    "$PY" -m dexcharge.v36_evaluate axis
    ;;
  v36-development)
    "$PY" -m dexcharge.v36_evaluate development
    ;;
  v36-freeze)
    "$PY" -m dexcharge.v36_evaluate freeze
    ;;
  v36-holdout)
    "$PY" -m dexcharge.v36_evaluate holdout
    ;;
  v36-validate)
    "$PY" -m dexcharge.v36_validate
    ;;
  v36-all)
    bash "$SCRIPT_DIR/run.sh" v36-v35-forensics || true
    bash "$SCRIPT_DIR/run.sh" v36-pin-geometry || true
    bash "$SCRIPT_DIR/run.sh" v36-four-seat-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v36-key-strip-candidates || true
    bash "$SCRIPT_DIR/run.sh" v36-key-strip-calibrate || true
    bash "$SCRIPT_DIR/run.sh" v36-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v36-validate || true
    ;;
  v37-v36-forensics)
    "$PY" -m dexcharge.v37_evaluate v36-forensics
    ;;
  v37-combined-interlock)
    "$PY" -m dexcharge.v37_evaluate combined-interlock
    ;;
  v37-nominal)
    "$PY" -m dexcharge.v37_evaluate nominal
    ;;
  v37-single-axis)
    "$PY" -m dexcharge.v37_evaluate single-axis
    ;;
  v37-corners)
    "$PY" -m dexcharge.v37_evaluate corners
    ;;
  v37-axis)
    "$PY" -m dexcharge.v37_evaluate axis
    ;;
  v37-development)
    "$PY" -m dexcharge.v37_evaluate development
    ;;
  v37-freeze)
    "$PY" -m dexcharge.v37_evaluate freeze
    ;;
  v37-holdout)
    "$PY" -m dexcharge.v37_evaluate holdout
    ;;
  v37-validate)
    "$PY" -m dexcharge.v37_validate
    ;;
  v37-all)
    bash "$SCRIPT_DIR/run.sh" v37-v36-forensics || true
    bash "$SCRIPT_DIR/run.sh" v37-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v37-validate || true
    ;;
  v38-v37-forensics)
    "$PY" -m dexcharge.v38_evaluate v37-forensics
    ;;
  v38-combined-interlock)
    "$PY" -m dexcharge.v38_evaluate combined-interlock
    ;;
  v38-nominal)
    "$PY" -m dexcharge.v38_evaluate nominal
    ;;
  v38-single-axis)
    "$PY" -m dexcharge.v38_evaluate single-axis
    ;;
  v38-corners)
    "$PY" -m dexcharge.v38_evaluate corners
    ;;
  v38-axis)
    "$PY" -m dexcharge.v38_evaluate axis
    ;;
  v38-development)
    "$PY" -m dexcharge.v38_evaluate development
    ;;
  v38-freeze)
    "$PY" -m dexcharge.v38_evaluate freeze
    ;;
  v38-holdout)
    "$PY" -m dexcharge.v38_evaluate holdout
    ;;
  v38-validate)
    "$PY" -m dexcharge.v38_validate
    ;;
  v38-all)
    bash "$SCRIPT_DIR/run.sh" v38-v37-forensics || true
    bash "$SCRIPT_DIR/run.sh" v38-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v38-validate || true
    ;;
  v39-v38-forensics)
    "$PY" -m dexcharge.v39_evaluate v38-forensics
    ;;
  v39-combined-interlock)
    "$PY" -m dexcharge.v39_evaluate combined-interlock
    ;;
  v39-nominal)
    "$PY" -m dexcharge.v39_evaluate nominal
    ;;
  v39-single-axis)
    "$PY" -m dexcharge.v39_evaluate single-axis
    ;;
  v39-corners)
    "$PY" -m dexcharge.v39_evaluate corners
    ;;
  v39-axis)
    "$PY" -m dexcharge.v39_evaluate axis
    ;;
  v39-development)
    "$PY" -m dexcharge.v39_evaluate development
    ;;
  v39-freeze)
    "$PY" -m dexcharge.v39_evaluate freeze
    ;;
  v39-holdout)
    "$PY" -m dexcharge.v39_evaluate holdout
    ;;
  v39-validate)
    "$PY" -m dexcharge.v39_validate
    ;;
  v39-all)
    bash "$SCRIPT_DIR/run.sh" v39-v38-forensics || true
    bash "$SCRIPT_DIR/run.sh" v39-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v39-validate || true
    ;;
  v40-v39-forensics)
    "$PY" -m dexcharge.v40_evaluate v39-forensics
    ;;
  v40-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v40-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v40-single-axis)
    "$PY" -m dexcharge.v40_evaluate single-axis
    ;;
  v40-corners)
    "$PY" -m dexcharge.v40_evaluate corners
    ;;
  v40-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v40-development)
    "$PY" -m dexcharge.v40_evaluate development
    ;;
  v40-freeze)
    "$PY" -m dexcharge.v40_evaluate freeze
    ;;
  v40-holdout)
    "$PY" -m dexcharge.v40_evaluate holdout
    ;;
  v40-validate)
    "$PY" -m dexcharge.v40_validate
    ;;
  v40-all)
    bash "$SCRIPT_DIR/run.sh" v40-v39-forensics || true
    bash "$SCRIPT_DIR/run.sh" v40-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v40-validate || true
    ;;
  v40b-forensics)
    "$PY" -m dexcharge.v40_evaluate v40-forensics
    ;;
  v40b-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v40b-quick5)
    "$PY" -m dexcharge.v40_evaluate quick5
    ;;
  v40b-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v40b-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v40b-validate)
    "$PY" -m dexcharge.v40b_validate
    ;;
  v40b-all)
    bash "$SCRIPT_DIR/run.sh" v40b-forensics || true
    bash "$SCRIPT_DIR/run.sh" v40b-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v40b-quick5 || true
    bash "$SCRIPT_DIR/run.sh" v40b-validate || true
    ;;
  v42-forensics)
    "$PY" -m dexcharge.v40_evaluate v42-forensics
    ;;
  v42-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v42-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v42-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v42-quick-grouped
    ;;
  v42-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v42-validate)
    "$PY" -m dexcharge.v42_validate
    ;;
  v42-all)
    bash "$SCRIPT_DIR/run.sh" v42-forensics || true
    bash "$SCRIPT_DIR/run.sh" v42-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v42-nominal || true
    bash "$SCRIPT_DIR/run.sh" v42-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v42-axis || true
    bash "$SCRIPT_DIR/run.sh" v42-validate || true
    ;;
  v43-forensics)
    "$PY" -m dexcharge.v40_evaluate v43-forensics
    ;;
  v43-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v43-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v43-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v43-quick-grouped
    ;;
  v43-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v43-validate)
    "$PY" -m dexcharge.v43_validate
    ;;
  v43-all)
    bash "$SCRIPT_DIR/run.sh" v43-forensics || true
    bash "$SCRIPT_DIR/run.sh" v43-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v43-nominal || true
    bash "$SCRIPT_DIR/run.sh" v43-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v43-axis || true
    bash "$SCRIPT_DIR/run.sh" v43-validate || true
    ;;
  v44-forensics)
    "$PY" -m dexcharge.v40_evaluate v44-forensics
    ;;
  v44-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v44-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v44-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v44-quick-grouped
    ;;
  v44-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v44-validate)
    "$PY" -m dexcharge.v44_validate
    ;;
  v44-all)
    bash "$SCRIPT_DIR/run.sh" v44-forensics || true
    bash "$SCRIPT_DIR/run.sh" v44-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v44-nominal || true
    bash "$SCRIPT_DIR/run.sh" v44-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v44-axis || true
    bash "$SCRIPT_DIR/run.sh" v44-validate || true
    ;;
  v45-forensics)
    "$PY" -m dexcharge.v40_evaluate v45-forensics
    ;;
  v45-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v45-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v45-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v45-quick-grouped
    ;;
  v45-official-style-axis-3mm)
    "$PY" -m dexcharge.v40_evaluate v45-official-style-axis-3mm
    ;;
  v45-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v45-validate)
    "$PY" -m dexcharge.v45_validate
    ;;
  v45-all)
    bash "$SCRIPT_DIR/run.sh" v45-forensics || true
    bash "$SCRIPT_DIR/run.sh" v45-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v45-nominal || true
    bash "$SCRIPT_DIR/run.sh" v45-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v45-official-style-axis-3mm || true
    bash "$SCRIPT_DIR/run.sh" v45-axis || true
    bash "$SCRIPT_DIR/run.sh" v45-validate || true
    ;;
  v47-forensics)
    "$PY" -m dexcharge.v40_evaluate v45-forensics
    ;;
  v47-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v47-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v47-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v47-quick-grouped
    ;;
  v47-official-style-axis-3mm)
    "$PY" -m dexcharge.v40_evaluate v47-official-style-axis-3mm
    ;;
  v47-axis)
    "$PY" -m dexcharge.v40_evaluate axis
    ;;
  v47-single-axis)
    "$PY" -m dexcharge.v40_evaluate single-axis
    ;;
  v47-corners)
    "$PY" -m dexcharge.v40_evaluate corners
    ;;
  v47-validate)
    "$PY" -m dexcharge.v47_validate
    ;;
  v47-all)
    bash "$SCRIPT_DIR/run.sh" v47-forensics || true
    bash "$SCRIPT_DIR/run.sh" v47-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v47-nominal || true
    bash "$SCRIPT_DIR/run.sh" v47-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v47-official-style-axis-3mm || true
    bash "$SCRIPT_DIR/run.sh" v47-axis || true
    bash "$SCRIPT_DIR/run.sh" v47-validate || true
    ;;
  v48-forensics)
    "$PY" -m dexcharge.v40_evaluate v48-forensics
    ;;
  v48-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v48-nominal)
    "$PY" -m dexcharge.v40_evaluate nominal
    ;;
  v48-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v48-quick-grouped
    ;;
  v48-official-style-axis-3mm)
    "$PY" -m dexcharge.v40_evaluate v48-official-style-axis-3mm
    ;;
  v48-axis)
    "$PY" -m dexcharge.v40_evaluate v48-axis
    ;;
  v48-single-axis)
    "$PY" -m dexcharge.v40_evaluate single-axis
    ;;
  v48-corners)
    "$PY" -m dexcharge.v40_evaluate corners
    ;;
  v48-validate)
    "$PY" -m dexcharge.v48_validate
    ;;
  v48-all)
    bash "$SCRIPT_DIR/run.sh" v48-forensics || true
    bash "$SCRIPT_DIR/run.sh" v48-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v48-nominal || true
    bash "$SCRIPT_DIR/run.sh" v48-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v48-official-style-axis-3mm || true
    bash "$SCRIPT_DIR/run.sh" v48-axis || true
    bash "$SCRIPT_DIR/run.sh" v48-validate || true
    ;;
  v49-forensics)
    "$PY" -m dexcharge.v40_evaluate v49-forensics
    ;;
  v49-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v49-nominal)
    "$PY" -m dexcharge.v40_evaluate v49-nominal
    ;;
  v49-quick-grouped)
    "$PY" -m dexcharge.v40_evaluate v49-quick-grouped
    ;;
  v49-official-style-axis-3mm)
    "$PY" -m dexcharge.v40_evaluate v49-official-style-axis-3mm
    ;;
  v49-axis)
    "$PY" -m dexcharge.v40_evaluate v49-axis
    ;;
  v49-single-axis)
    "$PY" -m dexcharge.v40_evaluate single-axis
    ;;
  v49-corners)
    "$PY" -m dexcharge.v40_evaluate corners
    ;;
  v49-validate)
    "$PY" -m dexcharge.v49_validate
    ;;
  v49-all)
    bash "$SCRIPT_DIR/run.sh" v49-forensics || true
    bash "$SCRIPT_DIR/run.sh" v49-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v49-nominal || true
    bash "$SCRIPT_DIR/run.sh" v49-quick-grouped || true
    bash "$SCRIPT_DIR/run.sh" v49-official-style-axis-3mm || true
    bash "$SCRIPT_DIR/run.sh" v49-axis || true
    bash "$SCRIPT_DIR/run.sh" v49-validate || true
    ;;
  v50-forensics)
    "$PY" -m dexcharge.v40_evaluate v50-forensics
    ;;
  v50-combined-interlock)
    "$PY" -m dexcharge.v40_evaluate combined-interlock
    ;;
  v50-nominal)
    "$PY" -m dexcharge.v40_evaluate v50-nominal
    ;;
  v50-stage-a)
    "$PY" -m dexcharge.v40_evaluate v50-stage-a
    ;;
  v50-stage-b)
    "$PY" -m dexcharge.v40_evaluate v50-stage-b
    ;;
  v50-axis)
    "$PY" -m dexcharge.v40_evaluate v50-axis
    ;;
  v50-validate)
    "$PY" -m dexcharge.v50_validate
    ;;
  v50-all)
    bash "$SCRIPT_DIR/run.sh" v50-forensics || true
    bash "$SCRIPT_DIR/run.sh" v50-combined-interlock || true
    bash "$SCRIPT_DIR/run.sh" v50-nominal || true
    bash "$SCRIPT_DIR/run.sh" v50-stage-a || true
    bash "$SCRIPT_DIR/run.sh" v50-stage-b || true
    bash "$SCRIPT_DIR/run.sh" v50-axis || true
    bash "$SCRIPT_DIR/run.sh" v50-validate || true
    ;;
  v19-all)
    bash "$SCRIPT_DIR/run.sh" v19-quick
    bash "$SCRIPT_DIR/run.sh" v19-evaluate || true
    bash "$SCRIPT_DIR/run.sh" v19-holdout || true
    bash "$SCRIPT_DIR/run.sh" v19-latch-test
    bash "$SCRIPT_DIR/run.sh" v19-proof-test
    bash "$SCRIPT_DIR/run.sh" v19-dataset
    bash "$SCRIPT_DIR/run.sh" v19-demo
    bash "$SCRIPT_DIR/run.sh" v19-validate
    ;;
  help|*)
    echo "usage: bash run.sh {setup|quick|evaluate|demo|validate|all|v19-quick|v19-calibrate|v19-axis|v19-evaluate|v19-holdout|v19-latch-test|v19-proof-test|v19-dataset|v19-demo|v19-validate|v19-all|v20-quick|v20-sensor-calibrate|v20-contact-calibrate|v20-axis|v20-development|v20-holdout|v20-validate|v20-all|v21-touch-calibrate|v21-score-calibrate|v21-nominal|v21-axis|v21-development|v21-holdout|v21-validate|v21-all|v24-touch-calibrate|v24-progress-calibrate|v24-jam-calibrate|v24-nominal|v24-single-axis|v24-corners|v24-axis|v24-development|v24-validate|v24-all|v25-quick|v25-contact-cloud|v25-touch-calibrate|v25-seat-calibrate|v25-nominal|v25-single-axis|v25-corners|v25-axis|v25-development|v25-holdout|v25-validate|v25-all|v26-seat-label-audit|v26-active-seat-calibrate|v26-nominal|v26-single-axis|v26-corners|v26-axis|v26-development|v26-validate|v26-all|v27-response-calibrate|v27-impedance-calibrate|v27-nominal|v27-single-axis|v27-corners|v27-axis|v27-development|v27-validate|v27-all|v28-quick|v28-pin-geometry|v28-pin-calibrate|v28-interlock-controls|v28-nominal|v28-single-axis|v28-corners|v28-axis|v28-development|v28-freeze|v28-holdout|v28-validate|v28-all|v29-quick|v29-success-plane|v29-pin-direction|v29-geometry-sweep|v29-pin-geometry|v29-pin-calibrate|v29-interlock-controls|v29-nominal|v29-single-axis|v29-corners|v29-axis|v29-development|v29-freeze|v29-holdout|v29-validate|v29-all|v30-contact-cloud|v30-geometry-sweep|v30-pin-direction|v30-pin-calibrate|v30-validate|v30-nominal|v30-axis|v30-development|v30-freeze|v30-holdout|v30-all|v31-contact-cloud|v31-swept-volume|v31-geometry-sweep|v31-pin-direction|v31-pin-calibrate|v31-validate|v31-nominal|v31-axis|v31-development|v31-freeze|v31-holdout|v31-all|v32-contact-cloud|v32-swept-volume|v32-geometry-sweep|v32-pin-direction|v32-pin-calibrate|v32-validate|v32-nominal|v32-axis|v32-development|v32-freeze|v32-holdout|v32-all|v33-contact-cloud|v33-swept-volume|v33-geometry-sweep|v33-pin-direction|v33-pin-calibrate|v33-validate|v33-nominal|v33-axis|v33-development|v33-freeze|v33-holdout|v33-all|v34-contact-cloud|v34-swept-volume|v34-near-seat-window|v34-geometry-sweep|v34-pin-direction|v34-pin-calibrate|v34-validate|v34-nominal|v34-axis|v34-development|v34-freeze|v34-holdout|v34-all}"
    ;;
esac
