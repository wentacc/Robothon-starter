# DexCharge External Robotics/Control Review Handoff

## Project Summary

DexCharge is a MuJoCo free-body EV charging connector manipulation project. The task combines free connector pickup, tactile grasp, transport, hand-held insertion, and an experimental physical interlock verifier built from passive seat-pin and key-strip signals.

The connector remains a genuine MuJoCo free body. Runtime controllers must not receive evaluator pose, evaluator depth, evaluator success, hidden perturbation, seed lookup, `MjModel`, `MjData`, or full raw sensor arrays. Controllers act through actuator controls only.

## Official Fallback

- Official protected review target: PR #338.
- Official first-score fallback commit: `bc9bb63138a7b37e3152a94b2cd1d9dbc751f73b`.
- Official score: 82.7.
- Do not modify the official PR or its protected head branch.
- The official fallback branch remains the stable submission path.

## Stable First-Score Metrics

- Free-body grasp adaptive tactile: 16/16.
- Free-body grasp holdout: 31/32.
- Hand-held insertion pilot tactile: 7/8.
- Tactile-only insertion wins: 4.
- False controller seat claims: 0.
- Extreme axis stress is disclosed in the official package as 9/17, not a solved gate.

## Research Timeline

### V19-V24

- Physical probe and contact observability work.
- Improved diagnosis of tactile/contact modes.
- Did not solve randomized axis recovery.

### V25-V36

- Physical interlock hardware concept matured from local impedance attempts to passive seat pins and key strip.
- Four passive seat pins passed full calibration: 20/20 positives accepted and 0 negative false positives.
- Key strip search calibrated 48 candidates.
- Selected key strip: `key_strip_44_top_z_max`.
- Combined interlock calibration passed: 5/5 positives accepted, 0 combined negative false positives, and 0 combined wrong-key false positives.
- Combined interlock rejects shallow, lateral, roll, pitch, yaw, and wrong-key controls in calibration.

### V37-V40B

- Terminal interlock recovery, X reseat, progressive X advance, and strict X acceptance were attempted.
- Runtime safety improved, including zero false seat claims in later axis attempts.
- Axis remained at 4/17.

### V41

- Diagnostic-only evaluator-side physical forensics.
- Dominant failure class: `INSUFFICIENT_X_ADVANCE`.
- Failure counts:
  - `INSUFFICIENT_X_ADVANCE`: 7.
  - `GRIP_SLIP`: 4.
  - `SOCKET_LEADIN_JAM`: 2.
- Recommendation from the forensic summary: repair approach search, grip/connector transmission, or architecture rather than weakening interlock thresholds.

### V42

- Lead-in recovery improved depth in 6/10 quick grouped cases.
- Quick grouped success remained 0/10.
- Axis remained 4/17.

### V43

- Final-seat handoff ran.
- Final-seat interlock successes: 0.
- Confirmed that near-seat failures are pose-basin failures, not pure X-depth failures.

### V44

- Near-seat pin residual capture ran.
- V44 is included in this external review branch from the latest local V44 research branch.
- V44 source branch was local-only at discovery time; it was not present as an origin remote branch.
- Axis evidence: 21 near-seat capture cycles, 5 commits, 16 rollbacks, 3 cases with minimum-seat improvement, and 0 final interlock successes.
- Axis remained 4/17, with 0 false seat claims, 0 drops, and 0 force violations.

## Current Bottleneck

The current bottleneck is control authority and pose-basin capture, not the combined interlock threshold. The controller can often move failed cases out of shallow lead-in failure and toward near-seat depth, but it does not reliably drive the free connector into the four-seat-pin compression basin. Continuing X advance in the wrong basin can reduce seat-pin compression. The combined interlock appears safe and useful as a physical verifier, but the runtime recovery controller does not yet exploit its residuals well enough to solve the axis suite.

## Reviewer Task

Please independently decide:

- Whether Gate-R deep tuning should continue.
- Whether a mechanical or control-architecture pivot is needed.
- Whether the clean release strategy is better than continued recovery tuning.
- What exact next implementation prompt should be given to Codex.

## Must Not Do

- Do not expose hidden pose, evaluator depth, evaluator success, seed, or case name to the runtime controller.
- Do not add welds, equality constraints, hidden attachments, magnets, or teleport.
- Do not weaken interlock thresholds unless evidence proves a threshold bug rather than a controller failure.
- Do not update the official PR.
- Do not make score claims without validation.

## High-Value Files For Review

- `submissions/dexcharge/evidence/external_review_summary.json`
- `submissions/dexcharge/evidence/external_review_timeline.csv`
- `submissions/dexcharge/evidence/external_review_key_questions.md`
- `submissions/dexcharge/evidence/v36_combined_interlock_validation.json`
- `submissions/dexcharge/evidence/v41_failure_taxonomy.json`
- `submissions/dexcharge/evidence/v41_transmission_analysis.json`
- `submissions/dexcharge/evidence/v41_contact_basin_analysis.json`
- `submissions/dexcharge/evidence/v41_pin_distance_analysis.json`
- `submissions/dexcharge/evidence/v42_quick_grouped.json`
- `submissions/dexcharge/evidence/v43_quick_grouped.json`
- `submissions/dexcharge/evidence/v44_axis.json`
