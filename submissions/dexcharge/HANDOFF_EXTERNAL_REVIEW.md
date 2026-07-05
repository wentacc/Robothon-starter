# DexCharge External Review Handoff After V45

## Scope

This branch is a review-only packaging branch for external expert review. It does not update the official submission PR, tune controller behavior, change hardware, change thresholds, or claim a new score.

## Official Fallback

- Official protected PR: Faraday-Future-AI/Robothon-starter#338
- Current official score: 82.7
- Protected fallback branch: `submission/dexcharge-official-first-score`
- Protected fallback commit: `bc9bb63138a7b37e3152a94b2cd1d9dbc751f73b`
- Do not modify, close, comment on, or replace the official PR during this review.

## Stable Official Metrics

- Free-body grasp adaptive: 16/16
- Free-body grasp holdout: 31/32
- Hand-held insertion pilot tactile: 7/8
- Tactile-only insertion wins: 4
- False controller seat claims in official insertion pilot: 0
- Disclosed official stress diagnostic: 9/17

The official 9/17 stress result is a disclosed diagnostic limitation. Its suite definition must be checked before comparing it directly with later V36-V45 Gate-R research axis results.

## Research Progression

- V36: combined physical interlock calibration PASS; selected key strip `key_strip_44_top_z_max`; combined negative false positives 0.
- V37-V40B: runtime safety and recovery attempts preserved strict seat safety but remained stuck at 4/17 axis tactile.
- V41: diagnostic-only forensics, via compact V42 summary, reported INSUFFICIENT_X_ADVANCE=7, GRIP_SLIP=4, SOCKET_LEADIN_JAM=2.
- V42: lead-in recovery improved depth in 6/10 quick cases, but quick success stayed 0/10.
- V43: final-seat handoff ran; final interlock successes 0.
- V44: near-seat pin-residual capture ran; axis remained 4/17.
- V45: lead-in centering repair ran; quick grouped 0/10 and axis 4/17; recommended next step `release_packaging`.

## Current Hard Facts

- Combined interlock is safe and strict: calibration PASS, runtime physical interlock PASS.
- False seat claims: 0
- Nominal gates: open-loop 3/3, ablation 3/3, tactile 3/3.
- Research axis tactile: 4/17
- Research quick grouped tactile after V45: 0/10
- Failed axis cases: y_neg, y_pos, z_neg, z_pos, roll_pos, pitch_neg, pitch_pos, yaw_neg, yaw_pos, corner_yneg_zneg, corner_yneg_zpos, corner_ypos_zneg, corner_ypos_zpos

## Working Conclusion

DexCharge now has a physically meaningful combined seat interlock, but the controller does not robustly capture the final pose basin under the unchanged axis perturbation suite. The repeated 4/17 result is not an interlock false-positive problem: it is a physical approach / pose-basin capture problem. More small controller tweaks are likely low-value unless an external reviewer identifies a concrete bug or recommends a non-incremental control architecture change.

## Reviewer Decision Requested

Please choose one of:

- `CONTINUE_GATE_R`: continue repairing the Gate-R controller with a specific proposed mechanism.
- `ARCHITECTURE_PIVOT`: stop local patching and pivot the controller/search architecture.
- `RELEASE_INTERLOCK_FEATURE`: treat V36-V45 physical interlock work as a documented safety extension separate from official scoring.
- `STOP_AND_KEEP_82_7`: preserve the official 82.7 result and stop additional Gate-R work.

## Must Not Do

- Do not use hidden evaluator pose, seed, case name, perturbation, or success labels in runtime.
- Do not add welds, equality constraints, hidden attachment, object teleport, latch, proof load, or charge handshake.
- Do not weaken evaluator criteria or interlock thresholds.
- Do not update official PR #338.
- Do not claim unsupported 90+ scores or imply V45 improved the official score.
- Do not reproduce the registered identifier in review notes.
