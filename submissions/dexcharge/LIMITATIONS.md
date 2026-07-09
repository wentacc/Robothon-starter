# DexCharge Limitations

DexCharge preserves the official first-score behavior and adds a physical interlock verifier package for engineering review. The verifier is a safety feature: it can reject false seated states when the connector reaches the interlock basin, but the current free-hand insertion controller does not reliably drive every perturbed connector into that basin.

## Observation Limit

V50 Stage A tested throat bilateral sweeps as a measurement mechanism. The measurement gate failed: 6 quick cases passed the window-width self-check, 4 cases met the 1.2 mm measurement-accuracy criterion, and quick grouped conversions were 0/10. Raw evidence is archived under `submissions/dexcharge/outputs/v50_stage_a_rollouts.jsonl`, `submissions/dexcharge/outputs/v50_stage_a_throat_sweep_rows.jsonl`, and `submissions/dexcharge/outputs/v50_stage_a_throat_contact_geometry.jsonl`.

This proves that the tested throat sweep design was not a release-quality pose measurement. It does not prove that all tactile estimation is impossible.

## Compliance-Thrust Limit

V51c ran a diagnostic thrust bench over 720 variants from saved near-seat snapshots. Valid thrust variants were 0. The best variant produced 0.21741704 N axial force and 1.45809 mm connector X displacement, below the preregistered 0.3 N and 3 mm evidence thresholds. Raw evidence is archived under `submissions/dexcharge/outputs/v51c_thrust_bench_raw.jsonl`, `submissions/dexcharge/outputs/v51c_progress_snapshots.jsonl`, and `submissions/dexcharge/outputs/v51c_snapshot_rollouts.jsonl`.

This proves that the searched cage-push action space did not establish a usable thrust channel without changing hardware or thresholds.

## Safety Record

The combined interlock calibration passed with four-seat positives 20/20, four-seat negative false positives 0, combined positives 5/5, combined negative false positives 0, and combined wrong-key false positives 0. Across the archived recovery research line, the controller preserved zero false seat claims in the reported gates, with no drops or force violations in the summarized runs.

The physical interlock can safely verify true seating, but the current free-hand insertion controller cannot reliably drive perturbed connectors into the interlock basin. The release therefore ships the verifier as an engineering and safety feature, not a claim of solved full-axis recovery.
