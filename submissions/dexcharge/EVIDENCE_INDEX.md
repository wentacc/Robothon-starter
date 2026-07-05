# DexCharge Evidence Index

Canonical public evidence lives in `submissions/dexcharge/evidence/`.

| File | Purpose |
| --- | --- |
| `metrics.json` | Authoritative release metrics for grasp, insertion, integrity, reproducibility, and limitations |
| `grasp_comparison.csv` | Per-seed 16-seed free-body grasp baseline/ablation/adaptive comparison |
| `insertion_comparison.csv` | Per-seed 8-seed hand-held insertion open-loop/tactile comparison |
| `holdout_summary.json` | 32-seed unseen free-body grasp holdout summary |
| `key_integrity.json` | Wrong-key physical rejection, same-geometry proof, anti-rotation rib, and keyed-socket parity |
| `policy_card.json` | Controller observations, forbidden evaluator fields, actions, baselines, and randomization envelopes |
| `limitations.json` | First-class limitations including 9/17 extreme-axis stress and failed seed 307 |
| `CORE_BEHAVIOR_EXPECTED.json` | Committed behavior-critical file hashes for Git-history-free validation |
| `core_behavior_validation.json` | Runtime comparison of current files against the committed expected hashes |
| `demo_records.json` | Source records and hashes for the rendered seed-201 and seed-301 demo episodes |
| `demo_manifest.json` | Video hash, frame provenance, MuJoCo-frame fraction, cameras, and linkage summary |
| `manifest.json` | Release command runtimes and artifact hashes |
| `validation.json` | Concise release validator result |
| `v45_baseline_reproduction.json` | V45 reproduction of the preserved official first-score behavior |
| `v45_physical_interlock_summary.json` | Compact curated evidence for the experimental four-seat-pin and key-strip safety verifier |
| `v45_interlock_controls.csv` | Tabular summary of interlock controls, false positives, and scope |
| `v45_limitations.json` | Machine-readable V45 limitation disclosure |
| `v45_release_validation.json` | V45 command and fresh-export validation summary |
| `v45_score_risk_assessment.json` | Human-review score-risk assessment for the second-score release candidate |

Media:

| File | Purpose |
| --- | --- |
| `media/demo.mp4` | Authoritative release video with actual MuJoCo-rendered task footage |
| `media/keyframes.png` | Eight-panel video keyframe montage |

Commands:

```bash
bash submissions/dexcharge/run.sh setup
bash submissions/dexcharge/run.sh quick
bash submissions/dexcharge/run.sh evaluate
bash submissions/dexcharge/run.sh demo
bash submissions/dexcharge/run.sh validate
bash submissions/dexcharge/run.sh all
```

The validator intentionally does not require the 9/17 extreme-axis diagnostic to pass. It requires that the diagnostic be reproduced and disclosed.

The V45 interlock files are a compact safety-extension appendix. They preserve the official first-score behavior as the primary result and disclose that the experimental interlock recovery controller remained 4/17 on the unchanged axis stress suite.
