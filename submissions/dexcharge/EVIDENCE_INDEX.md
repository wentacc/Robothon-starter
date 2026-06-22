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
| `CORE_BEHAVIOR_MANIFEST.json` | Byte hashes for behavior-critical files against the source snapshot |
| `manifest.json` | Release command runtimes and artifact hashes |
| `validation.json` | Concise release validator result |

Media:

| File | Purpose |
| --- | --- |
| `media/demo.mp4` | Authoritative seed-301 release video |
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
