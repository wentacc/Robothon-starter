# PHASE 1 ENGINEERING EVIDENCE — NOT FINAL SUBMISSION

DexCharge Phase 1C is an auditable MuJoCo physics spine plus evidence-integrity repair for blind tactile EV connector mating. It uses a temporary development fixture, not a dexterous hand.

1. Smoke test:

   ```bash
   bash "submissions/dexcharge/run.sh" smoke
   ```

2. Diagnostic sweep:

   ```bash
   bash "submissions/dexcharge/run.sh" diagnose
   ```

3. Paired evaluation:

   ```bash
   bash "submissions/dexcharge/run.sh" evaluate
   ```

4. Inspect metrics:

   ```bash
   cat "submissions/dexcharge/outputs/phase1_metrics.json"
   cat "submissions/dexcharge/outputs/phase1_comparison.csv"
   ```

5. Generate demo and validate:

   ```bash
   bash "submissions/dexcharge/run.sh" demo
   bash "submissions/dexcharge/run.sh" validate
   ```

Current full evaluation:

- Baseline: 4/16.
- Blind tactile: 13/16.
- Paired improvement: +9.
- Hard force violations: 0.
- Validation: PASS.
- Wrong-key negative control: PASS, task success false, depth 0.02739141 m.
- Directional calibration: left/right/top/bottom PASS.
- Deterministic replay: all 16 tactile seeds PASS.
- Demo seed: 105, baseline FAIL and tactile PASS on the same perturbation.

The final failed tactile seeds are 112, 115, and 116. They are retained as regression targets for future work.
