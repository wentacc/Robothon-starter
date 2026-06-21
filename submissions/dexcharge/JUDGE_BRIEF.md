# PHASE 1 ENGINEERING EVIDENCE — NOT FINAL SUBMISSION

DexCharge Phase 1E is an auditable MuJoCo physics spine with functional connector/socket keying for blind tactile EV connector mating. It uses a temporary development fixture, not a dexterous hand.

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
- Roll gate: PASS, roll/pitch/yaw all limited to 2.5 degrees.
- Functional wrong-key negative control: PASS, identical socket geometry, task success false, depth 0.03038232 m, blocking pair `connector_key_rail :: socket_anti_rotation_rib`.
- Key selectivity: correct nominal 3/3, wrong-key nominal 0/3.
- Directional calibration: left/right/top/bottom PASS.
- Deterministic replay: all 16 tactile seeds PASS.
- Demo seed: 105, baseline FAIL and tactile PASS on the same perturbation, with frames captured from the authoritative episode executions.

The final failed tactile seeds are 112, 115, and 116. They are retained as regression targets for future work.
