# PHASE 2A RANDOMIZED TACTILE GRASP EVIDENCE - FULL 16-SEED VALIDATION NEXT

DexCharge Phase 1E remains the verified fixture-based insertion baseline. Phase 2A-R3 is an experimental free-body grasp checkpoint with a procedural five-digit MuJoCo hand. It does not perform connector insertion. Nominal power grasp and the eight-seed tactile-centering pilot now pass; full 16-seed Phase 2A validation is still next.

1. Verify frozen Phase 1E regression:

   ```bash
   bash "submissions/dexcharge/run.sh" phase1-regression
   ```

2. Compile and smoke-test the hand:

   ```bash
   bash "submissions/dexcharge/run.sh" hand-smoke
   ```

3. Run Phase 2A diagnostics:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-diagnose
   bash "submissions/dexcharge/run.sh" grasp-load-budget
   bash "submissions/dexcharge/run.sh" grasp-lift-sweep
   bash "submissions/dexcharge/run.sh" grasp-metric-window-test
   ```

4. Run nominal grasp evaluation:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-nominal
   ```

5. Run the pilot, dataset, demo, and validation artifacts:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-pilot
   bash "submissions/dexcharge/run.sh" grasp-dataset
   bash "submissions/dexcharge/run.sh" grasp-demo
   bash "submissions/dexcharge/run.sh" phase2a-validate
   ```

Current Phase 1E regression:

- Baseline: 4/16.
- Blind tactile: 13/16.
- Paired improvement: +9.
- Hard force violations: 0.
- Functional keying and wrong-key negative control: PASS.

Current Phase 2A-R3 checkpoint:

- Hand model compiles with 20 prismatic finger actuators and five fingertip touch sensors.
- Connector has a free joint and no hand/connector equality attachment.
- Passive settle: 5/5; initial penetration 0 mm; settle peak force 2.468991 N.
- Five physical sensor calibrations: PASS.
- Load budget: object weight 3.5316 N, vertical load reserve 2.084598, combined tug load reserve 1.681815.
- Micro-lift 5/15/30/55 mm stages: PASS.
- Metric-window validation: PASS.
- Nominal baseline: 3/3.
- Nominal adaptive: 3/3.
- Nominal tug successes: 6/6.
- Nominal max actual pad force: 1.102486 N.
- Nominal max total actual pad force: 2.231131 N.
- Dataset generation is finite and separates controller observations from evaluator labels.
- Pilot baseline: 6/8.
- Pilot adaptive: 7/8.
- Pilot adaptive-only wins: 2.
- Pilot baseline-only wins: 1.
- Pilot adaptive drops: 0.
- Pilot hard force violations: 0.
- Pilot premature tug requests: 0.
- Failed adaptive pilot seed: 205.
- Seed 206 recovery: PASS.
- Maximum successful adaptive transport drift: 2.07967 mm.
- Maximum successful adaptive transport orientation drift: 6.02189781 degrees.
- Maximum successful adaptive tug-induced drift: 6.04793 mm.
- Pilot deterministic replay: PASS.
- Pilot raw/CSV/metrics agreement: PASS.
- Phase 2A-R3 validator: PASS.

Review focus:

- Full 16-seed randomized validation has not been run and this branch is not a final Phase 2A submission.
- The current robot is a 20-DOF five-digit prismatic tactile hand prototype, not a hinge-articulated anthropomorphic hand.
- The demo uses seed 204 because baseline fails and adaptive succeeds under the same hidden randomization.
