# PHASE 2A NOMINAL POWER-GRASP EVIDENCE - RANDOMIZED VALIDATION NEXT

DexCharge Phase 1E remains the verified fixture-based insertion baseline. Phase 2A-R2 is an experimental free-body grasp checkpoint with a procedural five-digit MuJoCo hand. It does not perform connector insertion. Nominal power grasp is now validated, while the 8-seed pilot remains NO-GO.

1. Verify frozen Phase 1E regression:

   ```bash
   bash "submissions/dexcharge/run.sh" phase1-regression
   ```

2. Compile and smoke-test the hand:

   ```bash
   bash "submissions/dexcharge/run.sh" hand-smoke
   ```

3. Run Phase 2A-R2 diagnostics:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-diagnose
   bash "submissions/dexcharge/run.sh" grasp-load-budget
   bash "submissions/dexcharge/run.sh" grasp-lift-sweep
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

Current Phase 2A-R2 nominal checkpoint:

- Hand model compiles with 20 prismatic finger actuators and five fingertip touch sensors.
- Connector has a free joint and no hand/connector equality attachment.
- Passive settle: 5/5; initial penetration 0 mm; settle peak force 2.468991 N.
- Five physical sensor calibrations: PASS.
- Load budget: object weight 3.5316 N, vertical load reserve 2.084598, combined tug load reserve 1.681815.
- Micro-lift 5/15/30/55 mm stages: PASS.
- Nominal baseline: 3/3.
- Nominal adaptive: 3/3.
- Nominal tug successes: 6/6.
- Nominal max actual pad force: 1.102471 N.
- Nominal max total actual pad force: 2.141505 N.
- Dataset generation is finite and separates controller observations from evaluator labels.
- Phase 2A-R2 validator: PASS for nominal evidence.
- Pilot baseline: 3/8.
- Pilot adaptive: 2/8.
- Pilot paired improvement: +1.
- Pilot adaptive drops: 1.
- Pilot hard force violations: 0.

Review focus:

- Randomized pilot recovery remains below target and is not a final Phase 2A pass.
- The current robot is a 20-DOF five-digit prismatic tactile hand prototype, not a hinge-articulated anthropomorphic hand.
- The WIP demo uses randomized seed 201 failure telemetry and does not claim success.
