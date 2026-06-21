# PHASE 2A FULL RANDOMIZED TACTILE GRASP EVIDENCE - HAND-HELD INSERTION NEXT

DexCharge Phase 1E remains the verified fixture-based insertion baseline. Phase 2A-R4 is an experimental free-body grasp checkpoint with a procedural five-digit MuJoCo hand. It does not perform connector insertion.

1. Verify frozen Phase 1E regression:

   ```bash
   bash "submissions/dexcharge/run.sh" phase1-regression
   ```

2. Compile and smoke-test the hand:

   ```bash
   bash "submissions/dexcharge/run.sh" hand-smoke
   ```

3. Regenerate grasp evidence:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-diagnose
   bash "submissions/dexcharge/run.sh" grasp-nominal
   bash "submissions/dexcharge/run.sh" grasp-pilot
   bash "submissions/dexcharge/run.sh" grasp-full
   ```

4. Regenerate dataset, video, and validator:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-dataset
   bash "submissions/dexcharge/run.sh" grasp-demo
   bash "submissions/dexcharge/run.sh" phase2a-validate
   ```

Current Phase 2A-R4 checkpoint:

- Hand model: 20-DOF five-digit prismatic tactile hand prototype.
- Connector: free joint, no weld/equality/tendon/hidden attachment.
- Phase 1E regression: PASS.
- Nominal baseline/adaptive: 3/3 and 3/3.
- Fair full baseline: 13/16.
- No-tactile ablation: 11/16.
- Adaptive tactile: 16/16.
- Adaptive-only wins over baseline: 3.
- Adaptive-only wins over ablation: 5.
- Adaptive drops: 0.
- Adaptive hard-force violations: 0.
- Adaptive premature tug requests: 0.
- Adaptive tug successes: 16/16.
- Seed 205 recovery: PASS.
- Continuous 4 N tug validation: PASS.
- Full deterministic replay: PASS.
- Cross-file raw/CSV/metrics audit: PASS.
- Phase 2A-R4 validator: PASS.

Review focus:

- The hand is still a prismatic prototype, not an anatomically hinged hand.
- The video uses seed 201 because fair baseline and no-tactile ablation fail while adaptive succeeds under the same hidden randomization.
- Hand-held connector insertion is not implemented in this branch.
