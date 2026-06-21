# PHASE 2A ENGINEERING EVIDENCE - NOT FINAL SUBMISSION

DexCharge Phase 1E remains the verified fixture-based insertion baseline. Phase 2A is a new experimental free-body grasp checkpoint with a procedural five-finger MuJoCo hand. It does not perform connector insertion and is currently NO-GO.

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
   ```

4. Run paired grasp evaluation:

   ```bash
   bash "submissions/dexcharge/run.sh" grasp-evaluate
   ```

5. Build dataset, demo, and validation artifacts:

   ```bash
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

Current Phase 2A free-body grasp checkpoint:

- Hand model compiles with 20 finger actuators and five fingertip touch sensors.
- Connector has a free joint and no hand/connector equality attachment.
- Dataset generation is finite and separates controller observations from evaluator labels.
- Randomized baseline: 0/16.
- Randomized adaptive: 0/16.
- Paired improvement: 0.
- Sensor-active adaptive episodes: 2/16.
- Force violations: 31.
- Phase 2A validator: FAIL, honestly, because grasp success and force gates are not met.

Review focus:

- Finger/cradle/handle geometry does not yet produce stable lift.
- Fingertip calibration does not independently dominate per digit.
- Contact force policy is violated before transport/tug can be credited.
