# PHASE 2B-A1 NOMINAL HAND-HELD INSERTION - WIP REVIEW CHECKPOINT

This branch is not an official contest PR branch. It preserves the verified Phase 1E fixture insertion and Phase 2A-R4 free-body grasp evidence, then adds a first Phase 2B bridge model and validator. The bridge is not yet a successful hand-held insertion.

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
- Phase 2B-A1 model parity passes against the complete Phase 1E socket, with four nose touch sensors and no connector-hand equality.
- Phase 2B-A1 composes the frozen Phase 2A adaptive grasp controller and reaches 6/6 real grasp handoffs with nonzero 20-finger handoff commands.
- Phase 2B-A1 nominal insertion currently fails 0/3 for both open-loop and tactile controllers with `insufficient_active_fingers`; preinsert reach is 0/6 because the connector settles back into the cradle after handoff.

Bridge review commands:

```bash
bash "submissions/dexcharge/run.sh" phase2a-holdout
bash "submissions/dexcharge/run.sh" phase2b-smoke
bash "submissions/dexcharge/run.sh" phase2b-parity
bash "submissions/dexcharge/run.sh" phase2b-handoff-diagnose
bash "submissions/dexcharge/run.sh" phase2b-acquire
bash "submissions/dexcharge/run.sh" phase2b-nominal
bash "submissions/dexcharge/run.sh" phase2b-validate
```
