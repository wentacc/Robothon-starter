# PHASE 2B-A4 CONTACT-CONDITIONED SEAT - REVIEW CHECKPOINT

This branch is not an official contest PR branch. It preserves the verified Phase 1E fixture insertion, Phase 2A-R4 free-body grasp evidence, and Phase 2B-A2 nominal bridge. It adds contact-conditioned blind tactile insertion recovery on seeds 301..308. The randomized pilot now reaches 7/8 tactile success, but the checkpoint remains a NO-GO because the A4 axis sweep is 9/17 and false-complete cleanup is incomplete.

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
- Phase 2B-A2 composes the frozen Phase 2A adaptive grasp controller and reaches 6/6 real grasp handoffs with nonzero 20-finger handoff commands.
- Blind uniform preload is removed; the bridge now uses a sensor-driven `BridgeGripSupervisor` initialized from the exact Phase 2A handoff snapshot.
- Stationary handoff hold is 6/6, 5 mm micro-transit is 6/6, and segmented preinsert reach is 6/6.
- Measured preinsert tip gap is 15.30679..16.91933 mm.
- Nominal open-loop insertion is 3/3 and nominal tactile insertion is 3/3.
- Four nose-touch calibration cases PASS.
- Phase 2B-A4 pilot was run on seeds 301..308.
- Pilot open-loop insertion: 3/8.
- Pilot tactile insertion: 7/8.
- Tactile-only wins: 4.
- Pilot drops and force violations: 0.
- Exact pilot replay and cross-file audit: PASS.
- Contact-conditioned search removes the old absolute wrist-norm trigger and the fixed orientation bias; `JAM_BACKOFF` is physically exercised.
- A4 axis sweep: 9/17.
- False-complete count: 6 rows still reach `COMPLETE` with zero true seated hold and are rejected by validation.
- Phase 2B-A4 validator: FAIL on `axis_sweep`, `false_complete_rejected`, and `score_readiness`.
- No Phase 2B success video is generated.

Bridge review commands:

```bash
bash "submissions/dexcharge/run.sh" phase2a-holdout
bash "submissions/dexcharge/run.sh" phase2b-smoke
bash "submissions/dexcharge/run.sh" phase2b-parity
bash "submissions/dexcharge/run.sh" phase2b-handoff-hold
bash "submissions/dexcharge/run.sh" phase2b-preinsert-sweep
bash "submissions/dexcharge/run.sh" phase2b-handoff-diagnose
bash "submissions/dexcharge/run.sh" phase2b-acquire
bash "submissions/dexcharge/run.sh" phase2b-nominal
bash "submissions/dexcharge/run.sh" phase2b-tactile-map
bash "submissions/dexcharge/run.sh" phase2b-contact-calibrate
bash "submissions/dexcharge/run.sh" phase2b-axis-sweep
bash "submissions/dexcharge/run.sh" phase2b-pilot
bash "submissions/dexcharge/run.sh" phase2b-validate
```

## Phase 2B-A5 Release-Hardening Result

A5 is intentionally reported as FAIL / NO-GO. It improves evidence integrity but does not create a first-score release candidate.

- Frozen Phase 1E and Phase 2A-R4 regressions: PASS.
- Nominal bridge: open-loop 3/3 and tactile 3/3.
- Pilot seeds 301..308: open-loop 3/8 and tactile 7/8.
- Tactile-only wins: 4; baseline-only wins: 0.
- Pilot drops and force violations: 0.
- Terminal contract: PASS. False controller seat claims in the pilot are 0.
- Common-seat calibration: FAIL because the shared target does not meet the requested 35-36.5 mm physical depth window.
- Coordinate search: FAIL because coupled candidate offsets remain.
- Contact acquisition: FAIL because timeout/waypoint escape logic is still present.
- Axis sweep: 9/17.
- Score readiness: FAIL.
- Video: not generated.

Recommended scoring fallback: A2 nominal bridge if a nominal bridge artifact is acceptable, otherwise Phase 2A-R4 full randomized grasp.
