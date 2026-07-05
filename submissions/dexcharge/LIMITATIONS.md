# DexCharge Limitations

DexCharge preserves the first-score release behavior as the primary submitted result. The official evidence remains a free-body grasp benchmark plus a hand-held insertion pilot, not a claim of complete randomized insertion recovery.

Official release limitations:

- The extreme diagnostic axis stress result is 9/17, not 17/17.
- The randomized hand-held insertion evidence is an eight-seed pilot: tactile 7/8 versus open-loop 3/8.
- Tactile pilot seed 307 fails.
- The controller is a deterministic bounded sensor-conditioned hypothesis library, not a learned policy and not a general coordinate optimizer.
- The hand is a 20-DOF five-digit prismatic tactile prototype, not an anatomical hinge hand.
- There is no latch, unplug test, or post-insertion proof load.

Experimental physical interlock limitation:

- The passive four-seat-pin and key-strip interlock is a safety verifier, not yet a full recovery controller for all axis perturbations.
- Its offline combined calibration accepts 5/5 valid seats and has zero combined negative false positives, including zero wrong-key combined false positives.
- The experimental runtime recovery controller remained 4/17 on the unchanged axis stress suite.
- Near-seat pose capture remains unresolved.
- Development and holdout were not run for the experimental interlock controller.

The branch does not claim axis 17/17, development 30/32, or holdout success for the experimental interlock work.
