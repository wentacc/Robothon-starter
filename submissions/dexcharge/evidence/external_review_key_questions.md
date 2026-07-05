# DexCharge External Review Key Questions

## Architecture Decision

1. Is the persistent 4/17 research axis result better explained by a controller/search architecture limit than by the physical interlock itself?
2. Should Gate-R work continue, or should the project stop at the official 82.7 fallback and document the interlock as an experimental safety extension?
3. If continuing, what is the smallest non-incremental controller change likely to escape the pose-basin failure mode?

## Physical Mechanism

1. Does V41's classification, summarized in V42 forensics, support the current conclusion: insufficient X advance plus grip slip and lead-in jam dominate?
2. Are the V36 four-seat pins and key strip sufficient as a physical verifier, or is more hardware observability needed?
3. Are any V42-V45 recovery scores optimizing the wrong physical objective despite preserving false-seat safety?

## Evidence Integrity

1. Are the official first-score claims and later research claims clearly separated?
2. Are missing V41 compact files acceptable given the V42 forensics summary, or should an external reviewer require rerunning V41 diagnostics?
3. Is the V45 stop recommendation justified by the repeated 4/17 axis plateau and 0/10 quick grouped conversion?

## Requested Reviewer Output

Return one decision: `CONTINUE_GATE_R`, `ARCHITECTURE_PIVOT`, `RELEASE_INTERLOCK_FEATURE`, or `STOP_AND_KEEP_82_7`.

If the decision is `CONTINUE_GATE_R`, include the exact next experiment and the failure signature that would make it stop.
