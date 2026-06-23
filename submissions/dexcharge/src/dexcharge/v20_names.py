from __future__ import annotations

OPEN_LOOP = "V20OpenLoopInsertionBaseline"
SENSOR_BLIND_ABLATION = "V20SensorBlindProbeAblation"
TACTILE_PROBE = "V20PhysicalProbeController"

CONTROLLERS = (OPEN_LOOP, SENSOR_BLIND_ABLATION, TACTILE_PROBE)
NOSE_CHANNELS = ("left", "right", "top", "bottom", "key")

TERMINAL_STATES = {"SEAT_CONFIRMED", "ATTEMPT_FINISHED", "SAFE_WITHDRAW", "FAIL"}
