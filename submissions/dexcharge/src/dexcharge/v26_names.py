from __future__ import annotations

OPEN_LOOP = "V26OpenLoopInsertionBaseline"
SENSOR_BLIND_ABLATION = "V26SensorBlindProbeAblation"
TACTILE_PROBE = "V26PhysicalProbeController"

CONTROLLERS = (OPEN_LOOP, SENSOR_BLIND_ABLATION, TACTILE_PROBE)
NOSE_CHANNELS = ("left", "right", "top", "bottom", "key")
SEAT_CHANNELS = ("upper_left", "upper_right", "lower_left", "lower_right")

TERMINAL_STATES = {"SEAT_CONFIRMED", "ATTEMPT_FINISHED", "SAFE_WITHDRAW", "FAIL"}
