from __future__ import annotations

OPEN_LOOP = "V29OpenLoopInsertionBaseline"
SENSOR_BLIND_ABLATION = "V29SensorBlindProbeAblation"
TACTILE_PROBE = "V29PhysicalProbeController"

CONTROLLERS = (OPEN_LOOP, SENSOR_BLIND_ABLATION, TACTILE_PROBE)
NOSE_CHANNELS = ("left", "right", "top", "bottom", "key")
SEAT_CHANNELS = ("upper_left", "upper_right", "lower_left", "lower_right")
SEAT_PIN_CHANNELS = ("upper_left", "upper_right", "lower_left", "lower_right")
KEY_INTERLOCK_CHANNEL = "key"
PIN_CHANNELS = (*SEAT_PIN_CHANNELS, KEY_INTERLOCK_CHANNEL)

TERMINAL_STATES = {"SEAT_CONFIRMED", "ATTEMPT_FINISHED", "SAFE_WITHDRAW", "FAIL"}
