from dexcharge.v20_names import OPEN_LOOP, SENSOR_BLIND_ABLATION, TACTILE_PROBE


def test_only_tactile_controller_may_claim_seat():
    assert TACTILE_PROBE.endswith("PhysicalProbeController")
    assert OPEN_LOOP != TACTILE_PROBE
    assert SENSOR_BLIND_ABLATION != TACTILE_PROBE
