from dexcharge.v20_controller import V20PhysicalProbeController


def test_v20_physical_controller_is_direct_class():
    assert V20PhysicalProbeController.controller_name == "V20PhysicalProbeController"
    assert V20PhysicalProbeController.executes_probe_motion is True
    assert V20PhysicalProbeController.uses_probe_scores is True
