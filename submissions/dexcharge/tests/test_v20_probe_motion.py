from dexcharge.v20_validate import _probe_integrity


def _row(axis="Y"):
    base = [0.0] * 6
    neg = base.copy()
    pos = base.copy()
    idx = {"Y": 1, "Z": 2, "roll": 3, "pitch": 4, "yaw": 5}[axis]
    neg[idx] = -0.001
    pos[idx] = 0.001
    aggregate = {"sample_count": 6, "force_peak_n": {"max": 1.0}, "grip_valid_fraction": 1.0}
    return {
        "axis": axis,
        "negative_target": neg,
        "baseline_target": base,
        "positive_target": pos,
        "measured_stage_qpos": {
            "negative_qpos": neg,
            "baseline1_qpos": base,
            "positive_qpos": pos,
            "baseline2_qpos": base,
        },
        "negative_sensor_aggregate": aggregate,
        "baseline_sensor_aggregate": aggregate,
        "positive_sensor_aggregate": aggregate,
        "physical_probe_commanded": True,
        "physical_probe_reached": True,
    }


def test_probe_integrity_requires_physical_reach_and_return():
    report = _probe_integrity([_row("Y")])
    assert report["status"] == "PASS"


def test_probe_integrity_rejects_missing_return():
    row = _row("Z")
    row["measured_stage_qpos"].pop("baseline2_qpos")
    report = _probe_integrity([row])
    assert report["status"] == "FAIL"
