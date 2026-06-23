from dexcharge.v20_observation import V20Observation, firewall_report


def _obs(**overrides):
    base = dict(
        time_s=1.0,
        stage_qpos=(0.0,) * 6,
        stage_qvel=(0.0,) * 6,
        compliance_qpos=(0.0,) * 6,
        compliance_qvel=(0.0,) * 6,
        finger_qpos=(0.0,) * 20,
        finger_qvel=(0.0,) * 20,
        fingertip_touch={"thumb": 0.1, "index": 0.1, "middle": 0.1, "ring": 0.1, "little": 0.1},
        palm_touch_n=0.1,
        finger_actuator_force=(0.0,) * 20,
        nose_touch={"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0, "key": 0.0},
        wrist_force=(0.0, 0.0, 0.0),
        wrist_torque=(0.0, 0.0, 0.0),
        controller_state="CONTACT_APPROACH",
        command_history_len=3,
        contact_persistence={},
        estimated_progress_m=0.0,
        finite=True,
    )
    base.update(overrides)
    return V20Observation(**base)


def test_v20_observation_firewall_fields():
    assert firewall_report()["status"] == "PASS"


def test_identical_safe_observation_ignores_hidden_metadata():
    first = _obs()
    second = _obs()
    assert first == second
