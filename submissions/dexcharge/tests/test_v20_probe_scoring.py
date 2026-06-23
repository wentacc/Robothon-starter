from dexcharge.v20_probe import score_candidate, stage_delta


def _agg(progress=0.0, force=1.0, left=0.03, right=0.03, top=0.03, bottom=0.03, grip=1.0):
    return {
        "estimated_progress_m": {"median": progress},
        "force_peak_n": {"max": force},
        "delta_torque_nm": {"median": 0.01},
        "nose_touch_median_n": {"left": left, "right": right, "top": top, "bottom": bottom, "key": 0.0},
        "grip_valid_fraction": grip,
    }


def test_improved_safe_observation_scores_higher():
    base = _agg(progress=0.0)
    improved = _agg(progress=0.002)
    assert score_candidate(improved, base) > score_candidate(base, base)


def test_force_and_grip_loss_penalize_score():
    base = _agg(progress=0.0)
    bad = _agg(progress=0.002, force=40.0, grip=0.0)
    assert score_candidate(bad, base) < score_candidate(_agg(progress=0.002), base)


def test_stage_delta_axes_are_separate():
    assert stage_delta("Y", 0.001).nonzero()[0].tolist() == [1]
    assert stage_delta("Z", 0.001).nonzero()[0].tolist() == [2]
    assert stage_delta("yaw", 1.0).nonzero()[0].tolist() == [5]
