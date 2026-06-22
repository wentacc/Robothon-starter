import unittest

from dexcharge.v19_probe_search import planned_probe_sequence, score_safe_observation


class V19ProbeSearchTest(unittest.TestCase):
    def test_probe_sequence_has_separate_axes(self):
        cfg = {
            "probe_search": {
                "translation_scales_m": [0.0005, 0.001, 0.002],
                "rotation_scales_deg": [0.5, 1.0, 2.0],
                "minimum_improvement_margin": 0.04,
            }
        }
        axes = [row["axis"] for row in planned_probe_sequence(cfg)]
        self.assertEqual(axes, ["Y", "Y", "Y", "Z", "Z", "Z", "roll", "roll", "roll", "pitch", "pitch", "pitch", "yaw", "yaw", "yaw"])


    def test_probe_score_penalizes_grip_loss(self):
        ok = score_safe_observation({"grip_valid": True, "nose_touch": {"left": 0.1, "right": 0.1}})
        bad = score_safe_observation({"grip_valid": False, "nose_touch": {"left": 0.1, "right": 0.1}})
        self.assertGreater(ok.total, bad.total)
