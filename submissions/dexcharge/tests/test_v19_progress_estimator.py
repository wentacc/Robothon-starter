import unittest

from dexcharge.v19_probe_search import score_safe_observation


class V19ProgressEstimatorTest(unittest.TestCase):
    def test_progress_component_uses_safe_estimate_only(self):
        score = score_safe_observation({"estimated_progress_m": 0.002, "nose_touch": {}})
        self.assertGreater(score.progress_improvement, 0.0)
