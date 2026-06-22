import json
import unittest

from dexcharge.config import PROJECT_ROOT


class V19ProofLoadTest(unittest.TestCase):
    def test_v19_config_requests_eight_newton_proof_load(self):
        cfg = json.loads((PROJECT_ROOT / "configs" / "v19_autonomy_cell.json").read_text())
        self.assertEqual(cfg["proof_load"]["force_n"], 8.0)
        self.assertEqual(cfg["proof_load"]["expected_samples_at_dt_0p002"], 250)
