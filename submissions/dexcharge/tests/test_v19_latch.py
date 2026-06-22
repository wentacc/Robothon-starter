import unittest

from dexcharge.v19_latch import latch_not_run_report


class V19LatchTest(unittest.TestCase):
    def test_latch_not_run_before_gate_r(self):
        self.assertEqual(latch_not_run_report("gate")["passive_latch_model"], "not-run")
