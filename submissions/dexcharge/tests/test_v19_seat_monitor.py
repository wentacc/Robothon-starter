import unittest

from dexcharge.v19_validate import _first_failure


class V19SeatMonitorTest(unittest.TestCase):
    def test_first_failure_reports_axis_gate(self):
        failure = _first_failure({"axis_17_of_17": False}, {"axis": {"axis_successes": 9, "axis_total": 17}})
        self.assertIn("9/17", failure)
