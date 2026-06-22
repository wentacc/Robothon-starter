import unittest

from dexcharge.v19_observation import firewall_report


class V19ObservationFirewallTest(unittest.TestCase):
    def test_v19_observation_excludes_forbidden_fields(self):
        self.assertEqual(firewall_report()["status"], "PASS")
