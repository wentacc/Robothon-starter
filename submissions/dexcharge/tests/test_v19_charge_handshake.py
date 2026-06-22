import unittest

from dexcharge.v19_charge_handshake import charge_not_run_report


class V19ChargeHandshakeTest(unittest.TestCase):
    def test_charge_not_run_before_proof_load(self):
        self.assertEqual(charge_not_run_report("gate")["charge_pin_contacts"], "not-run")
