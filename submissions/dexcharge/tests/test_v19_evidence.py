import unittest

from dexcharge import v19_names


class V19EvidenceTest(unittest.TestCase):
    def test_v19_has_three_controller_family_members(self):
        self.assertEqual(len(v19_names.CONTROLLERS), 3)
        self.assertIn(v19_names.TACTILE_PROBE, v19_names.CONTROLLERS)
