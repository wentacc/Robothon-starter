import unittest

from dexcharge.v19_render import main


class V19VideoTest(unittest.TestCase):
    def test_v19_video_skips_until_gate_c_passes(self):
        self.assertEqual(main(), 0)
