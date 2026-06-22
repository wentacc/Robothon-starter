from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dexcharge import release


class ReleasePackagingTests(unittest.TestCase):
    def test_core_hash_validation_does_not_need_git_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            source = root / "src" / "behavior.py"
            source.parent.mkdir(parents=True)
            source.write_text("VALUE = 1\n", encoding="utf-8")
            expected = {
                "files": {
                    "src/behavior.py": {
                        "sha256": release._sha256(source),
                    }
                }
            }
            evidence.mkdir()
            expected_path = evidence / "CORE_BEHAVIOR_EXPECTED.json"
            expected_path.write_text(json.dumps(expected), encoding="utf-8")
            with mock.patch.object(release, "PROJECT_ROOT", root), mock.patch.object(release, "EVIDENCE_DIR", evidence), mock.patch.object(release, "CORE_EXPECTED_PATH", expected_path), mock.patch.object(release, "CORE_BEHAVIOR_FILES", ["src/behavior.py"]):
                result = release._core_behavior_validation()
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(result["git_history_required"])

    def test_registration_modes_support_placeholder_and_registered_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "registration.json").write_text(
                json.dumps({"uuid": "00000000-0000-0000-0000-000000000000"}),
                encoding="utf-8",
            )
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode()["registration_mode"], "placeholder_rc")
            registered = "-".join(["11111111", "2222", "4333", "8444", "555555555555"])
            (root / "registration.json").write_text(
                json.dumps({"uuid": registered}),
                encoding="utf-8",
            )
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode()["registration_mode"], "registered")


if __name__ == "__main__":
    unittest.main()
