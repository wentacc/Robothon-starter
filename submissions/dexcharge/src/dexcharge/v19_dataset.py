from __future__ import annotations

import json

from .config import PROJECT_ROOT


def main() -> int:
    payload = {
        "status": "not-run",
        "reason": "Gate C did not pass; no V19 demonstration dataset generated",
    }
    path = PROJECT_ROOT / "evidence" / "v19_dataset_schema.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
