from __future__ import annotations


def latch_not_run_report(reason: str) -> dict[str, object]:
    return {
        "status": "not-run",
        "passive_latch_model": "not-run",
        "bilateral_latch_nominal": "not-run",
        "latch_negative_controls": "not-run",
        "reason": reason,
    }
