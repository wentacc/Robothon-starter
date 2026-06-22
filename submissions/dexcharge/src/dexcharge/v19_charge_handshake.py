from __future__ import annotations


def charge_not_run_report(reason: str) -> dict[str, object]:
    return {
        "status": "not-run",
        "charge_pin_contacts": "not-run",
        "charging_handshake_nominal": "not-run",
        "false_charge_confirmations": "not-run",
        "reason": reason,
    }
