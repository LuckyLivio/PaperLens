"""Confirm the process-local guard and a real loopback health response."""
import json
from pathlib import Path
import sys
import urllib.request


def main():
    probes = [
        ("socket.getaddrinfo", ("guard-check.invalid", 443, 0, 0, 0)),
        ("socket.connect", (None, ("192.0.2.1", 443))),
    ]
    blocked = []
    for event, args in probes:
        try:
            # Trigger the guard without making an external network call.
            sys.audit(event, *args)
        except PermissionError:
            blocked.append(event)
    if len(blocked) != len(probes):
        raise RuntimeError("PaperLens loopback guard did not block all synthetic events")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8765/api/health", timeout=5) as response:
        payload = json.load(response)
    report = {"synthetic_egress_audit_events_denied": blocked, "loopback_health": payload["status"]}
    Path("artifacts/offline_guard.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
