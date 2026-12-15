#!/usr/bin/env python3
"""Regenerate the Python dependency table of docs/release/license-inventory.md.

Reads poetry.lock and queries PyPI for the license metadata of every pinned
package. Prints a markdown table to stdout; paste/replace it into the
"Python-Abhaengigkeiten" section of the inventory after each lock update.
Offline fallback: licenses fall back to "nicht deklariert" per package when
PyPI is unreachable.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    msg = "requires Python 3.11+ with tomllib; run via `poetry run python`"
    print(msg, file=sys.stderr)
    raise SystemExit(2)


def fetch_license(name: str, version: str) -> str:
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "release-audit"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            info = json.loads(resp.read().decode())["info"]
    except (urllib.error.URLError, json.JSONDecodeError):
        return "Abruffehler (PyPI)"
    lic = info.get("license_expression") or ""
    if not lic:
        for cls in info.get("classifiers", []):
            if cls.startswith("License ::") and "OSI" not in cls:
                lic = cls.split(" :: ")[-1]
                break
    if not lic:
        raw = " ".join((info.get("license") or "").split())
        if raw and len(raw) <= 50 and not raw.lower().startswith("copyright"):
            lic = raw
        elif raw.lower().startswith(("mit", "bsd", "apache")):
            lic = raw.split()[0].capitalize() + " (PyPI-Text)"
        else:
            lic = "offen (PyPI-Text pruefen)"
    return (lic or "nicht deklariert").strip()[:80]


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    lock_path = root / "poetry.lock"
    if not lock_path.is_file():
        print(f"missing {lock_path}", file=sys.stderr)
        return 2
    lock = tomllib.loads(lock_path.read_text())
    print("| Paket | Version | Gruppe | Lizenz (PyPI-Metadaten) |")
    print("| --- | --- | --- | --- |")
    for pkg in sorted(lock["package"], key=lambda p: p["name"].lower()):
        groups = ",".join(sorted(pkg.get("groups", [])))
        lic = fetch_license(pkg["name"], pkg["version"])
        print(f"| {pkg['name']} | {pkg['version']} | {groups} | {lic} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
