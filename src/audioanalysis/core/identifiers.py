"""Identifiers."""

from __future__ import annotations

import re


def safe_report_id(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-").lower()
    if not normalized:
        raise ValueError("Report id must contain at least one letter or number.")
    return normalized
