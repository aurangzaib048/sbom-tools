"""Offline checks of how a bundle is pinned and put together.

Run from the repository root:

    uv run --project licensedb pytest tests
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_no_override_holds_a_package_below_what_its_dependents_ask_for():
    """An override is there to raise a version, and nothing says when upstream has passed it."""

    def numbers(version: str) -> list[int]:
        return [int(part) for part in version.split(".")]

    lock = (ROOT / "bun.lock").read_text()
    for name, held in json.loads((ROOT / "package.json").read_text())["overrides"].items():
        asked = re.findall(rf'"{re.escape(name)}": "[\^~]?(\d+\.\d+\.\d+)"', lock)
        assert numbers(held) >= max(map(numbers, asked)), name
