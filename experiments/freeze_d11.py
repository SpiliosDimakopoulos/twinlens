"""Stamp the frozen D11 so ``context_sweep.py --split test`` will run on a server without .git.

    python experiments/freeze_d11.py

Refuses unless the D11 section and the sweep code are committed, unmodified and on origin.
"""

from __future__ import annotations

import json
import subprocess

from context_sweep import FROZEN, ROOT, d11_section, frozen_hashes


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, encoding="utf-8"
    ).stdout.strip()


def main() -> None:
    files = ("DECISIONS.md", *FROZEN)
    if dirty := git("status", "--porcelain", "--", *files):
        raise SystemExit(f"not frozen, uncommitted changes:\n{dirty}")
    if d11_section(git("show", "HEAD:DECISIONS.md")) is None:
        raise SystemExit("not frozen: no '## D11.' section at HEAD")
    git("fetch", "-q", "origin")
    head = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", head):
        raise SystemExit("not frozen: HEAD is not on origin yet (push first)")
    stamp = {"commit": head, "date": git("show", "-s", "--format=%cI", head)}
    path = ROOT / "experiments" / "d11_stamp.json"
    path.write_text(json.dumps(stamp | {"sha256": frozen_hashes()}, indent=1), "utf-8")
    print(f"{path}: {stamp}")


if __name__ == "__main__":
    main()
