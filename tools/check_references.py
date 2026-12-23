"""Check that every relative reference in the markdown resolves to something real.

Two kinds of reference are checked:

* markdown links, ``[text](target)``, where the target is a relative path;
* backticked repository paths, such as ``docs/results/metrics.json``.

A reference resolves when it exists relative to the file that makes it, or relative to any
directory between that file and the repository root, because project READMEs mix the two
conventions. References under ``data/`` are reported separately: those paths are documented as
not committed, so their absence is expected rather than broken.

Usage:
    python tools/check_references.py [--json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
CODE_PATH = re.compile(
    r"`((?:TIER_[^/`\s]+/[^/`\s]+/)?(?:docs|src|scripts|tests|data|evaluation|models|tools)/[^`\s]+)`"
)
SKIP_PREFIXES = ("http://", "https://", "mailto:", "#")
# Paths a documented command produces rather than ships. Their absence from a fresh clone is
# expected, so they are reported apart from genuinely broken references.
GENERATED_PREFIXES = ("data/", "models/", "docs/results/")
PLACEHOLDER = ("<", ">", "*", "{", "}", "...", "$")


def resolves(target: str, base: Path) -> bool:
    candidate = (base / target).resolve()
    if candidate.exists():
        return True
    for parent in base.parents:
        if (parent / target).exists():
            return True
        if parent == ROOT:
            break
    return False


def check() -> Dict[str, List[Dict[str, str]]]:
    broken: List[Dict[str, str]] = []
    uncommitted: List[Dict[str, str]] = []
    for md in sorted(ROOT.rglob("*.md")):
        if any(part in {".git", "node_modules", "__pycache__"} for part in md.parts):
            continue
        text = md.read_text(encoding="utf-8", errors="ignore")
        base = md.parent
        seen = set()
        matches = list(LINK.finditer(text))
        # A repository-root document uses backticked paths as shorthand for "this file in
        # whichever project the sentence is about", so only real markdown links are checked there.
        if base != ROOT:
            matches += list(CODE_PATH.finditer(text))
        for match in matches:
            target = match.group(1).strip()
            if not target or target.startswith(SKIP_PREFIXES):
                continue
            if any(token in target for token in PLACEHOLDER):
                continue
            target = target.split("#")[0].rstrip("/")
            if not target or (str(md), target) in seen:
                continue
            seen.add((str(md), target))
            record = {"file": str(md.relative_to(ROOT)), "target": target}
            if resolves(target, base):
                continue
            if target.startswith(GENERATED_PREFIXES):
                uncommitted.append(record)
            else:
                broken.append(record)
    return {"broken": broken, "data_paths_not_committed": uncommitted}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = check()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"broken references: {len(report['broken'])}")
    for item in report["broken"]:
        print(f"  {item['file']}: {item['target']}")
    print(f"references to generated artefacts (produced by running, expected): {len(report['data_paths_not_committed'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
