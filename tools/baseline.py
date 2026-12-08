"""Test-outcome baseline: evidence that a change did not alter verified behaviour.

Usage::

    python tools/baseline.py dump junit.xml > outcomes.txt
    python tools/baseline.py check se/baseline/tests-fast.txt outcomes.txt

``dump`` flattens a JUnit report into sorted ``<outcome> <test id>`` lines.
``check`` fails when a test that passed in the baseline is missing or no longer passes.
New tests are allowed; they are reported so the baseline can be extended on purpose.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def dump(report: Path) -> list[str]:
    rows = []
    for case in ET.parse(report).iter("testcase"):
        outcome = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                outcome = "failed"
                break
            if child.tag == "skipped":
                outcome = "skipped"
        rows.append(f"{outcome} {case.get('classname')}::{case.get('name')}")
    return sorted(rows)


def _read(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            outcome, test = line.split(" ", 1)
            out[test] = outcome
    return out


def check(baseline: Path, current: Path) -> int:
    base, now = _read(baseline), _read(current)
    regressions = [
        f"{test}: {now.get(test, 'missing')}"
        for test, outcome in base.items()
        if outcome == "passed" and now.get(test) != "passed"
    ]
    added = sorted(set(now) - set(base))
    print(f"baseline: {len(base)} tests, current: {len(now)}, new: {len(added)}")
    for test in added:
        print(f"  new  {test}")
    for row in regressions:
        print(f"  REGRESSION  {row}")
    return 1 if regressions else 0


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "dump":
        print("\n".join(dump(Path(argv[2]))))
        return 0
    if len(argv) == 4 and argv[1] == "check":
        return check(Path(argv[2]), Path(argv[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
