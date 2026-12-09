"""Compare the example studies run with each preconditioner (change 0007, DR-0004).

Usage::

    gh run download <run id> -D artefacts
    python tools/compare_validation.py artefacts > comparison.md

Expects one folder per run named ``<case>--auto`` and ``<case>--diagonal``, each holding the
``*_summary.json`` written by the example. Reads only; runs nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _summary(folder: Path) -> dict[str, Any] | None:
    files = sorted(folder.glob("*_summary.json"))
    return json.loads(files[0].read_text(encoding="utf-8")) if files else None


def _numbers(data: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in data.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[prefix + key] = float(value)
        elif isinstance(value, dict):
            out.update(_numbers(value, f"{prefix}{key}."))
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = Path(argv[1])
    cases = sorted({p.name.rsplit("--", 1)[0] for p in root.iterdir() if p.is_dir() and "--" in p.name})
    lines = [
        "# Example studies with the multigrid and with the diagonal preconditioner",
        "",
        "| Study | Verdict, multigrid | Verdict, diagonal | Criteria that differ | Time, multigrid (s) "
        "| Time, diagonal (s) | Faster by |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    details = []
    verdicts_equal = True
    for case in cases:
        auto, diag = _summary(root / f"{case}--auto"), _summary(root / f"{case}--diagonal")
        if auto is None or diag is None:
            missing = "multigrid" if auto is None else "diagonal"
            lines.append(f"| {case} | {'no result' if auto is None else ''} | {'no result' if diag is None else ''} "
                         f"| the {missing} run left no summary | | | |")
            verdicts_equal = False
            continue
        verdict = lambda s: "accepted" if s.get("accepted") else "rejected"  # noqa: E731
        ca, cd = auto.get("acceptance", {}), diag.get("acceptance", {})
        differ = [k for k in sorted(set(ca) | set(cd)) if ca.get(k) != cd.get(k)]
        verdicts_equal &= auto.get("accepted") == diag.get("accepted") and not differ
        na, nd = _numbers(auto), _numbers(diag)
        ta = next((v for k, v in na.items() if "elapsed" in k), float("nan"))
        td = next((v for k, v in nd.items() if "elapsed" in k), float("nan"))
        lines.append(
            f"| {case} | {verdict(auto)} | {verdict(diag)} | {', '.join(differ) or 'none'} "
            f"| {ta:.0f} | {td:.0f} | {td / ta:.1f}x |"
        )
        rows = []
        for key in sorted(set(na) & set(nd)):
            if "elapsed" in key or key.startswith("manifest"):
                continue
            a, d = na[key], nd[key]
            scale = max(abs(a), abs(d))
            rel = 0.0 if scale == 0 else abs(a - d) / scale
            rows.append((rel, f"| {key} | {a:.6g} | {d:.6g} | {rel:.1e} |"))
        rows.sort(reverse=True)
        details += [
            "",
            f"## {case}",
            "",
            "| Quantity | Multigrid | Diagonal | Relative difference |",
            "| :--- | ---: | ---: | ---: |",
            *(row for _, row in rows),
        ]
    lines += ["", f"All verdicts and all acceptance criteria equal: **{'yes' if verdicts_equal else 'no'}**."]
    print("\n".join(lines + details))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
