"""Linha de comando: ``tecton run estudo.yaml`` e ``tecton check estudo.yaml`` (ICD-003)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Código de saída: 0 aceito ou válido, 1 estudo não aceito, 2 arquivo inválido,
    3 estudo não iniciado porque a estimativa de memória excede o dispositivo."""
    parser = argparse.ArgumentParser(prog="tecton", description="Run a Tecton study file.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="validate the study file, run it and write the results")
    run.add_argument("file", type=Path)
    run.add_argument("--out", type=Path, default=None, help="output folder (default outputs/<name>)")
    run.add_argument("--quiet", action="store_true", help="do not print progress")
    run.add_argument("--no-estimate", action="store_true", help="skip the memory estimate")
    run.add_argument(
        "--force", action="store_true", help="start even if the estimate exceeds the device memory"
    )
    check = commands.add_parser("check", help="validate the study file and print what it describes")
    check.add_argument("file", type=Path)
    check.add_argument("--estimate", action="store_true", help="also print the memory estimate")
    args = parser.parse_args(argv)

    import jax

    # As EDPs são resolvidas em float64; precisa valer antes de qualquer array ser criado.
    jax.config.update("jax_enable_x64", True)
    from tecton.studyfile import StudyFileError, describe, estimate_study, load_study, run_study

    try:
        spec = load_study(args.file)
    except (StudyFileError, OSError) as err:
        print(f"tecton: {err}", file=sys.stderr)
        return 2
    if args.command == "check":
        print(describe(spec))
        if args.estimate:
            print(estimate_study(spec).describe())
        return 0
    if not args.no_estimate:
        estimate = estimate_study(spec)
        if not args.quiet:
            print(estimate.describe())
        if estimate.exceeds and not args.force:
            print(
                "tecton: not started: the memory estimate exceeds the device limit "
                "(use a coarser grid, or --force to start anyway)",
                file=sys.stderr,
            )
            return 3
    out = args.out if args.out is not None else Path("outputs") / spec.name
    command = ["tecton", *(sys.argv[1:] if argv is None else argv)]
    summary = run_study(spec, out, verbose=not args.quiet, command=command)
    if not args.quiet:
        print(f"results written to {out.resolve()}")
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
