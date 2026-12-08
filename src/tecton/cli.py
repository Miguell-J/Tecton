"""Linha de comando: ``tecton run estudo.yaml`` e ``tecton check estudo.yaml`` (ICD-003)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Código de saída: 0 aceito ou válido, 1 estudo não aceito, 2 arquivo inválido."""
    parser = argparse.ArgumentParser(prog="tecton", description="Run a Tecton study file.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="validate the study file, run it and write the results")
    run.add_argument("file", type=Path)
    run.add_argument("--out", type=Path, default=None, help="output folder (default outputs/<name>)")
    run.add_argument("--quiet", action="store_true", help="do not print progress")
    check = commands.add_parser("check", help="validate the study file and print what it describes")
    check.add_argument("file", type=Path)
    args = parser.parse_args(argv)

    import jax

    # As EDPs são resolvidas em float64; precisa valer antes de qualquer array ser criado.
    jax.config.update("jax_enable_x64", True)
    from tecton.studyfile import StudyFileError, describe, load_study, run_study

    try:
        spec = load_study(args.file)
    except (StudyFileError, OSError) as err:
        print(f"tecton: {err}", file=sys.stderr)
        return 2
    if args.command == "check":
        print(describe(spec))
        return 0
    out = args.out if args.out is not None else Path("outputs") / spec.name
    command = ["tecton", *(sys.argv[1:] if argv is None else argv)]
    summary = run_study(spec, out, verbose=not args.quiet, command=command)
    if not args.quiet:
        print(f"results written to {out.resolve()}")
    return 0 if summary["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
