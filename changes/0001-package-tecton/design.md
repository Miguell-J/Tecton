# 0001: Design

## Layout

```
src/tecton/__init__.py
src/tecton/geom/      (was src/geom/)
src/tecton/optim/     (was src/optim/)
src/tecton/physics/   (was src/physics/)
src/tecton/utils/     (was src/utils/)
```

Files move with `git mv`, so history follows them.

## Mechanical rewrites

1. Imports in `src/`, `tests/`, `examples/` and `notebooks/`: `from <pkg>` becomes
   `from tecton.<pkg>` for the four packages.
2. Cross-references in docstrings and paths in documents: `src/<pkg>/` becomes
   `src/tecton/<pkg>/`.
3. `docs/SPEC_MATH.tex` and `docs/PLAN.md` are not touched: the first is the mathematical
   baseline, the second a historical plan.

## Distribution name

The import package is `tecton`, as decided. The name `tecton` on the Python Package Index
belongs to an unrelated product, so the distribution (the name used with `pip install`) cannot be
`tecton` if the project is ever published there. The distribution is named `tecton-engine`.
This is one line in `pyproject.toml` and can be changed at no cost before a first publication.

If that other product were installed in the same environment, both would claim the import name
`tecton`. This is recorded as a known limitation; avoiding it would mean a different import name,
which is the owner's call.

## Verification

- `tests/test_packaging.py` checks the two scenarios of TEC-PKG-001.
- The CI baseline comparison checks TEC-PKG-002: every test that passed at `v0.1.0-baseline`
  passes after the move.
- Lint and type checks pass.
