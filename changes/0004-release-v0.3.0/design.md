# 0004: Design

Same procedure as change 0002. The "Unreleased" section of the changelog becomes 0.3.0, the
version is set in `pyproject.toml` and `tecton.__version__`, PyYAML is added to
`constraints.txt` at the version CI installed, the tag `v0.3.0` goes on the commit whose CI run
is green, and gate G4 is recorded.
