# 0002: Design

- `constraints.txt` is the `pip freeze` of the CI run that recorded the baseline
  (`se/baseline/environment.txt`), without the project itself. CI installs with
  `-c constraints.txt` on every push.
- The weekly scheduled CI run installs without constraints. It is the drift detector: when it
  fails and the pushed runs pass, a new dependency release is the cause.
- `constraints.txt` describes Linux with Python 3.13, the CI platform. It is a record of a
  verified environment, not a promise for other platforms.
- The version is set in `pyproject.toml` and in `tecton.__version__`.
- The tag `v0.2.0` is placed on the commit whose CI run is green, and gate G4 is recorded in
  `se/reviews/`.
