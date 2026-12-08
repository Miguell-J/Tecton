# Packaging and public interface

## Purpose

How Tecton is installed and imported, so that it can live in the same environment as other
packages and so that user code has one stable name to import from.

## Requirement: single import package (TEC-PKG-001)

Tecton shall install exactly one top-level import package, named `tecton`, containing the
subpackages `geom`, `optim`, `physics` and `utils`.

### Scenario: importing a subpackage
- Given Tecton is installed in a Python environment
- When user code runs `from tecton.physics.modules.diffusion import Diffusion`
- Then the import succeeds

### Scenario: no generic top-level names
- Given Tecton is installed in a Python environment and the `examples` folder is not on the path
- When user code looks up the top-level modules `geom`, `optim`, `physics` and `utils`
- Then none of them is provided by Tecton

## Requirement: behaviour unchanged by packaging (TEC-PKG-002)

A change of packaging shall not change any computed result.

### Scenario: baseline comparison
- Given the test outcomes recorded in `se/baseline/`
- When the full test suite runs after a packaging change
- Then every test that passed in the baseline passes
