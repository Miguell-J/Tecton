# Study file and command line

## Purpose

A study is stated as data, in physical units, and run by one command. The same file is what the
user interface will edit. Interface definition: [ICD-003](../../se/icd/ICD-003-study-file.md).

## Requirement: validation names the key (TEC-STF-001)

A study file with an unknown key, a missing required key or a value of the wrong type shall be
rejected with a message that names the key by its path.

### Scenario: unknown key
- Given a valid study file
- When the key `physics.elasticity.material.density` is added
- Then loading fails and the message contains `material.density`

### Scenario: missing key
- Given a valid study file
- When `domain.cells` is removed
- Then loading fails and the message contains `domain.cells`

## Requirement: the solve is independent of the physical scale (TEC-STF-002)

The dimensionless problem handed to the solver shall depend only on the shape of the study, not
on its physical size, stiffness or load magnitude.

### Scenario: the same beam a thousand times larger
- Given a study and a copy with every length multiplied by 1000, a different Young's modulus and
  a different load magnitude
- When both are built
- Then the grid, the load array and the support mask are identical, and only the reference
  scales differ

## Requirement: equivalence with the script (TEC-STF-003)

A study file that states the same study as an example script shall give the same dimensionless
result as the script, and its SI result shall be the dimensionless result times the reference
scale.

### Scenario: the MBB beam in miniature
- Given the miniature MBB study as a file and `examples/ex02_mbb_beam_2d.py` at its miniature preset
- When both run with the same seed
- Then final compliance, volume fraction and number of solid components agree

## Requirement: every result names what produced it (TEC-STF-004)

The summary written by a study-file run shall record the format version, the code version, the
dependency versions, the seed and the command.

### Scenario: reading a summary
- Given a finished run of a study file
- When the summary is read
- Then `format`, `manifest.tecton`, `manifest.packages`, `manifest.seed` and `manifest.command` are present

## Requirement: command line exit status (TEC-STF-005)

`tecton check` shall exit with status 0 for a valid file and 2 for an invalid one, printing the
reason on the error stream.

### Scenario: an invalid file
- Given a study file whose `domain.cells` has the wrong length
- When `tecton check` runs on it
- Then the exit status is 2 and the error stream names `domain.cells`

## Requirement: memory estimate before a study starts (TEC-OPS-001)

`tecton run` shall print, before the study starts, an estimate of the memory needed by one physics
evaluation with its gradient, and shall not start the study when that estimate exceeds the memory
limit reported by the device, unless it is told to.

### Scenario: a device that is too small
- Given a study file and a device that reports a limit of 1 KiB
- When `tecton run` is called without `--force`
- Then the exit status is 3, the error stream says the study was not started, and no output is written

### Scenario: the estimate grows with the grid
- Given the same study on a 24 x 8 and on a 48 x 16 grid
- When the estimate is computed for each
- Then the second is larger
