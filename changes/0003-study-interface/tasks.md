# 0003: Tasks

## Slice A

- [x] Move the study assembly to `src/tecton/study.py`, unedited
- [x] `examples/common.py` sets up the script environment and re-exports the names
- [x] CI green, no regression against the baseline

## Slice B

- [x] `tecton.manifest`; manifest and format version in the summary of every study-file run
- [x] Update ICD-002
- [ ] Manifest in the summaries of the six example scripts (left out on purpose: it would edit the
      baseline scripts; to be done when they are replaced by study files)

## Slice C

- [x] Requirements TEC-STF-001 to 005, spec `specs/study-file/`, ICD-003
- [x] Schema and loader; reference scales by DR-0003, alternative B
- [x] `tecton run`, `tecton check`
- [x] Study file for the MBB beam (`examples/studies/mbb-beam.yaml`) with an equivalence test
- [ ] Study files for diffusion, flow and coupled studies: not in format version 1 (ICD-003, known limits)
- [x] CI green, no regression against the baseline, matrix without gaps

## Evidence

Slice A: CI run 48092109428 on commit f820a59, 2026-12-08. Lint, type check, fast and slow tests and
the requirements verification matrix passed; no regression against `v0.1.0-baseline`. A first
push (5a9544f) failed the type check on the annotation of one constant, corrected in f820a59.

Slices B and C: CI run 48099143378 on commit b326e37, 2026-12-08. All four jobs passed; no
regression against the baseline; the matrix has no gap. The equivalence test
(`tests/test_studyfile.py::test_study_file_reproduces_the_example_script`) passed: the study file
and `examples/ex02_mbb_beam_2d.py` give the same dimensionless compliance to a relative 1e-9. A
first push (bc227bc) failed: YAML reads the key `on` as a boolean. The key was renamed to `at`
and the reader now rejects non-text keys with an explanation.
