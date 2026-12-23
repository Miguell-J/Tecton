# Capability specs

A spec states how one capability of Tecton behaves, scenario by scenario. It sits between the
system requirements in [`../se/requirements/`](../se/requirements/), which say what must hold,
and the code, which says how.

## Layout

```
specs/<capability>/spec.md
```

A spec is written when its capability is first changed through the change flow in
[`../changes/`](../changes/). Until then the capability is described by its requirements and by
the documents in `docs/`. This keeps the specs true: none is written from memory.

| Capability | Spec | Requirements |
| :--- | :--- | :--- |
| Packaging and public interface | [`packaging/spec.md`](packaging/spec.md) | TEC-PKG |
| Study file and command line | [`study-file/spec.md`](study-file/spec.md) | TEC-STF |
| Linear solvers and preconditioners | [`solvers/spec.md`](solvers/spec.md) | TEC-PRE |
| Flow and its couplings | [`flow/spec.md`](flow/spec.md) | TEC-FLW |
| Vibration | [`vibration/spec.md`](vibration/spec.md) | TEC-VIB |
| Geometry core | not yet written | TEC-GEO |
| Physics contract and modules | not yet written | TEC-PHY |
| Linear solvers and adjoint | not yet written | TEC-ADJ |
| Optimiser | not yet written | TEC-OPT |
| Topology constraints | not yet written | TEC-TOP |
| Export | not yet written | TEC-EXP |

## Format

```markdown
# <Capability>

## Purpose
One paragraph: what the capability is for.

## Requirement: <short name> (TEC-XXX-NNN)
The statement, using "shall".

### Scenario: <short name>
- Given <a starting state>
- When <something happens>
- Then <an observable result>
```

Every requirement in a spec carries the identifier of a system requirement. A behaviour with no
system requirement behind it is either missing from `se/requirements/system.yaml` or does not
belong in the spec. Every scenario names something a test can check.

A change does not edit a spec directly. It carries the new text of the affected requirements in
its own folder, and the spec is updated when the change is accepted.
