# User interface

Two prototypes, each one self-contained page: open it in a browser. The scene is drawn on the GPU
(WebGL 2). The geometry, the curves and the frequencies are simulated; the page says so in its top
bar.

| Version | File | State |
| :--- | :--- | :--- |
| 2 | `prototype/index.html` | approved by the project owner on 2026-12-08; superseded by version 3, kept as history |
| 3 | `studio-v3/index.html` | asked for and approved by the project owner on 2026-12-23 |

Version 3 is a light change of version 2. It keeps the CAE workbench: model tree, property grid with
units, technical-drawing annotations, mathematical symbols typeset as mathematics, convergence
curves, acceptance criteria and iteration log. What is new:

- The scene fills the window and the panels are glass over it, in a light and a dark theme that
  follow the system.
- An area for dynamics, for the 3D study: animated modes, spectrum with the group of close
  frequencies and the false mode, harmonic response of the full and of the reduced model, and the
  range in which the reduced one is trusted. **The engine does not compute any of this yet**; it is
  stage 7a in the roadmap.
- Standard views, a mode that shows only the scene (F) and a search over panels, fields and
  commands (Ctrl K).

The button "Exportar geometria" of version 2 did nothing and was left out; it returns when it works.

What comes next is in [`../se/ROADMAP.md`](../se/ROADMAP.md), block 5.
