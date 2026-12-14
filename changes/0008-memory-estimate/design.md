# 0008: Design

`src/tecton/estimate.py` asks the XLA compiler for the memory of the compiled function
(`memory_analysis`): temporaries, arguments and outputs. It is the measure already used by the 3D
scaling test (TEC-NUM-003), now available to a user.

What is estimated is one evaluation of the physics objective and its gradient with respect to
the density. The network and the optimiser are left out; they are small next to the physics on
the grids of interest. The number is therefore a floor, and the message says what it covers.

The device limit is what JAX reports for its default device (`memory_stats()["bytes_limit"]`). A
processor usually reports none; then the estimate is printed and the study starts. The refusal
only happens when both numbers are known.

Not in this change: an estimate of time. A time estimate needs one timed evaluation, that is, it
needs the study to start; it belongs with progress reporting.

Exit status 3 is new: the study was not started.
