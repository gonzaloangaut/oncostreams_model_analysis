# Long-time dynamics

Continuation of four state-diagram points at interaction strength 2.5 and
densities 0.94, 0.96, 0.98 and 1.00, with 64 realizations per point to
$T=10000$. The aim is to distinguish persistence, recovery and delayed
extinction, and examine the association between activity and collective
organization.

[Research report (PDF)](latex/long_time_dynamics.pdf) ·
[LaTeX source](latex/long_time_dynamics.tex)

## Analysis order

| Notebook | Scope |
| --- | --- |
| [00](00_data_validation.ipynb) | Extended-campaign data and continuity checks |
| [01](01_activity_and_extinction.ipynb) | Persistence, activity and extinction |
| [02](02_extinction_and_recovery.ipynb) | Microscopic examples and recovery trajectories |
| [03](03_collective_feedback.ipynb) | Association of collective organization and activity |
| [04](04_elongation_opportunities.ipynb) | Elongation opportunities and local geometry |

## Local data and execution

Use the stage directory containing `.longtime-root`. Extract the extended
campaign's processed archive into `processed/` before executing notebook 00.
The expected dataset families (order, motion, deformation, overlap, clusters
and local order) and their relative Parquet paths are defined in
`src/long_time.py`. Additional snapshot data are needed for the geometric
examples; see the validation and analysis cells for their input checks.

The angular-opportunity analysis reuses the cluster implementation from
[`../1_state_diagram/src/`](../1_state_diagram/src/). The optional OVITO
selection can be exported on the cluster with `scripts/export_ovito_selection.py`
using `ovito_selection.csv` and the corresponding raw campaign directory.

The observed feedback motivates the subsequent
[recruitment analysis](../3_recruitment/), which investigates the microscopic
opportunities for elongation, incorporation and persistence. Associations
with collective structure are not in themselves causal intervention results.
