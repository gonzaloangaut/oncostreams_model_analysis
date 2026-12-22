# State diagram

Study of the finite-time collective regimes in density and interaction
strength. The production grid contains 88 parameter points with 64
realizations per point, $N=1000$, and final time $T=2000$.
The late-time window is $1500\leq t\leq2000$.

[Research report (PDF)](latex/state_diagram.pdf) ·
[LaTeX source](latex/state_diagram.tex)

## Analysis order

| Notebook | Scope |
| --- | --- |
| [00](00_data_validation.ipynb) | Campaign coverage and data consistency |
| [01](01_temporal_analysis.ipynb) | Temporal behavior and late-time analysis |
| [02](02_state_diagram.ipynb) | State diagrams and collective observables |
| [03](03_spatial_atlas.ipynb) | Real-space configurations |
| [04](04_activity_and_extinction.ipynb) | Activity and extinction |
| [05](05_extinction_mechanism.ipynb) | Mechanical and deformation diagnostics |
| [06](06_cluster_definitions_visual.ipynb) | Visual definitions of spatial, polar and nematic clusters |
| [07](07_cluster_definitions_diagram.ipynb) | State diagrams for different cluster definitions |

## Local data and execution

Use the stage directory containing `.analysis-root`. The notebooks read the
combined Parquet tables in `processed/combined/`, with shared definitions in
`src/state_diagram.py`. If these tables already exist, run 00 first and then
the remaining notebooks; do not rebuild them unnecessarily.

If reconstructing the combined tables, the original processed campaigns are
needed. `scripts/import_legacy.py --old /absolute/path/to/legacy_state_diagram`
imports the old v1/v2/v3 dataset layout into `processed/campaigns/`.
Then run `python scripts/build_combined.py` from this stage directory. The
import does not modify the source campaign files. The state grid and all five
data families are checked by the builder.

The finite observation time matters: an active state at $T=2000$ need not
remain active indefinitely. The next report,
[long-time dynamics](../2_long_time_dynamics/), follows selected high-density
points beyond this horizon.
