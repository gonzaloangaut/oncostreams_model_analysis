# Recruitment: microscopic dynamics

Continuation of the state diagram at kappa=2.50, N=1000, dt=0.01, from
original checkpoints at t=2000. Technical pilots cover 10 time units; the
exploratory microscopic cohort covers 100 time units. The cohort is selected
across active initial fractions, not sampled representatively. A technical
pilot and an extended run with the same rho and seed share a trajectory:
never pool them as independent parents.

Raw data stay outside Git. For a local notebook, copy the small technical
pilot folder into `data/technical_pilot/`, or set `RECRUITMENT_DATA` to its
absolute path. On Serafin, use `~/recruitment/technical_pilot` or a particular
`~/recruitment/microscopic_v1/job_<id>` folder (not all jobs together).

1. `00_data_validation.ipynb` checks complete streams one realization at a
   time and writes compact Parquet tables under `processed/<dataset>/`.
2. `01_activation_and_contraction.ipynb` reports population turnover,
   exposure-normalized rates and proposal-level versus call-level success.
   Run 00 first. These summaries are exploratory, not independent-cell tests.

## Time conventions

Frame k is after movement k. The deformation sweep with index k is at
physical time (k-1)*dt, before movement k. Mechanical samples k are evaluated
on the post-deformation geometry, immediately before movement. A contraction
request at k uses the flag from mechanical sample k-1; that sample can be
unknown on the first step after a legacy checkpoint. Counts cover inclusive
integration steps. Plots use relative time since t=2000.

The microscopic files are float64, with full sweep permutations. No simulator
or pickle import is required for analysis. The validation reader is intended
for the fixed-N, two-shape, no-sleep protocol, not arbitrary model settings.
For longer runs memory is bounded to one realization at a time, but that
realization's full arrays can temporarily take >1 GB. The current notebooks
do not yet compute exact geometric opportunities, clusters or survival curves.
