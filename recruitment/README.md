# Recruitment: microscopic dynamics

Continuation of the state diagram at kappa=2.50, N=1000, dt=0.01, from
original checkpoints at t=2000. Technical pilots cover 10 time units. The
exploratory microscopic cohort (`job_449903`) covers 100 time units and contains
24 selected active parents (eight per density: 0.94, 0.96, 0.98), spanning
initial active fractions. It is not a representative sample. A technical
pilot and an extended run with the same rho and seed share a trajectory:
never pool them as independent parents.

Raw data stay outside Git. Place a dataset in `data/<job_id>/` or set
`RECRUITMENT_DATA` to its absolute path. On Serafin, use the particular
`~/recruitment/microscopic_v1/job_<id>` folder (not all jobs together).

## Analysis order

1. `00_data_validation.ipynb`: check complete streams one realization at a
   time; write compact Parquet tables under `processed/<dataset>/`.
2. `01_activation_and_contraction.ipynb`: population turnover and conditional
   exposure-normalized rates; run 00 first.
3. `02_local_elongation_opportunities.ipynb`: exact pre-call geometry,
   inverse-inclusion-weighted opportunity estimates, local composition and
   polar component size; best-of-five orientation prediction.
4. `03_dynamic_generation_of_space.ipynb`: instantaneous opening/closure
   of angular windows after a focal deformation, at fixed surroundings.
5. `04_dynamic_selection_and_persistence.ipynb`: birth-episode survival,
   first observed polar membership versus contraction, mechanical tails,
   exact polar-order budget, uniform-removal null and request-time alignment.
6. `05_active_motion_and_propagation.ipynb`: focal advance, opportunities and
   subsequent birth orientations; frozen-center geometry diagnostics at
   the actual target sweep rank. These are not dynamical interventions.

Run the processing scripts from the `recruitment/` directory. The full job is
required for the report. The scripts' default output directories follow the
chosen dataset; see `--help` for custom paths. Do not mix smoke and full outputs.

```bash
export RECRUITMENT_DATA="$PWD/data/job_449903"
# Execute notebooks 00 and 01 in order.
python scripts/process_local_geometry.py --data "$RECRUITMENT_DATA"
# Execute notebook 02.
python scripts/process_dynamic_space.py --data "$RECRUITMENT_DATA"
# Execute notebook 03.
python scripts/process_dynamic_selection.py --data "$RECRUITMENT_DATA"
python scripts/process_selection_mechanisms.py --data "$RECRUITMENT_DATA"
python scripts/process_request_alignment.py --data "$RECRUITMENT_DATA"
# Execute notebook 04.
python scripts/process_active_propagation.py --data "$RECRUITMENT_DATA"
python scripts/process_propagation_events.py --data "$RECRUITMENT_DATA"
# Execute notebook 05.
```

## Report

`latex/recruitment.tex` summarizes the exploratory cohort. Export the eight
figures from the already executed notebooks (no raw data or recomputation):

```bash
python scripts/export_recruitment_figures.py
cd latex
pdflatex -interaction=nonstopmode -halt-on-error recruitment.tex
pdflatex -interaction=nonstopmode -halt-on-error recruitment.tex
```

The exporter is keyed to the executed notebook layout of commit `404f1dcce`.
If cells or outputs change, update the mapping rather than silently exporting
an unrelated figure. Re-execution without output storage is insufficient.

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
realization's full arrays can temporarily take >1 GB. Parent realizations are
the replication unit; cells, landmarks, episodes and focal-target links within
a parent are correlated. The current analyses do not establish the causal
effect of propulsion or organization.
