# Recruitment: microscopic dynamics

Continuation of the state diagram at $\widetilde\kappa=2.50$, $N=1000$, $\Delta t=0.01$, from active checkpoints at $t=2000$. All six analysis notebooks use the combined 100-unit cohort: 24 original parents (`job_449903`) and 46 additional parents (`job_450653`), i.e. 24, 24 and 22 at densities 0.94, 0.96 and 0.98. These are selected active initial conditions, not an unbiased density ensemble. A technical pilot and an extended trajectory with the same density and seed are not independent parents.

## Analysis (downloaded compact data)

Run notebooks 00–05 in the directory `recruitment/`, in order, with the local analysis environment. The default dataset is `processed/combined_449903_450653`. To select another matching dataset set `RECRUITMENT_PROCESSED` to its absolute path. The hidden `.recruitment-root` marker identifies this directory. It must exist (create an empty marker if absent).

If the combined dataset has already been generated, **do not merge again**. Otherwise, after downloading `recruitment/processed/recruitment_expanded_job_450653` and placing the original processed tables in `recruitment/processed/job_449903`, run from the repository root:

```bash
python recruitment/scripts/combine_strengthened_recruitment.py
```

The merge validates provenance, matching analysis settings, identities, population balance and complete per-parent table counts for all seven microscopic stages. It does not rewrite either source. If the destination exists and a fresh merge is intended, choose a new `--output` and use the environment variable above. NumPy, pandas, Matplotlib, SciPy and a Parquet backend are required. The graph and angular-geometry implementations in `state_diagram/src` and `long_time_dynamics/src` remain part of the original repository.

1. `00_data_validation.ipynb`: integrity and exact population balance of the merged dataset (no raw processing).
2. `01_activation_and_contraction.ipynb`: total population fluxes and phenotype-exposure rates; distinguish net growth from turnover.
3. `02_local_elongation_opportunities.ipynb`: weighted observed success, exact feasible angular windows, local density and composition, component-size context; controls and winning-angle calibration follow the main results.
4. `03_dynamic_generation_of_space.ipynb`: instantaneous geometry at fixed surroundings; opening/closure by sector and susceptibility; selected observed examples.
5. `04_dynamic_selection_and_persistence.ipynb`: birth orientation and episode persistence, first observed incorporation vs contraction, current-size-dependent risk, mechanical tails and order budget, selective removal; optional observed orientation examples.
6. `05_active_motion_and_propagation.ipynb`: active transport and further opportunities; directional propagation and frozen-center geometry at the actual target rank. This geometric comparison is not a no-propulsion intervention.

The illustrations in 03, 04 and 05 use the original raw files, by default `data/job_449903`, or set `RECRUITMENT_RAW_EXAMPLES`. If raw files are absent only the examples are skipped; all quantitative analyses use the 70-parent compact data. If a raw directory is present but inconsistent with the data, validation errors are intentional. The 04 examples use exact focal-rank reconstruction and explicitly validate the original nearest E reference and angular separation. They are selected illustrations, not independent observations or tests of outcome.

## Raw preprocessing (only if regenerating data)

The previous raw-data-generating notebook is preserved at `preprocessing/00_prepare_raw_data.ipynb`. It is **not** part of the analysis sequence above. On Serafín use the specific `~/recruitment/microscopic_v1/job_<id>` directory, rather than all jobs together. Set `RECRUITMENT_DATA` to the original raw job (default `data/job_449903`) and execute the preprocessing notebook. For a fresh original-cohort reduction, run the processing scripts from `recruitment/`, as before:

```bash
export RECRUITMENT_DATA="$PWD/data/job_449903"
# Execute preprocessing/00_prepare_raw_data.ipynb first.
python scripts/process_local_geometry.py --data "$RECRUITMENT_DATA"
python scripts/process_dynamic_space.py --data "$RECRUITMENT_DATA"
python scripts/process_dynamic_selection.py --data "$RECRUITMENT_DATA"
python scripts/process_selection_mechanisms.py --data "$RECRUITMENT_DATA"
python scripts/process_request_alignment.py --data "$RECRUITMENT_DATA"
python scripts/process_active_propagation.py --data "$RECRUITMENT_DATA"
python scripts/process_propagation_events.py --data "$RECRUITMENT_DATA"
```

Do not mix smoke-test and full outputs. For the expanded cohort use the previously supplied CCAD campaign, then combine the two processed datasets.

## Report and figure selection

The current `latex/recruitment.tex` and `scripts/export_recruitment_figures.py` still describe the old layout and original cohort. **Do not run the legacy figure exporter on the new notebooks.** A dedicated export mapping and updated report will follow after successful user-side execution. Important plotting cells have persistent `rec_*` notebook metadata tags to identify them after changes in cell positions or display outputs.

Planned figure groups from our review (final panel assembly after re-execution):

| Notebook | Main evidence |
|---|---|
| 01 | Population fluxes; phenotype-exposure rates |
| 02 | Observed local composition; window existence and width; local density overlay; fixed neighbour count; component-size context |
| 03 | Opening/closure incidence and susceptible-neighbour probabilities together; real-space deformation examples |
| 04 | Birth episode survival and observed incorporation; current-size risk (age control complementary); mechanical typical opposition and tails; order budget; selective contraction vs random reference; observed birth orientation examples |
| 05 | Enabled/disabled opportunities due to focal translation; directional propagation; frozen-center birth geometry; selected real-space trajectories |

Additional tables and useful sensitivity checks remain in the notebooks. The report will not reproduce all diagnostic figures. The fixed-neighbour-count matched-composition plot is a possible additional panel, not yet committed to the report.

## Time conventions and limitations

Frame k is after movement k. The deformation sweep with index k is at physical time `(k-1)*dt`, before movement k. Mechanical samples k are evaluated on the post-deformation geometry before movement. A contraction request at k uses the flag from mechanical sample k-1; that sample can be unknown on the first step after a legacy checkpoint. Counts cover inclusive integration steps. Plots use relative time since t=2000. The compact data validate the fixed-N, binary-shape, no-sleep protocol, not arbitrary simulation settings.

The angular opportunity $q$ is an exact-geometry diagnostic (numerical angular interval boundaries); it is not an added model rule. The five uniform random proposals and minimum-overlap choice are unchanged. The closure/balance of phenotype transition fluxes is a bookkeeping identity; a predictive model would require estimating the rates as functions of the relevant state variables. The parent realization is the replication unit. Cells, landmarks, episodes and focal-target links within a parent are correlated. These observational recruitment results do not by themselves prove causal effects of propulsion or cluster membership.
