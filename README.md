# Oncostreams Model Analysis

Numerical validation and physical analysis of a computational model of
collective migration in glioma cells. The model couples mechanical interactions
to reversible morphological changes: round cells can elongate when their
surroundings permit, elongated cells self-propel, and mechanical opposition
can trigger contraction.

The simulator is developed separately in
[oncostreams](https://github.com/gonzaloangaut/oncostreams). This repository
contains the analysis notebooks, postprocessing tools, figures and research
reports.

## Start here

The analyses are arranged in the order in which the physical questions arise.
The reports are in Spanish; notebooks and code can be read independently.

| Stage | Question | Report |
| --- | --- | --- |
| [0. Preliminary validation](0_preliminary/) | How is the model defined, and are its numerical choices reliable? | [Model and units](0_preliminary/model/model_and_units.pdf) |
| [1. State diagram](1_state_diagram/) | Under what conditions does collective activity emerge? | [PDF](1_state_diagram/latex/state_diagram.pdf) · [TeX](1_state_diagram/latex/state_diagram.tex) |
| [2. Long-time dynamics](2_long_time_dynamics/) | What distinguishes persistent activity, recovery and extinction? | [PDF](2_long_time_dynamics/latex/long_time_dynamics.pdf) · [TeX](2_long_time_dynamics/latex/long_time_dynamics.tex) |
| [3. Recruitment](3_recruitment/) | How do local geometry, deformation, motion and orientational selection support recruitment? | [PDF](3_recruitment/latex/recruitment.pdf) · [TeX](3_recruitment/latex/recruitment.tex) |
| [4. Activity intervention](4_activity_intervention/) | What roles do propulsion and the contraction criterion play in sustaining collective organization? | [PDF](4_activity_intervention/latex/activity_intervention.pdf) · [TeX](4_activity_intervention/latex/activity_intervention.tex) |

Together, these studies investigate how a collective state can form, persist
and renew even while individual cells change phenotype. The state diagram
describes finite-time regimes; it does not by itself establish a thermodynamic
phase transition. Recruitment provides microscopic evidence and the controlled
activity interventions test the roles of two model ingredients.

## Preliminary validation

The numerical protocol is documented in:

- [Neighbor criterion](0_preliminary/neighbors/latex/neighbors.pdf)
- [Force regularization](0_preliminary/forces/latex/force_core_regularization.pdf)
- [Integration time step](0_preliminary/delta_t/latex/delta_t_validation.pdf)
- [Elongation proposals](0_preliminary/def_attempts/latex/def_attempts_validation.pdf)
- [Contraction-overlap safety](0_preliminary/xi_safe/latex/xi_safe_validation.pdf)

The production choices for these campaigns are `lambda_core = 1`,
`delta_t = 0.01`, `cell_max_def_attempts = 5`, and
`contraction_overlap_safety_ratio = 0.8`, with morphology updated once per
integration step. Campaign-specific control parameters, time horizons and
analysis conventions are given in the reports.

## Using the repository

- To review the results, start with the PDFs or open the saved notebooks;
  no simulation data are needed for this.
- To rerun the analysis, use the local analysis environment (NumPy, pandas,
  SciPy, Matplotlib, PyArrow, Pillow and Jupyter/IPython). The original
  simulation campaigns and their processed datasets must be available
  separately. The repository is not a self-contained copy of the CCAD archives.
- Place datasets in each stage's local `processed/` directory; follow its
  README and run its numbered notebooks in order. Begin with data validation.
  Do not count continuations or multiple intervention branches from the same
  parent as independent realizations.
- Shared raw-output reductions are in [scripts/processing/](scripts/processing/).
  Stage-specific analysis code lives under `src/` and `scripts/`.
- For the detailed recruitment and intervention reports, figure exporters
  read the executed notebook PNG outputs by stable cell tags. They do not
  rerun simulations. Keep these notebooks' outputs if regenerating the reports.

Compile the TeX reports from their respective `latex/` directories; the
relative figure paths refer to the adjacent `figures/` directory (for the
preliminary model report, see its own folder).

## Data and repository size

Raw trajectories, local processed datasets and generated OVITO files are
excluded from version control. The curated figures, compiled reports and
executed analysis notebooks are retained for review and figure reproduction.
Keep campaign data and backups outside Git.

## Status

The preliminary validation and the four physical-analysis stages above have
been completed for the campaigns described in the reports. These are research
reports and supporting analyses, rather than a published article. Further
campaigns (such as noise sensitivity, finite-size analysis or intermediate
interventions) can be designed if required by the physical questions or
subsequent review.
