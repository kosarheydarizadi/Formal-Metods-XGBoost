# Robustness Verification of XGBoost Models

**Course:** Formal Methods  
**Instructor:** استاد ملانژاد  
**Team:** اسما مدادی، کوثر حیدری زادی، روژینا نوری، سحر شکری

## Project overview

This project studies local prediction robustness of gradient-boosted tree models under bounded input perturbations. The repository contains the exported Python/Colab code, experiment CSV files, plots, and the final presentation.

The reported work includes MILP-based verification, abstraction/refinement analysis, CP-SAT experiments, and random search as an empirical baseline. Random search is not a formal proof method: failing to find a counterexample does not establish robustness. The SAT/PySAT implementation is not reported as a completed, validated end-to-end verification pipeline.

## Repository contents

- `Code/` — exported notebook-cell Python code.
- `Results/CSV/` — per-sample results, comparisons, summaries, and intermediate outputs.
- `Figures/` — result plots.
- `Presentation/` — final 25-slide presentation.
- `docs/` — dataset, result-index, and reproducibility notes.

## Datasets and reported scope

- **Breast Cancer Wisconsin:** 30 features; the reported verification summary covers 114 test samples.
- **UCI Spambase:** 57 features; 200 selected samples from the 921-sample test split were included in the reported MILP verification.

See `docs/DATASETS.md` for dataset provenance and scope.

## Selected reported results

The following values are taken from `Results/CSV/cross_dataset_experimental_summary.csv`:

| Dataset | Evaluated samples | Features | Trees | Robust | Non-robust | Solver | Runtime (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| Breast Cancer Wisconsin | 114 | 30 | 50 | 69 | 45 | SCIP MILP | 6.1336 |
| Spambase | 200 | 57 | 200 | 0 | 200 | SCIP MILP | 1729.84 |

These results apply only to the tested models, samples, perturbation bounds, and solver settings. They should not be generalized to all samples or all XGBoost models.

### Optimization and random-search details

- `basic_vs_optimized_milp_comparison.csv` reports a mean of 363 leaf variables for Basic MILP and approximately 111.32 for Optimized MILP. This corresponds to a reduction of approximately 69.33%. The corresponding reported total runtimes are 22.0493 s and 6.1336 s.
- `random_attack_results.csv` records 40 successful random attacks and 74 runs that did not find an attack across 114 samples. In the comparison against MILP, 45 samples were classified as non-robust; random search found counterexamples for 40 of those and missed 5. A missed random-search counterexample is not evidence of robustness.
- `spambase_final_verification_results.csv` contains 200 validated records: 199 solver statuses are `OPTIMAL` and one is `FEASIBLE`. All 200 records have a `NON_ROBUST` verdict in that output.

## Code and reproducibility

`Code/Complete_Notebook_Code.py` is an exported notebook-cell sequence, not a cleaned standalone Python package. It preserves the original cell order and includes notebook/Colab-specific operations such as `get_ipython()` and display utilities. It is intended to be inspected and run in Google Colab/Jupyter, in cell order, after reviewing the setup and data-loading cells. Adaptation may be needed outside that environment.

`requirements.txt` lists the principal third-party packages used in the project. Exact versions are not pinned because a verified environment lockfile was not included in the supplied materials.

## Limitations

- Only two datasets are represented.
- Spambase verification covers 200 selected test samples, not the full 921-sample test split.
- Random search is empirical and cannot prove robustness.
- The PySAT/SAT implementation is not claimed as a completed, validated end-to-end verification pipeline.
- Results depend on the trained model, preprocessing, perturbation bounds, solver configuration, numerical precision, and time limits.
- Intermediate and final CSV files are both retained. Refer to `docs/RESULTS_INDEX.md` and the filenames containing `final` or `corrected` when selecting primary outputs; do not combine intermediate and final rows as independent experiments.
