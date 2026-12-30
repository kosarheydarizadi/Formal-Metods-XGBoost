# Results index

All CSV outputs are under `Results/CSV/`; plots are under `Figures/`.

## Primary summaries

- `cross_dataset_experimental_summary.csv` — cross-dataset summary; use as the main high-level table.
- `final_method_comparison.csv` — method/runtime comparison reported by the project.
- `breast_cancer_robustness_summary.csv` — Breast Cancer verification summary.
- `spambase_final_verification_results.csv` — final Spambase per-sample verification output.
- `project_output_audit.csv` — records which expected outputs were found in the project export.

## Method-specific and diagnostic outputs

- `basic_vs_optimized_milp_comparison.csv`, `solver_runtime_comparison.csv` — MILP and solver comparisons.
- `abstraction_refinement_results.csv`, `final_abstraction_refinement_validation.csv`, `abstraction_refinement_runtime_comparison.csv`, `initial_abstraction_results.csv`, `ablation_study_summary.csv` — abstraction/refinement results and intermediate analysis.
- `corrected_cp_sat_batch_results.csv`, `cp_sat_batch_results.csv`, `cp_sat_vs_milp_validation.csv` — CP-SAT results and comparison. Prefer the corrected CP-SAT output where the file name explicitly identifies it as corrected.
- `random_attack_results.csv`, `random_attack_missed_samples_analysis.csv`, `milp_vs_random_attack_comparison.csv` — empirical random-search outputs and comparisons.
- `spambase_batch_milp_results.csv`, `spambase_feasible_retry_results.csv`, `spambase_model_selection.csv` — intermediate Spambase batch, retry, and model-selection outputs.

## Important interpretation

Intermediate and final files are both retained for transparency. Do not combine their rows as if they were independent final experiments. Random-search misses are not proofs of robustness. A solver result must be interpreted with its status and validation fields, not just its runtime.
