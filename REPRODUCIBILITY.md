# Reproducibility notes

1. Use a Python environment compatible with the listed dependencies.
2. Open `Code/Complete_Notebook_Code.py` in Google Colab/Jupyter and execute the exported cells in their original order. This is a notebook export, not a standalone CLI program.
3. The code includes data-loading steps for scikit-learn Breast Cancer and UCI Spambase. Ensure the runtime has network access for the UCI download step.
4. Record the exact Python and package versions, random seeds, model hyperparameters, data split, perturbation bounds, solver backend, solver time limits, and numerical tolerances when reproducing results.
5. Compare newly generated outputs against the CSV files in `Results/CSV/`; do not overwrite the supplied results until the reproduction has been checked.

The supplied export does not include a verified `requirements` lockfile or a native `.ipynb` notebook.
