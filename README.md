# Online Shopping Purchase Intention Prediction

K-Nearest Neighbours vs. Decision Tree classification on the UCI Online Shoppers Purchasing Intention dataset (12,330 browsing sessions): which sessions end in a purchase? The project covers data auditing, EDA, a leakage-aware evaluation protocol, model selection by cross-validated purchase-class F1, and sensitivity analyses (without `PageValues`, and duplicate-aware grouped splits).

**Headline result:** the Decision Tree clearly outperforms KNN (test F1 0.646 vs 0.468, ROC-AUC 0.918 vs 0.732), but most of its signal comes from `PageValues`, whose availability at prediction time is unverified. See the audit sections below.

**Deliverables:** executable notebook, PDF report (`report/Final_Report.pdf`) and slide deck (`presentation/Presentation.pptx`).

## Dataset and provenance

**Online Shoppers Purchasing Intention Dataset**, Sakar, C. and Kastro, Y. (2018).

- [Official UCI dataset page](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- [Dataset DOI](https://doi.org/10.24432/C5F88Q)
- [Original downloadable archive](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip)
- License: **CC BY 4.0**.
- The included CSV is extracted unchanged from the official archive. No synthetic data is used.
- SHA-256: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`.

The CSV contains **12,330 rows and 18 columns**: 17 predictors plus `Revenue`. There are 1,908 purchases (15.47%), no missing cells, and 125 exact duplicate rows after their first occurrence. All rows remain. Ten predictors are numeric and seven are categorical by meaning, including integer category codes.

Identical aggregate measurements may represent distinct sessions. The 125 excess occurrences belong to **76 duplicate groups containing 201 rows** (largest group: 14). Identical predictor records have consistent target labels in every group. In the original split, 29 test records across 22 groups match training records, all non-purchases. The audit below tests this limitation without deleting rows. No trustworthy timestamps or user IDs are available for genuine temporal/user-group validation.

## Experimental design

- Positive class: `Revenue=True`, encoded as 1.
- Stratified 80/20 split with `random_state=42`: 9,864 training and 2,466 held-out sessions.
- Predictor-outcome EDA uses training rows only.
- Both algorithms use the same five shuffled, stratified training folds with seed 42.
- Both use pipeline-contained one-hot encoding (`handle_unknown='ignore'`).
- KNN standardizes numeric predictors; the tree leaves numeric predictors unscaled.
- KNN grid: `n_neighbors=[3, 5, 7, 11]`; uniform voting and Euclidean distance.
- Tree grid: `max_depth=[3, 5, 7, None]`, `min_samples_leaf=[1, 5, 20]`; Gini impurity.
- Hyperparameter and algorithm preference use **purchase-class F1 on training CV only**.
- The default class prediction rule is used; no threshold tuning, resampling or extra classifiers.
- The held-out test sample is evaluated after both configurations are frozen.

## Actual results

| Model | Selected configuration | CV F1 (mean ± fold SD) | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| KNN | `n_neighbors=3` | 0.4894 ± 0.0156 | 0.8617 | 0.5792 | 0.3927 | 0.4680 | 0.7317 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=20` | 0.6464 ± 0.0320 | 0.8994 | 0.7107 | 0.5916 | 0.6457 | 0.9178 |

**Decision Tree is preferred by training CV F1** and also performs better on the reported test measures. No statistical significance claim follows from a single split. Fold SD is descriptive, not a confidence interval.

Confusion matrices, with rows = actual [no purchase, purchase] and columns = predicted [no purchase, purchase]:

```text
KNN:             [[1975, 109],
                  [ 232, 150]]

Decision Tree:   [[1992,  92],
                  [ 156, 226]]
```

The all-negative arithmetic reference has 84.51% test accuracy and zero purchase recall/F1. It is not a third fitted model. The selected tree has depth 5 and 31 leaves. PageValues contributes 78.74% of its impurity importance. Importance is predictive rather than causal, and may favour features with many split points.

**Interpretation limit:** PageValues is transaction-related. Its construction and availability at the intended prediction time need auditing, as do full-session totals. Pipeline isolation prevents preprocessing leakage but cannot establish that source features are safe for early-session prediction. These results are an offline comparison, not validated operational revenue gains.

## Independent technical audit

**A: original features** is the unchanged main experiment above. An independent reconstruction fitted both searches directly from the raw CSV, reproducing every original test prediction and probability. Accuracy, precision, recall and F1 were also recalculated from raw confusion counts, and ROC-AUC from tied probability ranks, without using the notebook's metric calculations.

**B: without PageValues** removes only that field, reuses A's exact train/test indices and five CV folds, and retunes each algorithm on training rows using the original grids and F1 criterion.

**C: duplicate-aware, all features** retains all 12,330 rows. Unique exact-predictor groups are split 80/20 with seed 42 and group-level target stratification, then all group members follow that assignment. Five shuffled stratified group CV folds prevent identical predictors crossing validation boundaries. Both algorithms share C's folds and grids. C has **9,861 training / 2,469 test sessions**, with **1,526 / 382 purchases** and zero exact-group overlap. It is an exact-record sensitivity check, not a reconstruction of user identity. Different holdout membership means A-to-C differences also reflect split variation.

| Experiment | Model | CV F1 | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| A: original | KNN | 0.4894 | 0.8617 | 0.5792 | 0.3927 | 0.4680 | 0.7317 |
| A: original | Decision Tree | 0.6464 | 0.8994 | 0.7107 | 0.5916 | 0.6457 | 0.9178 |
| B: no PageValues | KNN | 0.2365 | 0.8066 | 0.2996 | 0.1859 | 0.2294 | 0.6266 |
| B: no PageValues | Decision Tree | 0.2908 | 0.7717 | 0.2890 | 0.3246 | 0.3058 | 0.5891 |
| C: grouped records | KNN | 0.4819 | 0.8769 | 0.6822 | 0.3822 | 0.4899 | 0.8220 |
| C: grouped records | Decision Tree | 0.6492 | 0.9032 | 0.7061 | 0.6414 | 0.6722 | 0.9235 |

Training CV selects B's KNN at `k=3` and tree at `max_depth=None, min_samples_leaf=1`. C selects `k=7` and tree `max_depth=5, min_samples_leaf=1`. Each experiment prefers Decision Tree by **training CV F1**, before its test predictions are computed. B's KNN has better accuracy and ROC-AUC than B's tree, so the tree is not superior on every measure. Both B accuracies fall below the all-negative reference. The deep tree selected in B has much weaker probability ranking than the original tree.

**PageValues finding and recommendation.** Google's [Page Value definition](https://support.google.com/analytics/answer/2695658?hl=en) uses transaction/goal value, and its [attribution documentation](https://support.google.com/analytics/answer/1033861?hl=en) assigns later purchase/goal value to earlier page views. If UCI's values include the current session's later outcome or a window containing held-out outcomes, that would be leakage. Frozen historical values computed solely from earlier sessions could be legitimate. The CSV does not specify generation windows or prediction-time snapshots, so pre-purchase availability is **unverified**, and leakage is **potential, not confirmed**. There are 370 purchases with zero PageValues and 1,192 non-purchases with positive values; this shows imperfect outcome association but does not settle timing.

Retain A as a clearly qualified **offline benchmark**. For pre-purchase use, exclude PageValues unless historical-only construction and availability are documented, then audit the remaining full-session inputs too. The B performance reduction quantifies dependence after retraining; it is neither a causal effect nor proof of leakage. B is not a validated real-time replacement. These follow-up sensitivities were requested after A's test results were known and remain exploratory rather than an independent confirmatory study.

**Duplicate finding.** Removing only A's 29 matched test rows, with no retraining, leaves F1 unchanged at 0.4680 / 0.6457 because all were correctly classified non-purchases. Accuracy becomes 0.8601 / 0.8982 on 2,437 remaining sessions. C preserves the tree preference with no exact-group overlap. These results do not establish that duplicates have no effect on model fitting or original CV, nor isolate the effect of duplicates from split variation.

**Formatting correction.** The plotted tree now shows five decimal places so a small positive BounceRates threshold is not misleadingly displayed as zero. No model parameters or original scores changed.

## Project structure

```text
online-shoppers-purchase-intent/
├── data/
│   └── online_shoppers_intention.csv
├── notebooks/
│   └── online_shoppers_purchase_intent.ipynb
├── outputs/
│   ├── figures/                  # 7 EDA + 5 model/evaluation figures
│   ├── results.json              # shared source for report and slides
│   ├── cv_results.csv            # every candidate, training and validation F1
│   ├── test_metrics.csv
│   ├── test_predictions.csv      # source row, truth, prediction, probability
│   ├── sensitivity_metrics.csv   # labelled A/B/C comparisons
│   ├── sensitivity_predictions.csv
│   └── sensitivity_cv_results.csv
├── report/
│   └── Final_Report.pdf    # 11 pages
├── presentation/
│   └── Presentation.pptx   # 10 slides, ~9.5 minutes with speaker notes
├── reproduce_documents.py        # simple ReportLab/python-pptx generator
├── requirements.txt
└── README.md
```

## Setup and execution

The tested environment is **Python 3.14.0**. Exact direct package versions are in `requirements.txt`. The core workflow uses pandas, NumPy, scikit-learn, Matplotlib, Seaborn and Jupyter tooling. ReportLab and python-pptx generate the documents. No network connection is needed to rerun the included data.

From the project directory on Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name shoppers --display-name "Python (Shoppers)"
.\.venv\Scripts\python.exe -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.kernel_name=shoppers --ExecutePreprocessor.timeout=1200 notebooks/online_shoppers_purchase_intent.ipynb
.\.venv\Scripts\python.exe reproduce_documents.py
```

If the Python launcher is unavailable, use your Python 3.14 executable instead of `py -3.14`. On Linux/macOS use `python3.14 -m venv .venv` and `.venv/bin/python` for the remaining commands. The notebook locates the dataset from either the project root or `notebooks/` directory. Runtime depends on hardware.

To work interactively, open the notebook in an existing Jupyter interface or VS Code with its Jupyter extension, select the Shoppers kernel, restart the kernel and run all cells in order. An optional interface can be installed with `python -m pip install jupyterlab` and started with `python -m jupyter lab`; it is not required for command-line execution.

The document generator reads the executed notebook's result files. Rerun it after the notebook if the experimental outputs change. It uses installed Arial on Windows, or DejaVu Sans on Linux. PowerPoint itself is not required to create the PPTX.

## Validation and remaining limitations

The audited notebook was executed top to bottom in a fresh kernel and saved with all original and sensitivity outputs. Checks confirm the unchanged CSV hash, split assignments, no exact-group crossing in C's holdout/CV, positive-class probabilities, all metric recalculations and confusion matrices. The original experiment also matches an independently reconstructed fit. All 48 original/sensitivity CV candidate rows (16 per experiment across A/B/C) are traceable to their training scores. The PDF remains 11 pages and the deck 10 slides. The final PDF and native PowerPoint renders were visually reviewed. The sensitivity CV file contains B and C only (32 candidate rows); A remains in cv_results.csv.

**Readiness: READY WITH MINOR NOTES.** No numerical or implementation blocker was found. Scientific qualifications remain: unknown feature timing, original identical-record overlap, split variation, single-year sampling, untested future/site transfer and observational associations. The report and slides include the sensitivity findings. No additional algorithms or deployment components were introduced.
