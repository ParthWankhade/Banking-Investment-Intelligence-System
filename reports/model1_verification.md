# Model 1 Read-Only Verification

**Date:** 2026-11-27  
**Scope:** Parts A and B inspection, plus a presence check for the Model 2 source and supporting documentation. Model 1 source, data, reports, and saved artifacts were not edited or retrained.

## Project inspection

- The application project is `BankMarketingPredictionSystem/`; the workspace root is not a Git repository (`git status` reports that it is not a repository).
- Streamlit entry point: `main.py`. It registers one dashboard and eight additional page modules, for nine pages total.
- Model 1 training and evaluation code: `ml/training/train_models.py` and `ml/evaluation/evaluate_models.py`; split generation scripts are in `ml/splitting/`.
- Prediction backend: `utils/prediction.py`; the individual and bulk interfaces are `pages/7_Customer_Prediction.py` and `pages/8_Bulk_Prediction.py`.
- Current model artifact: `ml/saved_models/duplicate_safe_v2/selected_model.joblib`. Older experiment artifacts and reports are retained separately.
- Dataset, split, preprocessing, training, evaluation, deployment, and integrity reports are present under `reports/`. The app requirements are in `requirements.txt`; optional test-runner dependency information is in `requirements-dev.txt`.
- The README identifies the current experiment as `duplicate_safe_v2`, describes the selected Random Forest pipeline, records the prediction schema and runtime dependency versions, and gives the app launch instructions.

## Model 1 checks

| Check | Finding |
|---|---|
| Dataset identity and size | The current source is `data/raw/01_original_dataset.csv`, not a file named `bank-additional-full.csv`. The v2 manifest records 41,188 rows and the source SHA-256. The project describes it as the supplied Bank Marketing data. |
| Target and leakage | Training code targets `y` (`no`/`yes`). The 20-feature manifest and prediction schema contain neither `duration` nor `y`; duration leakage is absent from the current v2 input contract. |
| `pdays` handling | Training feature construction replaces `pdays=999` with 0 and derives `previously_contacted` from whether original `pdays` differs from 999. Inference derives that indicator from `pdays` as well. |
| Validation design | The v2 split manifest records a 3-fold `StratifiedGroupKFold` holdout, with fold 1 held out (13,729 records), and five-fold `StratifiedGroupKFold` cross-validation on the 27,459-row training partition. Manifest validation records no duplicate model-input group crossing train/test or CV boundaries. |
| Duplicate treatment | The v2 manifest records 2,021 extra occurrences across 1,710 duplicate input groups. It retains 237 groups with conflicting labels (542 records), consistent with the documented duplicate-safe approach. |
| Algorithms and selected model | The v2 comparison artifact contains all six requested algorithms: Random Forest, Linear SVM, Decision Tree, Gaussian Naive Bayes, MLP, and KNN. The training report and saved pipeline identify Random Forest as selected. |
| Artifact loading | The selected joblib artifact exists and loaded as a scikit-learn pipeline using the project's Python environment and scikit-learn 1.9.1. The prediction backend accepted it with the expected 20-feature schema. |
| Feature order and preprocessing | Training declares a 20-column ordered schema. The pipeline contains a `ColumnTransformer` with numeric and categorical preprocessing; inference metadata requires the same ordered schema and derives `previously_contacted` from raw `pdays`. Categorical encoding uses `handle_unknown="ignore"`. |
| Prediction path | A read-only smoke check through the application backend loaded the artifact and generated one direct prediction. A one-row in-memory CSV also passed the bulk prediction backend with one valid prediction and zero invalid rows. |
| Individual and bulk UI | Both page modules exist and call the shared prediction backend. The individual page collects raw inputs; the bulk page parses CSV and reports row-level validation. This verifies code paths, not a full interactive browser session. |
| Dependencies and app entry | `requirements.txt` pins the inspected runtime packages, including scikit-learn 1.9.1 and Streamlit 1.67.0. `main.py` is the documented Streamlit entry point. |

### Recorded evaluation values

The saved `reports/model_evaluation/duplicate_safe_v2/test_metrics.json` supports the stated held-out metrics:

| Metric | Saved value | Reference |
|---|---:|---:|
| Accuracy | 0.8589118 | 0.8589 |
| Precision | 0.4142920 | 0.4143 |
| Recall | 0.6112549 | 0.6113 |
| F1 | 0.4938594 | 0.4939 |
| ROC-AUC | 0.8046714 | 0.8047 |
| Average Precision | 0.4724596 | 0.4725 |

The saved confusion matrix has rows as actual class and columns as predicted class, ordered `no`, `yes`:

```text
[[10847, 1336],
 [  601,  945]]
```

These metrics are supported by saved evaluation artifacts, including 13,729 saved test predictions and a matching classification report. They were not independently recomputed from the test data in this read-only verification. The underlying split and predictions remain available for a later independent reproduction if requested.

## Discrepancies and limits

- The raw CSV filename differs from the referenced UCI filename. The v2 manifest's row count, hash, and project documentation identify the actual file used; this inspection does not independently establish its external provenance.
- README wording documents Streamlit behavior, but this verification exercised the backend rather than opening the UI in a browser. No full application launch was performed.
- Model 1 tests were not run; this was a read-only verification. The artifact-loading and direct/bulk prediction smoke checks did execute without changing project files.
- No Git status is available because the workspace root is not initialized as a Git repository.

## Model 2 readiness check

A project-wide file search found no `CODED_DATA(paper).csv`, Model 2 dataset, prior Model 2 inspection report, questionnaire, or supporting survey documentation. Therefore, row/column counts, missingness, BI1/BI2 scale compatibility, coding direction, and the meaning of a higher score cannot be verified from the available project files. `BI_SCORE` was not created, and no Model 2 predictors, model, app page, or decision-support layer were implemented. The original Model 2 dataset was not located or modified.

## Files changed

- **Created:** `reports/model1_verification.md` (this report).
- **Existing files modified:** none.
- **Model 1 files or artifacts modified:** none.
