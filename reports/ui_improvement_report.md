# Website UI Improvement Report

## Summary

Improved the existing Streamlit website's dashboard orientation, Model 1 explanations, Model 2 questionnaire/evaluation presentation, Layer 3 labels and separation, and ethics disclosures. Existing schemas, prediction paths, trained models, data, and Layer 3 decision rules were preserved.

## Modified files

- `main.py`
- `utils/dashboard.py`
- `utils/integrated_pages.py`
- `pages/3_Preprocessing.py`
- `pages/6_Model_Evaluation.py`
- `pages/7_Customer_Prediction.py`
- `pages/9_Ethical_Considerations.py`
- `reports/ui_improvement_report.md`

## Changes by area

### Dashboard

- Added a first-screen overview of the three project layers.
- Clarified that Model 1 and Model 2 represent independent datasets and populations.
- Retained existing dashboard KPIs, evaluation summaries, and navigation.

### Model 1

- Explained the distinction between 20 model inputs (19 entered fields plus `previously_contacted`, derived from `pdays`) and the expanded one-hot representation.
- Standardized the requested Customer Prediction section headings and labeled the result area.
- Added plain-language explanations for accuracy, precision, recall, F1, ROC-AUC, and average precision on the evaluation page.
- Removed the shared page-entry animation while retaining the existing light theme.

### Model 2

- Made the questionnaire form show readable construct descriptions and separate source codes.
- Clarified that questionnaire anchors are unavailable for most items; only the documented FQPB anchors are stated.
- Added the `BI_SCORE = (BI1 + BI2) / 2` definition and surfaced the dataset and coding limitations on the prediction page.
- Explained the saved holdout MAE, MSE, RMSE, and R² values using values loaded from the existing evaluation report; explicitly stated that R² is not accuracy.
- Explained permutation importance and its limitations.

### Layer 3

- Renamed the page to **Cross-Layer Decision Support**.
- Added the three-stage explanation, prominent independent-population limitation, and separated Model 1 and Model 2 input panels.
- Presented the existing six rule combinations as illustrative scenarios. Rule logic and thresholds were not changed.

### Ethical Considerations

- Added concise coverage of Model 2's small sample, unresolved 423-versus-321 discrepancy, stated-intention target, R² interpretation, independent populations, and illustrative Layer 3 role.

## Verification

| Check | Status | Result |
|---|---|---|
| Python compile check | PASS | `compileall` completed for app, pages, utilities, Model 2, and tests. |
| Project test suite | PASS | `python -m unittest discover -s tests -v`: 22 tests passed. |
| Model 2 test suite | PASS | `python -m unittest discover -s ml/model2/tests -v`: 11 tests passed. |
| Streamlit dashboard AppTest | PASS | Dashboard rendered with no AppTest exceptions; expected dashboard title was present. |
| Local application health | PASS | Streamlit started on port 8511 and `/_stcore/health` returned HTTP 200. The smoke-test process was stopped afterward. |
| Registered page count | PASS | Source navigation retains 18 registered pages: dashboard, 8 Model 1 pages, 7 Model 2 pages, Layer 3, and ethics. |
| Browser navigation and visual review | NOT TESTED | No browser automation or interactive navigation test was performed. |
| Manual individual/bulk prediction UI interaction | PARTIAL | Existing backend tests for individual and CSV prediction passed; the Streamlit forms were not manually submitted in a browser. |
| Six Layer 3 combinations | PASS | Existing rule tests verified all six combinations and threshold boundaries. |
| Data and model artifact integrity | PASS | All 106 entries in `reports/integrity/phase2L_artifact_manifest.json` matched their recorded SHA-256 hashes. |
| Separate 22-file protected baseline | NOT TESTED | No separate pre-task list of 22 protected-file hashes was available. The broader 106-file manifest was used; its documented baseline limitations still apply. |

## Remaining limitations

- Browser-level navigation, layout inspection, charts, and interactive form submission remain unverified.
- Source questionnaire wording and scale anchors are incomplete; the UI now calls this out instead of inferring meanings.
- The project manifest is a recorded baseline, not proof of integrity before that manifest was created.
- No trained artifact, dataset, model logic, prediction schema, or decision-rule source file was modified.
