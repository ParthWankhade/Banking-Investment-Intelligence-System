# Project overview

## Purpose

The Banking & Investment Intelligence System is an academic Streamlit project with two independent predictive studies and a rule-based interpretation layer. It compares and evaluates existing models and exposes their saved prediction pipelines through the existing website.

## Three layers

1. **Layer 1 — Bank marketing subscription.** A binary classifier estimates whether a record from the bank campaign dataset belongs to the `yes` or `no` subscription class. The currently selected artifact is the duplicate-safe v2 Random Forest pipeline. It uses 20 ordered model inputs; the model's score is not claimed to be calibrated.
2. **Layer 2 — Mutual-fund investment intention.** A regression pipeline estimates `BI_SCORE = (BI1 + BI2) / 2` from 11 selected ordinal survey responses. The selected saved pipeline is Lasso. This is stated intention, not observed future investing.
3. **Layer 3 — Integrated decision support.** Transparent fixed rules cross a Model 1 class with one of three illustrative Model 2 score bands. It does not train a third estimator. It illustrates combinations of separate profiles and does not establish that those profiles belong to the same person.

## Current verified scale

- Model 1 source: `data/raw/01_original_dataset.csv`, 41,188 records; 20 model inputs. The source file's UCI provenance is not independently established by the local filename alone.
- Model 2 source: `data/model2/raw/CODED_DATA(paper).csv`, 423 records and 27 columns. The linked data record and paper differ on sample count (423 versus 321), and the BEH coding description conflicts with the observed file; these issues remain unresolved.
- Model 1 reference metrics: mean training-partition CV F1 0.4941; held-out F1 0.4939; held-out ROC-AUC 0.8047.
- Model 2 reference metrics: mean training-CV RMSE 1.0498; holdout MAE 0.8342, MSE 1.1193, RMSE 1.0579, R² 0.4807.

Metrics are saved experiment results, not promises of future performance. Detailed artifact-level validation is in `reports/final_system_quality_audit.md`; implementation details and outputs remain in the `ml/`, `data/`, and `reports/` folders.

## Responsible interpretation

The models were developed from different datasets and populations, without linked records. Layer 3 combines outputs only as an illustrative application-level scenario. Model 2 predicts an intention score, not actual investment behavior. Neither model guarantees an outcome, and the system does not provide personal financial advice.
