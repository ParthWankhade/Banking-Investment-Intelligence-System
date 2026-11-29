# Model 1 — bank campaign subscription

## Task and data

Model 1 is a binary classification experiment using `data/raw/01_original_dataset.csv` (41,188 records). The selected v2 input contract has 20 ordered features and target `y` with `no`/`yes` classes. The current manifest and verification report describe the exact feature contract and data integrity controls. The local CSV name differs from the commonly cited UCI filename; the project verification does not independently prove external provenance.

## Current model and validation

The currently selected saved estimator is the duplicate-safe v2 Random Forest pipeline at `ml/saved_models/duplicate_safe_v2/selected_model.joblib`. The v2 workflow uses group-aware splitting and cross-validation to avoid duplicate input groups crossing evaluation boundaries. Its final holdout is separate from model selection. Older four- and six-model runs are historical experiments and do not define the current prediction model.

The existing pipeline includes numeric and categorical preprocessing, handles unseen categorical values as configured, and derives `previously_contacted` from `pdays` consistently at inference. The exact ordered schema is enforced by the prediction backend. Model 1 implementation, preprocessing, artifact, and metrics are preserved in the project; this resource is explanatory and does not replace them.

## Reference results

Saved v2 results report mean training-partition CV F1 0.4941, holdout F1 0.4939, ROC-AUC 0.8047, accuracy 0.8589, precision 0.4143, and recall 0.6113. The target is imbalanced, so accuracy alone is insufficient. The Random Forest's `predict_proba` output is described as a model score; calibration has not been established.

## Limitations and references

Performance is limited by class imbalance and the representativeness of the supplied data. A local source name is not proof of provenance. Do not interpret a score as a guaranteed subscription or causal effect. See `reports/model1_verification.md`, `reports/model_training/duplicate_safe_v2/training_report.md`, `reports/model_evaluation/duplicate_safe_v2/`, and `reports/deployment/deployment_report.md` for detailed evidence and artifacts.
