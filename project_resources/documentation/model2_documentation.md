# Model 2 — mutual-fund investment intention

## Dataset and target

The source `data/model2/raw/CODED_DATA(paper).csv` contains 423 rows and 27 integer-coded columns. The regression target is `BI_SCORE = (BI1 + BI2) / 2`, where BI1 and BI2 are the two one-year investment-intention items. Neither target component is a predictor. The ordered predictor list is `FQPB, PBC1, PBC2, PBC3, PBC4, RP1, RP2, RP3, RA1, RA2, RA3`.

The experiment writes a derived dataset separately and does not overwrite the original source. Current code excludes behavior variables and fields with unresolved coding/semantic issues. `GOAL` is a concatenated code without a decomposition map and is not treated as a numeric predictor.

## Validation and selected pipeline

The workflow uses a reproducible 80/20 split (338 train and 85 holdout rows) and shuffled five-fold cross-validation on training rows only. Each candidate has median imputation and standardization inside a scikit-learn Pipeline, so these transforms fit inside each fold. Eight regression algorithms use the same split/folds and compact GridSearchCV parameter grids. The selection criterion is minimum mean training-CV RMSE; Lasso is selected (CV RMSE about 1.0498). Holdout results are evaluation only. The saved pipeline is in `ml/model2/artifacts/intention_pipeline.joblib`, and metadata records its schema and training contract.

## Results and meaning

Holdout: MAE 0.8342, MSE 1.1193, RMSE 1.0579, R² 0.4807. MAE is mean absolute error in score points; MSE is mean squared error; RMSE is the square root of MSE in score points; R² compares residual variation with a mean-target baseline. These are estimates on one 85-row test set and can vary on new samples. SVR's lower holdout MAE does not override Lasso's prespecified CV-RMSE selection criterion.

The output is an estimated self-reported intention score on the 1–7 scale, not actual investment, a guarantee, causal evidence, or financial advice. The dataset is small and some categories are sparse. The data record reports 423 rows while the linked paper reports a sample of 321; this discrepancy is unresolved. The record says BEH is reverse-coded, although BEH equals MUTUAL_FUNDS row-for-row in the supplied CSV. Category mappings are unavailable for several codes.

See `ml/model2/run_model2.py`, `reports/model2/dataset_inspection.md`, `reports/model2/model2_implementation_report.md`, `reports/model2/model_comparison.csv`, `reports/model2/tuning_*.csv`, `reports/model2/test_predictions.csv`, and `reports/model2/figures/` for implementation and outputs.
