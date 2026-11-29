# Methodology and reproducibility

## Model 1

The current duplicate-safe v2 experiment uses group-aware holdout and cross-validation so duplicate model-input groups do not cross split boundaries. The selected Random Forest uses the saved preprocessing/classification Pipeline and the fixed 20-feature order. The selection report and test evaluation are separate; the holdout is not for tuning. See the versioned v2 artifacts under `reports/splitting/`, `reports/model_training/`, and `reports/model_evaluation/`.

## Model 2

The raw source is copied into a separate derived frame with `BI_SCORE` computed as the BI1/BI2 arithmetic mean. A seeded 80/20 split is created once. All eight candidate estimators use the same five shuffled training-only folds and GridSearchCV with negative root-mean-squared-error scoring. Imputation and scaling are Pipeline steps, preventing validation-fold information from fitting preprocessing. The winning estimator is refit on training rows; holdout metrics are computed after selection. The saved artifact includes imputer, scaler, and Lasso.

## Metrics

- Classification F1 is the harmonic mean of precision and recall; ROC-AUC measures ranking across thresholds. Model 1 scores are not called calibrated probabilities.
- MAE averages absolute residual size; MSE averages squared residuals; RMSE is the square root of MSE, in target units; R² is 1 minus residual sum of squares divided by total sum of squares relative to the target mean.
- CV estimates support comparison/tuning on training data. Holdout estimates reflect one fixed test sample and are not guarantees of future performance.

## Reproduction and run commands

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
.\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Normal website startup loads saved artifacts and does not retrain. The experiment-generation script `ml/model2/run_model2.py` regenerates Model 2 outputs and should only be run when intentionally repeating that experiment. Model 1 scripts and both model artifacts are retained in their original paths.
