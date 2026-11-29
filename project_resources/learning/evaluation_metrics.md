# Evaluation metrics and interpretation

## Classification metrics (Model 1)

- **Precision:** among records predicted positive, the fraction truly positive: `TP/(TP+FP)`.
- **Recall:** among truly positive records, the fraction detected: `TP/(TP+FN)`.
- **F1:** harmonic mean of precision and recall: `2·precision·recall/(precision+recall)`. It balances those two quantities and is useful when positive labels are uncommon.
- **ROC-AUC:** probability/ranking interpretation of how often a positive case is scored above a negative case across thresholds. It does not establish calibration or a particular operating threshold.
- **Accuracy:** fraction classified correctly. With class imbalance it can look high while positive recall is poor.

Current saved Model 1 v2 results report F1 0.4939 and ROC-AUC 0.8047 on the holdout. The pipeline score is not verified as calibrated.

## Regression metrics (Model 2)

For actual values `yᵢ`, predictions `ŷᵢ`, residuals `eᵢ=yᵢ−ŷᵢ`, and `n` observations:

- **MAE:** `(1/n)Σ|eᵢ|`; average absolute error in BI_SCORE points, less sensitive to large residuals than squared-error metrics.
- **MSE:** `(1/n)Σeᵢ²`; penalizes larger errors more strongly, in squared score units.
- **RMSE:** `sqrt(MSE)`; returns the error scale to BI_SCORE points while emphasizing larger errors.
- **R²:** `1 − Σeᵢ²/Σ(yᵢ−ȳ)²`; compares residual error with a mean-target baseline. It is not a percentage of correct predictions and may be negative on some data.

Model 2's holdout values are MAE 0.8342, MSE 1.1193, RMSE 1.0579 and R² 0.4807. Selection used mean five-fold training CV RMSE (~1.0498), not holdout outcomes. A single 85-row holdout is uncertain and does not guarantee future performance.
