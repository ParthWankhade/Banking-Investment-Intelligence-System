# duplicate_safe_v2 Six-Model Training

Selected model: **Random Forest**.
Selection used highest mean CV F1 (0.494130); tie breaks were recall, precision, lower F1 standard deviation, warning count, then a fixed complexity ordering.
The v2 test set was not used for model selection. Accuracy is not sufficient by itself because the target is imbalanced; precision, recall, F1, and ranking metrics are also reported.

## Cross-validation comparison

| Model | Mean F1 | SD F1 | Mean precision | Mean recall | Mean accuracy | CV seconds | Warnings |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.494130 | 0.011187 | 0.418667 | 0.603099 | 0.860847 | 1621.41 | 0 |
| Support Vector Machine (LinearSVC) | 0.452334 | 0.010398 | 0.357747 | 0.615384 | 0.832040 | 8.90 | 0 |
| Decision Tree | 0.435550 | 0.023971 | 0.353851 | 0.567216 | 0.834116 | 75.19 | 0 |
| Gaussian Naive Bayes | 0.416658 | 0.016420 | 0.356377 | 0.501939 | 0.841545 | 4.53 | 0 |
| Multi-Layer Perceptron (MLP) | 0.373661 | 0.019044 | 0.510962 | 0.295404 | 0.888707 | 470.23 | 16 |
| K-Nearest Neighbors | 0.372387 | 0.014667 | 0.535309 | 0.285722 | 0.891584 | 139.32 | 0 |

## One-time v2 test evaluation

- Accuracy: 0.858912
- Precision: 0.414292
- Recall: 0.611255
- F1: 0.493859
- ROC-AUC: 0.804671
- Average Precision: 0.472460
- Scoring method: `predict_proba`
- Confusion matrix: `[[10847, 1336], [601, 945]]` (actual rows: no, yes; predicted columns: no, yes)

MLP convergence warnings during CV/refit: 16. Warnings were re-emitted and are saved in `warnings.json`.

Saved final model: `ml/saved_models/duplicate_safe_v2/selected_model.joblib`. Reload and valid 20-feature input smoke prediction passed.
Raw dataset SHA-256 before/after: `5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`.
