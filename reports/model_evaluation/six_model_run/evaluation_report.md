# Section G: Model Evaluation and Comparative Analysis

**Evaluation set:** the existing held-out test split. No model was retrained,
no hyperparameters or thresholds were tuned, and no preprocessing was fitted
on the test data. Each saved pipeline applied its already-fitted preprocessing.

**Historical caveat:** This split was already used to evaluate the original
four models. These six-model results are therefore not a fresh independent
test estimate across all models.

## Test data validation

- Test records: 12,356.
- Target distribution: no = 10,964; yes = 1,392.
- Test indices match the corresponding original CSV rows and Section E labels.
- Training/test indices are disjoint and together cover the original records.
- Model inputs contain the 20 training-script features; `duration` is excluded.
- `pdays=999` is changed to 0 and `previously_contacted` indicates whether
  the customer had been contacted before. Categorical values, including
  `unknown`, are passed through to the fitted pipeline.
- Test index SHA-256: `8320de313bf5e2de7dcf6ca2c96057c923cbcd4034e37d9ece9c9cc19ed00f43`.
- Original CSV SHA-256: `5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`.

## Test-set metric comparison

| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM | 0.829071 | 0.352338 | 0.617098 | 0.448564 | 0.781769 | 0.423335 |
| Decision Tree | 0.825753 | 0.338976 | 0.575431 | 0.426631 | 0.736554 | 0.357340 |
| K-Nearest Neighbors | 0.889285 | 0.515385 | 0.288793 | 0.370166 | 0.721460 | 0.314717 |
| Gaussian Naive Bayes | 0.839592 | 0.355675 | 0.522270 | 0.423166 | 0.763260 | 0.345499 |
| Multi-Layer Perceptron (MLP) | 0.891551 | 0.539394 | 0.255747 | 0.346979 | 0.737863 | 0.364942 |
| Random Forest | 0.853593 | 0.399518 | 0.595546 | 0.478223 | 0.791811 | 0.446896 |

## Best model by metric

- **F1-score:** Random Forest.
- **Recall:** Linear SVM.
- **Precision:** Multi-Layer Perceptron (MLP).
- **ROC-AUC:** Random Forest.

These metric leaders are reported separately; no single overall winner is
selected from one metric alone. Precision describes how many predicted
subscribers actually subscribed, while recall describes how many actual
subscribers were found. With the test set's class imbalance, both are
important: high accuracy can coexist with poor detection of the minority
`yes` class. F1 summarizes the precision/recall trade-off.

ROC-AUC and average precision use `predict_proba` scores where the classifier
supports them. Linear SVM uses its `decision_function` scores. Class labels
come from each pipeline's default `predict()` decision rule; no threshold
was selected using the test data. Average precision is the summary used for
the precision-recall curves.

## Classification and confusion matrices

Confusion matrices use actual labels as rows and predicted labels as columns
in the order `no`, `yes`. Every matrix contains all 12,356 test records.
Per-class, macro-average, and weighted-average classification details are
available in `classification_reports.csv`.

## Cross-validation versus held-out test results

These are held-out test-set results and are distinct from the training-set
5-fold cross-validation F1 scores shown in Section F. The test set was not
used during training, hyperparameter tuning, or threshold selection.
