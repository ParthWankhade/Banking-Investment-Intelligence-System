# Section F: Model Training and Hyperparameter Tuning

**Scope:** Six binary classifiers were tuned using training data only. No held-out test features or labels were used for preprocessing, tuning, model selection, or evaluation.

## Data and leakage controls

- Source: `data/raw/01_original_dataset.csv` (41,188 records).
- Existing Section E split: 28,832 training rows and 12,356 held-out test rows; indices and labels were checked against the source.
- Original indices were used to select training rows. The test index file was read only for its index column to verify disjointness; test labels and features were not loaded.
- The Section E fold assignment file was validated as training-only. Model tuning uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` as required.
- `duration` was excluded because it is observed only after the call and would cause target leakage.
- `pdays=999` was recoded to 0 and `previously_contacted` was created as 0 for sentinel rows and 1 otherwise. Categorical `unknown` values were retained.
- Numerical median imputation, categorical most-frequent imputation, scaling when used, and one-hot encoding are all inside each model's `Pipeline` and `ColumnTransformer`. Thus each CV fold fits its transformations on its own training fold only.
- `OneHotEncoder(handle_unknown='ignore')` handles categories absent from an individual training fold without treating `unknown` as missing.
- `GridSearchCV` uses `scoring='f1'` and `refit=True`; after tuning, each best pipeline is refitted on all training rows and saved.

## Results

| Model | Best parameters | Mean 5-fold CV F1 | CV F1 standard deviation |
|---|---|---:|---:|
| Support Vector Machine (LinearSVC) | `{'C': 10.0}` | 0.454044 | 0.009616 |
| Decision Tree | `{'criterion': 'entropy', 'max_depth': 12, 'min_samples_leaf': 5, 'min_samples_split': 2}` | 0.430665 | 0.011858 |
| K-Nearest Neighbors | `{'n_neighbors': 5, 'p': 1, 'weights': 'uniform'}` | 0.380538 | 0.010119 |
| Gaussian Naive Bayes | `{'var_smoothing': 1e-07}` | 0.418394 | 0.014515 |
| Multi-Layer Perceptron (MLP) | `{'alpha': 0.001, 'hidden_layer_sizes': (50,)}` | 0.383227 | 0.031964 |
| Random Forest | `{'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}` | 0.491084 | 0.010949 |

The scores above are cross-validation results on the training portion only. They are not test-set results and are not an unbiased final estimate of generalization performance.

## Algorithms, search grids, and model considerations

### Support Vector Machine (LinearSVC)

- **How it works:** Finds a linear decision boundary with a wide margin between classes.
- **Why suitable:** It is effective for high-dimensional sparse one-hot features and supports class weighting for the minority positive class.
- **Grid:** `C` in `[0.1, 1.0, 10.0]`; `class_weight='balanced'` and `max_iter=10000` were fixed.
- **Best result:** `{'C': 10.0}` with CV F1 `0.454044`.
- **Advantages / limitations:** Fast for this sparse feature space and handles many features well; this implementation is linear and may not capture nonlinear boundaries.

### Decision Tree

- **How it works:** Repeatedly splits on features to form decision rules.
- **Why suitable:** It can capture nonlinear patterns and feature interactions without requiring numeric feature scaling.
- **Grid:** `max_depth` in `[None, 12]`; `min_samples_split` in `[2, 10]`; `min_samples_leaf` in `[1, 5]`; `criterion` in `['gini', 'entropy']`; `class_weight='balanced'`.
- **Best result:** `{'criterion': 'entropy', 'max_depth': 12, 'min_samples_leaf': 5, 'min_samples_split': 2}` with CV F1 `0.430665`.
- **Advantages / limitations:** Easy to explain and captures nonlinear rules; a single tree can be unstable and can overfit, so depth and leaf-size limits were tested.

### K-Nearest Neighbors

- **How it works:** Predicts from the labels of nearby training examples.
- **Why suitable:** It provides a useful local-pattern baseline for numeric and one-hot features.
- **Grid:** `n_neighbors` in `[5, 15]`; `weights` in `['uniform', 'distance']`; `p` in `[1, 2]` (Manhattan and Euclidean distance). Numeric features are standardized.
- **Best result:** `{'n_neighbors': 5, 'p': 1, 'weights': 'uniform'}` with CV F1 `0.380538`.
- **Advantages / limitations:** Simple and flexible with little fitting-time assumption; prediction can be expensive, and distance-based results can be affected by high dimensionality and class imbalance.

### Gaussian Naive Bayes

- **How it works:** Applies Bayes' rule with a Gaussian distribution for each feature within each class and assumes conditional feature independence.
- **Why suitable:** It is a fast probabilistic baseline for a binary classification task.
- **Grid:** `var_smoothing` in `[1e-11, 1e-9, 1e-7]`. Numeric values are standardized; one-hot features are kept binary and transformed to dense output for `GaussianNB` compatibility.
- **Best result:** `{'var_smoothing': 1e-07}` with CV F1 `0.418394`.
- **Advantages / limitations:** Very fast and compact; the independence and Gaussian assumptions may not match correlated economic variables or binary one-hot features.

### Multi-Layer Perceptron (MLP)

- **How it works:** Learns nonlinear feature representations through one or more hidden layers.
- **Why suitable:** The scaled numerical inputs and dense one-hot representation allow the MLP to model nonlinear interactions.
- **Grid:** `hidden_layer_sizes` in `[(50,), (50, 25)]`; `alpha` in `[1e-4, 1e-3]`; `solver='adam'`, `max_iter=300`, and `random_state=42` are fixed.
- **Dense preprocessing:** Categorical one-hot output is dense for MLP compatibility; numerical features are standardized.
- **Class balancing:** `MLPClassifier` does not support `class_weight`, so no class balancing parameter is added. It is applied consistently with its fixed estimator configuration.
- **Convergence:** The MLP search emitted `ConvergenceWarning` at the configured 300-iteration limit; interpret its CV score with this limitation.
- **Advantages / limitations:** Can capture nonlinear patterns, but convergence and runtime depend on architecture and scaling.

### Random Forest

- **How it works:** Aggregates predictions from many randomized decision trees.
- **Why suitable:** It can model nonlinear relationships and feature interactions while using the existing categorical encoding.
- **Grid:** `n_estimators` in `[100, 200]`; `max_depth` in `[None, 12]`; `min_samples_split` in `[2, 5]`; `min_samples_leaf` in `[1, 5]`; `max_features='sqrt'`; `class_weight='balanced'` and `n_jobs=1` are fixed.
- **Advantages / limitations:** More robust than a single tree and provides nonlinear ensemble predictions, with larger grids requiring more memory and runtime.

## Why F1 is used

The target is imbalanced (about 88.73% `no` and 11.27% `yes`). Accuracy alone can look high for a model that mostly predicts `no` while missing many subscribers. F1 combines precision and recall for the positive `yes` class, so it is used as the hyperparameter-selection score. No accuracy or other held-out test metrics were calculated in this section.

## Final test-set boundary

The test set was not used for fitting, cross-validation, tuning, or model selection. It must remain untouched until all choices are fixed. Any later final evaluation should apply transformations learned from training data only; the globally scaled Section D demonstration dataset and its parameters were not used here.

## Saved artifacts and verification

- `ml/saved_models/six_model_run/svm_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `ml/saved_models/six_model_run/decision_tree_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `ml/saved_models/six_model_run/knn_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `ml/saved_models/six_model_run/naive_bayes_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `ml/saved_models/six_model_run/mlp_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `ml/saved_models/six_model_run/random_forest_model.joblib`: complete preprocessing-plus-classifier pipeline.
- `reports/model_training/six_model_run/model_comparison_cv.csv`: best CV F1 and parameters for each model.
- `reports/model_training/six_model_run/hyperparameter_results.csv`: CV F1 for every searched parameter candidate.
- Source SHA-256 before and after training: `5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`.
- All six saved objects were reloaded and checked as pipelines; no pipeline includes `duration`.
