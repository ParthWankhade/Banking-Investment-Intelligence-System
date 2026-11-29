# Algorithms used in the project

The project compares six Model 1 classifiers and eight Model 2 regressors. The saved experiment tables, not this explanatory summary, are authoritative for scores and selected hyperparameters. The two groups operate on independent datasets.

## Model 1 classifiers

| Algorithm | Core idea | Mathematical sketch | Main caveat |
|---|---|---|---|
| Linear SVM (LinearSVC) | Finds a maximum-margin linear boundary. | Minimize `1/2 ||w||² + C Σ ξᵢ` subject to margin constraints. | Linear boundary; decision scores are not calibrated probabilities. |
| Decision Tree | Recursively partitions data by class impurity. | Choose splits reducing weighted child entropy or Gini impurity. | Can overfit without depth/leaf constraints. |
| K-Nearest Neighbors | Classifies by the local vote of nearby training points. | `ŷ = mode(yᵢ : i ∈ Nₖ(x))`. | Sensitive to scaling, dimension and neighborhood settings. |
| Gaussian Naive Bayes | Applies Bayes' rule with class-conditional Gaussian feature likelihoods and conditional independence. | `argmaxₖ P(y=k) Πⱼ N(xⱼ | μₖⱼ, σ²ₖⱼ)`. | Independence assumption may not fit correlated inputs. |
| Multi-Layer Perceptron | Learns a nonlinear mapping through hidden layers. | `h=σ(Wx+b)`, followed by class scores/softmax. | Less transparent; training may be sensitive to settings/convergence. |
| Random Forest | Averages randomized bootstrap decision trees. | Average tree class probabilities/scores across trees. | Less interpretable than a single tree; score calibration is not established. |

The current selected Model 1 artifact is the v2 Random Forest. Historical experiment outputs are not the current selected model.

## Model 2 regressors

| Algorithm | Core idea | Mathematical sketch | Main caveat |
|---|---|---|---|
| Linear Regression | Least-squares linear response baseline. | Minimize `Σ(yᵢ − β₀ − xᵢᵀβ)²`. | Sensitive to collinearity and model misspecification. |
| Ridge | Linear least squares with L2 coefficient shrinkage. | Minimize `Σeᵢ² + λΣβⱼ²`. | Shrinks coefficients but generally does not set them to zero. |
| Lasso | Linear least squares with L1 shrinkage. | Minimize `Σeᵢ² + λΣ|βⱼ|`. | Can create sparse fits; correlated predictors can make selection unstable. |
| Decision Tree Regressor | Recursively splits to reduce within-leaf squared error. | Choose split minimizing left plus right residual sum of squares. | Can overfit and extrapolates poorly. |
| Random Forest Regressor | Averages predictions from bootstrap trees. | `f̂(x) = (1/B)Σᵦ Tᵦ(x)`. | Less transparent; limited extrapolation beyond observed responses. |
| Gradient Boosting | Adds trees sequentially to reduce the remaining loss. | `Fₘ(x)=Fₘ₋₁(x)+ηhₘ(x)`. | Sensitive to tuning and may overfit. |
| Support Vector Regression | Fits an epsilon-insensitive function, using the configured RBF kernel. | Regularized fit with errors outside an epsilon tube penalized. | Scaling and kernel settings matter. |
| K-Nearest Neighbors Regressor | Averages targets from nearby standardized records. | `ŷ(x)=(1/k)Σᵢ∈Nₖ(x)yᵢ`. | Sensitive to distance, scaling and sample density. |

Model 2 selects Lasso by the lowest mean training-CV RMSE, not by the best observed holdout metric. See `reports/model_training/duplicate_safe_v2/model_comparison_summary.csv` and `reports/model2/model_comparison.csv` for actual results.
