# Model 2 Dataset Analysis and Implementation

## Dataset provenance and integrity

The untouched source is `data/model2/raw/CODED_DATA(paper).csv`. It contains 423 rows and 27 columns; all columns were read as integer-coded values. There are 0 missing cells and 0 exact duplicate rows. The dataset record identifies this as *The role of habits in investing behaviors* and documents 423 records with no missing values. The source CSV was not changed.

### Columns and observed coding

| Column | dtype | unique | observed min–max |
|---|---|---:|---:|
| `AGE` | `int64` | 5 | 2–6 |
| `GENDER` | `int64` | 2 | 1–2 |
| `MARITAL_STATUS` | `int64` | 3 | 1–3 |
| `GROSS_ANNUAL_INCOME` | `int64` | 6 | 1–6 |
| `EDUCATION` | `int64` | 5 | 1–5 |
| `OCCUPATION` | `int64` | 7 | 1–7 |
| `CASH` | `int64` | 6 | 1–6 |
| `EQUITY` | `int64` | 6 | 1–6 |
| `INSURANCE` | `int64` | 6 | 1–6 |
| `FIXED_DEPOSIT` | `int64` | 6 | 1–6 |
| `GOLD` | `int64` | 6 | 1–6 |
| `MUTUAL_FUNDS` | `int64` | 6 | 1–6 |
| `BEH` | `int64` | 6 | 1–6 |
| `RP1` | `int64` | 7 | 1–7 |
| `RP2` | `int64` | 7 | 1–7 |
| `RP3` | `int64` | 7 | 1–7 |
| `RA1` | `int64` | 7 | 1–7 |
| `RA2` | `int64` | 7 | 1–7 |
| `RA3` | `int64` | 7 | 1–7 |
| `FQPB` | `int64` | 7 | 1–7 |
| `PBC1` | `int64` | 7 | 1–7 |
| `PBC2` | `int64` | 7 | 1–7 |
| `PBC3` | `int64` | 7 | 1–7 |
| `PBC4` | `int64` | 7 | 1–7 |
| `GOAL` | `int64` | 223 | 1–876 |
| `BI1` | `int64` | 7 | 1–7 |
| `BI2` | `int64` | 7 | 1–7 |

Full descriptive statistics and per-code counts are in `descriptive_statistics.csv`, `column_profile.csv`, and `value_frequencies.csv`. All fields are integer-coded. AGE, GENDER, MARITAL_STATUS, GROSS_ANNUAL_INCOME, EDUCATION, and OCCUPATION are coded demographic categories because their value mapping is unavailable. CASH, EQUITY, INSURANCE, FIXED_DEPOSIT, GOLD, MUTUAL_FUNDS, and BEH are investment/behavior codes whose full direction is not established. FQPB, PBC1–PBC4, RP1–RP3, RA1–RA3, BI1, and BI2 are documented ordinal response scales. GOAL is a concatenated code, not a continuous measure.

Observed sparse codes include GENDER=1 (61), MARITAL_STATUS=3 (3), EDUCATION=1 (2) and 5 (1), and OCCUPATION=7 (2). `GOAL` has 223 distinct values from 1 to 876, consistent with the dataset record's warning that it concatenates three goal codes; it is not used as a numeric measure or model feature. Mendeley says BEH is reverse coded, but the CSV has MUTUAL_FUNDS and BEH exactly equal in all 423 rows (Pearson r=1.0), a documentation inconsistency. Both are excluded from predictors. Standard IQR outlier labels are not applied to nominal codes or GOAL; boxplots show ordinal response distributions.

## Target validation

The study's measurement table defines BI1 as planning to invest in mutual funds in the next year, measured on a seven-point likelihood scale from not at all likely to extremely likely. BI2 asks intention to spend time and money to invest in mutual funds in the next year and uses the study's default seven-point agreement scale. The item codes are explicitly grouped as the BI (behavioral intention) construct; the table's stated endpoint directions both increase with stronger intention. The paper reports Cronbach's alpha 0.75 and composite reliability 0.89 for BI. In the present 423-row file, BI1 and BI2 are both observed from 1 to 7, their Pearson correlation is 0.6257, and the two-item Cronbach alpha is 0.7697. These sources support the two-item average `(BI1 + BI2) / 2`, stored as `BI_SCORE` in a separate model-ready CSV. The score is an estimated self-reported intention scale, not observed investing or a guarantee of future behavior.

## Features and leakage controls

Features are `FQPB`, `PBC1–PBC4`, `RP1–RP3`, and `RA1–RA3`. The paper defines these constructs as past mutual-fund investment frequency, perceived behavioral control, risk perception, and risk attitude; their items use documented ordered survey response scales. BI1 and BI2 are excluded as direct target components. `FIXED_DEPOSIT`, `MUTUAL_FUNDS`, and `BEH` are omitted because they describe current behavior / ambiguous reverse coding; `GOAL` is omitted because its concatenated encoding cannot be safely decoded. Coded demographic fields are profiled but excluded because their category mappings were unavailable. Model inputs, target, and preprocessing are isolated from Model 1.

## Method and results

A reproducible random 80/20 train/test split (seed 42) was used; five-fold shuffled KFold validation and all hyperparameter searches used training data only. Median imputation and scaling are inside each pipeline so fold fitting is isolated. Eight regressors were compared: Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, and KNN. Selection is by minimum mean training-CV RMSE, then one-time held-out metrics (MAE, MSE, RMSE, R²) are reported in `model_comparison.csv`.

Selected by training CV RMSE: **Lasso**. Training rows: 338; untouched test rows: 85.

| Model | Best training-CV RMSE | CV SD | Test MAE | Test MSE | Test RMSE | Test R² | Train RMSE | RMSE gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lasso | 1.0498 | 0.0721 | 0.8342 | 1.1193 | 1.0579 | 0.4807 | 1.0370 | 0.0210 |
| Ridge | 1.0602 | 0.0701 | 0.8295 | 1.1358 | 1.0657 | 0.4730 | 1.0186 | 0.0471 |
| Linear Regression | 1.0619 | 0.0682 | 0.8313 | 1.1426 | 1.0689 | 0.4699 | 1.0181 | 0.0508 |
| Gradient Boosting | 1.0637 | 0.0625 | 0.8473 | 1.2025 | 1.0966 | 0.4421 | 0.9125 | 0.1841 |
| Random Forest | 1.0667 | 0.0692 | 0.8527 | 1.1789 | 1.0858 | 0.4530 | 0.9499 | 0.1359 |
| SVR | 1.0933 | 0.1140 | 0.8223 | 1.1696 | 1.0815 | 0.4573 | 0.6476 | 0.4339 |
| KNN | 1.1032 | 0.0817 | 0.8575 | 1.2826 | 1.1325 | 0.4049 | 0.9754 | 0.1571 |
| Decision Tree | 1.1338 | 0.0734 | 0.8935 | 1.3578 | 1.1653 | 0.3700 | 0.9714 | 0.1939 |

The highest absolute Spearman correlation among predictors is RP1–RP2 (0.776); RP2–RP3 is 0.735 and RP1–RP3 is 0.722. These relationships indicate overlap among related risk perception items; regularization can reduce coefficient instability. The full matrix is `scale_item_spearman_correlations.csv`.

See `figures/` for observed code frequencies, ordinal item distributions, correlation heatmap, target-item charts, feature-versus-target boxplots, MAE/RMSE/R² and CV comparisons, actual-vs-predicted, residual diagnostics, and held-out permutation importance.

### Figure interpretations

- `coded_value_frequencies.png`: displays actual counts for every field; GOAL is restricted to its 20 most frequent codes so its high-cardinality encoded values remain readable. The complete GOAL distribution stays in the frequency CSV.
- `scale_item_correlation_heatmap.png`: RP indicators correlate strongly with one another; associations are descriptive and do not establish causality.
- `scale_item_boxplots.png` and `intention_item_distributions.png`: PBC/BI responses concentrate toward upper codes, while RP responses span lower codes more broadly. BI1 and BI2 have positive observed association, supporting a common intention dimension.
- `features_vs_target.png`: higher observed FQPB and PBC codes tend to align with higher BI_SCORE medians in this sample. RP/RA patterns are item-specific; do not interpret them as causal effects.
- `algorithm_rmse_comparison.png` and `cross_validation_rmse.png`: Lasso has the lowest mean CV RMSE (1.0498), but its 0.0104 advantage over Ridge is small relative to fold SDs (about 0.07); model rankings are not sharply separated.
- `mae_rmse_r2_comparison.png`: gives holdout error and fit results for all eight models; SVR has the lowest test MAE, while Lasso was selected by the prespecified CV RMSE criterion.
- `best_model_diagnostics.png`: predictions track the diagonal but residuals include large errors and show some asymmetric spread; 85 holdout records limit diagnostic power.
- `permutation_importance.png`: FQPB and PBC2/PBC1 contribute most to held-out permutation score in this run; several error bars cross zero, so those smaller importances are inconclusive.

### Mathematical working (summary)

Let `xᵢ` be the standardized feature vector and `yᵢ` the BI_SCORE. Linear Regression solves `β̂ = argminβ Σᵢ(yᵢ − β₀ − xᵢᵀβ)²`. Ridge solves the same objective plus `λΣⱼβⱼ²`, shrinking coefficients smoothly. Lasso adds `λΣⱼ|βⱼ|`, which can set some coefficients exactly to zero. The intercept is not penalized.
A squared-error Decision Tree chooses feature/split `(j,t)` to minimize `Σᵢ∈L(j,t)(yᵢ − ȳL)² + Σᵢ∈R(j,t)(yᵢ − ȳR)²` recursively; leaf predictions are training-target means. A Random Forest prediction is `f̂(x) = (1/B)Σᵦ Tᵦ(x)`, averaging `B` trees fitted to bootstrap samples (and randomized feature subsets at splits) to reduce variance. Gradient Boosting builds an additive predictor `Fₘ(x)=Fₘ₋₁(x)+ηhₘ(x)`; each shallow tree `hₘ` follows the negative gradient of squared-error loss (equivalently fits residuals here), with learning rate `η` controlling each update.
For ε-SVR in its kernel feature space, the optimization is `min(w,b,ξ,ξ*) ½||w||² + CΣᵢ(ξᵢ+ξᵢ*)`, subject to `yᵢ−(wᵀφ(xᵢ)+b)≤ε+ξᵢ`, `(wᵀφ(xᵢ)+b)−yᵢ≤ε+ξᵢ*`, and nonnegative slacks; scikit-learn's default RBF kernel supplies the feature-space inner products. KNN uses standardized Euclidean distance and predicts `ŷ(x)=(1/k)Σᵢ∈Nₖ(x)yᵢ` for uniform weights, or a distance-weighted mean when that option wins its training-CV search. Hyperparameters were selected by training-only five-fold CV RMSE; the untouched test split was used once for final MAE/MSE/RMSE/R² reporting.

For test observations, `MAE = mean(|y − ŷ|)`, `MSE = mean((y − ŷ)²)`, `RMSE = sqrt(MSE)`, and `R² = 1 − Σ(y − ŷ)² / Σ(y − mean(y))²`. MAE/RMSE are in BI score points; MSE is squared score points. A negative R² would indicate worse prediction than the test-set mean baseline.

## Limitations

The sample is small (423 records), strongly skewed in some coded demographic categories, and sourced from a self-report survey. The 20% test set is consequently only 85 records; its metrics may vary substantially under a different split. Cross-validation and tuning are confined to the 338-row training partition, but the final test estimate is still uncertain. Ordinal codes simplify Likert/frequency scales as ordered numeric inputs. Dataset-level demographic code definitions are unavailable, so those fields were not modeled. The Mendeley record describes 423 records while the linked paper's method reports a sample of 321; the exact relationship between those counts is not resolved here. The model is an academic estimate of stated intention, not financial advice, actual investment, or causal evidence.

## Viva questions and answers

1. **What is the target?** `BI_SCORE`, the arithmetic mean of two published, same-construct, same-direction one-year investment-intention indicators.
2. **Why not use BI1 and BI2 as features?** They define the target; including them would leak it.
3. **Why exclude MUTUAL_FUNDS and BEH?** They refer to current behavior and dataset documentation identifies reverse coding / redundancy.
4. **Why use cross-validation?** To compare models across multiple training-only folds instead of relying on one validation split.
5. **Why a pipeline?** Imputation and scaling are fit separately within each fold, reducing preprocessing leakage.
6. **What does a prediction mean?** An estimated self-reported intention score from 1 to 7; it does not guarantee actual investment.
7. **What is the main limitation?** Small, imbalanced survey sample and unstable held-out estimate; predictions should not drive financial decisions.

## References

- Sourirajan, S. (Mendeley Data, 2022), *The role of habits in investing behaviors*, dataset version 1, DOI [10.17632/5mwtm4d25g.1](https://data.mendeley.com/datasets/5mwtm4d25g/1). Its record identifies the fields, 423-row dataset, no missing data, reverse-coded BEH, and concatenated GOAL field.
- Sourirajan, S. and Natarajan, R., *Do emotions, desires and habits influence mutual fund investing? A study using the Model of Goal-Directed Behavior*, International Journal of Bank Marketing. The linked author manuscript contains measurement Table 1 and the BI reliability results: [author manuscript](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).

Source CSV SHA-256 at analysis time: `98a782f559a786d6d50d4303b4c50f316f82b857ddd80d15f293f34ff151e9d0`.

## Reproducibility and files

Run from `BankMarketingPredictionSystem/`: `python ml/model2/run_model2.py`. The resulting full preprocessing/model pipeline and metadata are in `ml/model2/artifacts/`; generated profiles, metrics, splits, and figures are in `reports/model2/`; the separate derived dataset is `data/model2/model2_ready.csv`. The original CSV and all Model 1 files remain unmodified. App entry: `streamlit run ml/model2/app.py`.
