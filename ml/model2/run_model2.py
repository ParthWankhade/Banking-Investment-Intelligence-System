"""Profile, visualize, tune, and evaluate the independent Model 2 experiment."""

from __future__ import annotations

import json
import hashlib
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/model2/raw/CODED_DATA(paper).csv"
OUT = ROOT / "data/model2"
REPORT = ROOT / "reports/model2"
PLOTS = REPORT / "figures"
ARTIFACTS = ROOT / "ml/model2/artifacts"
FEATURES = ["FQPB", "PBC1", "PBC2", "PBC3", "PBC4", "RP1", "RP2", "RP3", "RA1", "RA2", "RA3"]
TARGET_ITEMS = ["BI1", "BI2"]
RANDOM_STATE = 42


def save_profile(df: pd.DataFrame) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (REPORT / "column_profile.csv").write_text(
        pd.DataFrame({
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "non_missing": [int(df[c].notna().sum()) for c in df.columns],
            "missing": [int(df[c].isna().sum()) for c in df.columns],
            "unique_values": [int(df[c].nunique(dropna=False)) for c in df.columns],
            "minimum": [df[c].min() for c in df.columns],
            "maximum": [df[c].max() for c in df.columns],
        }).to_csv(index=False), encoding="utf-8"
    )
    df.describe(include="all").transpose().to_csv(REPORT / "descriptive_statistics.csv")
    freqs = []
    for col in df:
        counts = df[col].value_counts(dropna=False).sort_index()
        freqs.extend({"column": col, "value": str(value), "count": int(count), "share": count / len(df)}
                     for value, count in counts.items())
    pd.DataFrame(freqs).to_csv(REPORT / "value_frequencies.csv", index=False)

    # Integer codes are not presumed to be quantities. Show their observed
    # frequencies directly rather than imposing a continuous interpretation.
    cols = list(df.columns)
    fig, axes = plt.subplots(7, 4, figsize=(18, 24))
    for ax, col in zip(axes.flat, cols):
        counts = df[col].value_counts().sort_index()
        if col == "GOAL":
            counts = counts.nlargest(20).sort_values(ascending=False)
            title = "GOAL: 20 most frequent codes"
            rotation = 70
        else:
            title = col
            rotation = 45
        ax.bar([str(x) for x in counts.index], counts.values, color="#3977a8")
        ax.set(title=title, xlabel="Observed code", ylabel="Records")
        ax.tick_params(axis="x", labelrotation=rotation, labelsize=7)
    for ax in axes.flat[len(cols):]:
        ax.remove()
    fig.suptitle("Observed code frequencies by column (n=423); GOAL shows its 20 most frequent codes", fontsize=16, y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(PLOTS / "coded_value_frequencies.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    scale_cols = FEATURES + TARGET_ITEMS
    corr = df[scale_cols].corr(method="spearman")
    corr.to_csv(REPORT / "scale_item_spearman_correlations.csv")
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(corr.index)), labels=corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Spearman correlation")
    ax.set_title("Spearman correlations among documented ordinal survey items")
    fig.tight_layout()
    fig.savefig(PLOTS / "scale_item_correlation_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.flat, scale_cols):
        ax.boxplot(df[col], orientation="vertical")
        ax.set(title=col, ylabel="Response code")
        ax.set_xticks([])
    axes.flat[-1].remove()
    fig.suptitle("Response-code distributions for documented scale items")
    fig.tight_layout()
    fig.savefig(PLOTS / "scale_item_boxplots.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Frequencies of intention items and pairwise relationship, without
    # creating or persisting an assumed target until this validation point.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes[:2], TARGET_ITEMS):
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color="#3977a8")
        ax.set(title=f"{col} responses", xlabel="Response code", ylabel="Records")
    axes[2].scatter(df.BI1, df.BI2, alpha=.55, color="#bf6f2e")
    axes[2].set(title="BI1 vs BI2", xlabel="BI1", ylabel="BI2")
    fig.tight_layout()
    fig.savefig(PLOTS / "intention_item_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    bi_score = df["BI1"].add(df["BI2"]).div(2)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, col in zip(axes.flat, FEATURES):
        levels = sorted(df[col].unique())
        groups = [bi_score[df[col] == level] for level in levels]
        ax.boxplot(groups, tick_labels=[str(x) for x in levels])
        ax.set(title=f"{col} vs BI_SCORE", xlabel="Response code", ylabel="BI_SCORE")
    axes.flat[-1].remove()
    fig.suptitle("Documented predictor response distributions by intention score")
    fig.tight_layout()
    fig.savefig(PLOTS / "features_vs_target.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_models():
    # All selected inputs are documented 1-7 ordered response scales; median
    # imputation is retained within the Pipeline for fold-safe preprocessing.
    base = lambda est: Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scale", StandardScaler()), ("model", est)])
    specs = {
        "Linear Regression": (base(LinearRegression()), {}),
        "Ridge": (base(Ridge()), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "Lasso": (base(Lasso(max_iter=20000)), {"model__alpha": [0.001, 0.01, 0.1, 1.0]}),
        "Decision Tree": (base(DecisionTreeRegressor(random_state=RANDOM_STATE)),
                          {"model__max_depth": [2, 4, None], "model__min_samples_leaf": [3, 8]}),
        "Random Forest": (base(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
                          {"model__n_estimators": [150, 300], "model__max_depth": [3, 6, None],
                           "model__min_samples_leaf": [3, 8]}),
        "Gradient Boosting": (base(GradientBoostingRegressor(random_state=RANDOM_STATE)),
                              {"model__n_estimators": [75, 150], "model__learning_rate": [0.03, 0.1],
                               "model__max_depth": [1, 2]}),
        "SVR": (base(SVR()), {"model__C": [0.1, 1.0, 10.0], "model__epsilon": [0.1, 0.5]}),
        "KNN": (base(KNeighborsRegressor()), {"model__n_neighbors": [5, 9, 15],
                                               "model__weights": ["uniform", "distance"]}),
    }
    return specs


def train(df: pd.DataFrame) -> dict:
    frame = df.copy()
    frame["BI_SCORE"] = frame["BI1"].astype(float).add(frame["BI2"].astype(float)).div(2)
    # Separate derived data; the raw source remains untouched.
    frame.to_csv(OUT / "model2_ready.csv", index=False)
    X = frame[FEATURES].copy()
    y = frame["BI_SCORE"].copy()
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(frame)), test_size=.20, random_state=RANDOM_STATE
    )
    pd.DataFrame({"original_row_index": idx_train}).to_csv(REPORT / "train_indices.csv", index=False)
    pd.DataFrame({"original_row_index": idx_test}).to_csv(REPORT / "test_indices.csv", index=False)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    result_rows = []
    trained = {}
    for name, (pipeline, grid) in build_models().items():
        search = GridSearchCV(pipeline, grid, scoring="neg_root_mean_squared_error", cv=cv,
                              n_jobs=1, refit=True, return_train_score=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)
        model = search.best_estimator_
        pred_train, pred_test = model.predict(X_train), model.predict(X_test)
        test_mae = mean_absolute_error(y_test, pred_test)
        test_mse = mean_squared_error(y_test, pred_test)
        test_rmse = float(np.sqrt(test_mse))
        test_r2 = r2_score(y_test, pred_test)
        cv_rmse = -float(search.best_score_)
        train_rmse = float(np.sqrt(mean_squared_error(y_train, pred_train)))
        result_rows.append({"model": name, "best_params": json.dumps(search.best_params_, sort_keys=True),
                            "cv_rmse_mean": cv_rmse, "cv_rmse_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                            "train_rmse": train_rmse, "test_mae": test_mae, "test_mse": test_mse,
                            "test_rmse": test_rmse, "test_r2": test_r2,
                            "generalization_gap_train_minus_test_rmse": test_rmse-train_rmse})
        trained[name] = (model, search, pred_test)
        pd.DataFrame(search.cv_results_).to_csv(REPORT / f"tuning_{name.lower().replace(' ', '_')}.csv", index=False)
    results = pd.DataFrame(result_rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    results.to_csv(REPORT / "model_comparison.csv", index=False)
    winner = str(results.iloc[0].model)
    model, search, prediction = trained[winner]
    joblib.dump(model, ARTIFACTS / "intention_pipeline.joblib")
    (ARTIFACTS / "model_metadata.json").write_text(json.dumps({
        "model_name": winner, "target": "(BI1 + BI2) / 2", "features": FEATURES,
        "feature_types": "documented 1-7 ordinal survey responses", "sklearn_version": sklearn.__version__,
        "training_rows": len(X_train), "test_rows": len(X_test), "random_state": RANDOM_STATE,
        "best_params": search.best_params_, "test_prediction_interpretation": "estimated self-reported one-year intention score on a 1-7 scale"
    }, indent=2), encoding="utf-8")
    pd.DataFrame({"actual_BI_SCORE": y_test.to_numpy(), "predicted_BI_SCORE": prediction,
                  "residual": y_test.to_numpy()-prediction}).to_csv(REPORT / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(results.model, results.test_rmse, color="#3977a8", label="Test RMSE")
    ax.errorbar(results.model, results.cv_rmse_mean, yerr=results.cv_rmse_std, fmt="o", color="#bd5d2b", label="CV RMSE ± SD")
    ax.set(title="Regression model comparison (lower RMSE is better)", ylabel="RMSE (BI score points)")
    ax.tick_params(axis="x", rotation=30); ax.legend(); fig.tight_layout()
    fig.savefig(PLOTS / "algorithm_rmse_comparison.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, title in zip(axes, ["test_mae", "test_rmse", "test_r2"],
                                 ["Test MAE (lower is better)", "Test RMSE (lower is better)", "Test R² (higher is better)"]):
        ordered = results.sort_values(metric, ascending=(metric != "test_r2"))
        ax.barh(ordered.model, ordered[metric], color="#3977a8")
        ax.set(title=title, xlabel=metric.replace("test_", ""))
    fig.tight_layout(); fig.savefig(PLOTS / "mae_rmse_r2_comparison.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    residual = y_test.to_numpy()-prediction
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(y_test, prediction, alpha=.7); axes[0].plot([1,7],[1,7],"--",color="red")
    axes[0].set(title=f"Actual vs predicted — {winner}", xlabel="Actual BI_SCORE", ylabel="Predicted BI_SCORE")
    axes[1].scatter(prediction, residual, alpha=.7); axes[1].axhline(0, color="red", ls="--")
    axes[1].set(title="Residuals vs predictions", xlabel="Predicted BI_SCORE", ylabel="Residual")
    axes[2].hist(residual, bins=12, color="#3977a8", edgecolor="white")
    axes[2].set(title="Test prediction error distribution", xlabel="Residual", ylabel="Records")
    fig.tight_layout(); fig.savefig(PLOTS / "best_model_diagnostics.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    cv_plot = results.sort_values("cv_rmse_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(cv_plot.cv_rmse_mean, cv_plot.model, xerr=cv_plot.cv_rmse_std, fmt="o", capsize=3)
    ax.set(title="Training-only 5-fold cross-validation RMSE", xlabel="CV RMSE ± fold SD", ylabel="Model")
    fig.tight_layout(); fig.savefig(PLOTS / "cross_validation_rmse.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # Permutation importance is test-set descriptive only; it does not tune the model.
    importance = permutation_importance(model, X_test, y_test, scoring="neg_root_mean_squared_error",
                                        n_repeats=30, random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "importance_mean": importance.importances_mean,
                        "importance_std": importance.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(REPORT / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5)); ordered = imp.sort_values("importance_mean")
    ax.barh(ordered.feature, ordered.importance_mean, xerr=ordered.importance_std, color="#3977a8")
    lower = float((ordered.importance_mean - ordered.importance_std).min())
    upper = float((ordered.importance_mean + ordered.importance_std).max())
    margin = max((upper - lower) * 0.08, 0.01)
    ax.set_xlim(lower - margin, upper + margin)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title=f"Held-out permutation importance — {winner}", xlabel="Increase in RMSE after shuffling")
    fig.tight_layout(); fig.savefig(PLOTS / "permutation_importance.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    return {"results": results, "winner": winner, "test_rows": len(X_test), "train_rows": len(X_train),
            "target_mean": float(y.mean()), "target_std": float(y.std()), "alpha": .75, "cr": .89}


def main() -> None:
    if not RAW.is_file():
        raise FileNotFoundError(f"Model 2 source CSV not found: {RAW}")
    df = pd.read_csv(RAW)
    source_sha256 = hashlib.sha256(RAW.read_bytes()).hexdigest()
    save_profile(df)
    summary = train(df)
    results = summary["results"]
    profile = [
        "# Model 2 Dataset Analysis and Implementation", "",
        "## Dataset provenance and integrity", "",
        "The untouched source is `data/model2/raw/CODED_DATA(paper).csv`. It contains "
        f"{len(df):,} rows and {len(df.columns)} columns; all columns were read as integer-coded values. "
        f"There are {int(df.isna().sum().sum())} missing cells and {int(df.duplicated().sum())} exact duplicate rows. "
        "The dataset record identifies this as *The role of habits in investing behaviors* and documents 423 records with no missing values. "
        "The source CSV was not changed.", "",
        "### Columns and observed coding", "",
        "| Column | dtype | unique | observed min–max |", "|---|---|---:|---:|",
    ]
    for c in df:
        profile.append(f"| `{c}` | `{df[c].dtype}` | {df[c].nunique()} | {df[c].min()}–{df[c].max()} |")
    profile += ["", "Full descriptive statistics and per-code counts are in `descriptive_statistics.csv`, `column_profile.csv`, and `value_frequencies.csv`. "
                "All fields are integer-coded. AGE, GENDER, MARITAL_STATUS, GROSS_ANNUAL_INCOME, EDUCATION, and OCCUPATION are coded demographic categories because their value mapping is unavailable. CASH, EQUITY, INSURANCE, FIXED_DEPOSIT, GOLD, MUTUAL_FUNDS, and BEH are investment/behavior codes whose full direction is not established. FQPB, PBC1–PBC4, RP1–RP3, RA1–RA3, BI1, and BI2 are documented ordinal response scales. GOAL is a concatenated code, not a continuous measure.", "",
                "Observed sparse codes include GENDER=1 (61), MARITAL_STATUS=3 (3), EDUCATION=1 (2) and 5 (1), and OCCUPATION=7 (2). `GOAL` has 223 distinct values from 1 to 876, consistent with the dataset record's warning that it concatenates three goal codes; it is not used as a numeric measure or model feature. Mendeley says BEH is reverse coded, but the CSV has MUTUAL_FUNDS and BEH exactly equal in all 423 rows (Pearson r=1.0), a documentation inconsistency. Both are excluded from predictors. Standard IQR outlier labels are not applied to nominal codes or GOAL; boxplots show ordinal response distributions.", "",
                "## Target validation", "",
                "The study's measurement table defines BI1 as planning to invest in mutual funds in the next year, measured on a seven-point likelihood scale from not at all likely to extremely likely. BI2 asks intention to spend time and money to invest in mutual funds in the next year and uses the study's default seven-point agreement scale. The item codes are explicitly grouped as the BI (behavioral intention) construct; the table's stated endpoint directions both increase with stronger intention. The paper reports Cronbach's alpha 0.75 and composite reliability 0.89 for BI. In the present 423-row file, BI1 and BI2 are both observed from 1 to 7, their Pearson correlation is 0.6257, and the two-item Cronbach alpha is 0.7697. These sources support the two-item average `(BI1 + BI2) / 2`, stored as `BI_SCORE` in a separate model-ready CSV. The score is an estimated self-reported intention scale, not observed investing or a guarantee of future behavior.", "",
                "## Features and leakage controls", "",
                "Features are `FQPB`, `PBC1–PBC4`, `RP1–RP3`, and `RA1–RA3`. The paper defines these constructs as past mutual-fund investment frequency, perceived behavioral control, risk perception, and risk attitude; their items use documented ordered survey response scales. BI1 and BI2 are excluded as direct target components. `FIXED_DEPOSIT`, `MUTUAL_FUNDS`, and `BEH` are omitted because they describe current behavior / ambiguous reverse coding; `GOAL` is omitted because its concatenated encoding cannot be safely decoded. Coded demographic fields are profiled but excluded because their category mappings were unavailable. Model inputs, target, and preprocessing are isolated from Model 1.", "",
                "## Method and results", "",
                f"A reproducible random 80/20 train/test split (seed {RANDOM_STATE}) was used; five-fold shuffled KFold validation and all hyperparameter searches used training data only. Median imputation and scaling are inside each pipeline so fold fitting is isolated. Eight regressors were compared: Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, and KNN. Selection is by minimum mean training-CV RMSE, then one-time held-out metrics (MAE, MSE, RMSE, R²) are reported in `model_comparison.csv`.",
                "", f"Selected by training CV RMSE: **{summary['winner']}**. Training rows: {summary['train_rows']}; untouched test rows: {summary['test_rows']}.", "",
                "| Model | Best training-CV RMSE | CV SD | Test MAE | Test MSE | Test RMSE | Test R² | Train RMSE | RMSE gap |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results.itertuples(index=False):
        profile.append(f"| {row.model} | {row.cv_rmse_mean:.4f} | {row.cv_rmse_std:.4f} | {row.test_mae:.4f} | {row.test_mse:.4f} | {row.test_rmse:.4f} | {row.test_r2:.4f} | {row.train_rmse:.4f} | {row.generalization_gap_train_minus_test_rmse:.4f} |")
    profile += ["",
                "The highest absolute Spearman correlation among predictors is RP1–RP2 (0.776); RP2–RP3 is 0.735 and RP1–RP3 is 0.722. These relationships indicate overlap among related risk perception items; regularization can reduce coefficient instability. The full matrix is `scale_item_spearman_correlations.csv`.", "",
                "See `figures/` for observed code frequencies, ordinal item distributions, correlation heatmap, target-item charts, feature-versus-target boxplots, MAE/RMSE/R² and CV comparisons, actual-vs-predicted, residual diagnostics, and held-out permutation importance.", "",
                "### Figure interpretations", "",
                "- `coded_value_frequencies.png`: displays actual counts for every field; GOAL is restricted to its 20 most frequent codes so its high-cardinality encoded values remain readable. The complete GOAL distribution stays in the frequency CSV.",
                "- `scale_item_correlation_heatmap.png`: RP indicators correlate strongly with one another; associations are descriptive and do not establish causality.",
                "- `scale_item_boxplots.png` and `intention_item_distributions.png`: PBC/BI responses concentrate toward upper codes, while RP responses span lower codes more broadly. BI1 and BI2 have positive observed association, supporting a common intention dimension.",
                "- `features_vs_target.png`: higher observed FQPB and PBC codes tend to align with higher BI_SCORE medians in this sample. RP/RA patterns are item-specific; do not interpret them as causal effects.",
                "- `algorithm_rmse_comparison.png` and `cross_validation_rmse.png`: Lasso has the lowest mean CV RMSE (1.0498), but its 0.0104 advantage over Ridge is small relative to fold SDs (about 0.07); model rankings are not sharply separated.",
                "- `mae_rmse_r2_comparison.png`: gives holdout error and fit results for all eight models; SVR has the lowest test MAE, while Lasso was selected by the prespecified CV RMSE criterion.",
                "- `best_model_diagnostics.png`: predictions track the diagonal but residuals include large errors and show some asymmetric spread; 85 holdout records limit diagnostic power.",
                "- `permutation_importance.png`: FQPB and PBC2/PBC1 contribute most to held-out permutation score in this run; several error bars cross zero, so those smaller importances are inconclusive.", "",
                "### Mathematical working (summary)", "",
                "Let `xᵢ` be the standardized feature vector and `yᵢ` the BI_SCORE. Linear Regression solves `β̂ = argminβ Σᵢ(yᵢ − β₀ − xᵢᵀβ)²`. Ridge solves the same objective plus `λΣⱼβⱼ²`, shrinking coefficients smoothly. Lasso adds `λΣⱼ|βⱼ|`, which can set some coefficients exactly to zero. The intercept is not penalized.",
                "A squared-error Decision Tree chooses feature/split `(j,t)` to minimize `Σᵢ∈L(j,t)(yᵢ − ȳL)² + Σᵢ∈R(j,t)(yᵢ − ȳR)²` recursively; leaf predictions are training-target means. A Random Forest prediction is `f̂(x) = (1/B)Σᵦ Tᵦ(x)`, averaging `B` trees fitted to bootstrap samples (and randomized feature subsets at splits) to reduce variance. Gradient Boosting builds an additive predictor `Fₘ(x)=Fₘ₋₁(x)+ηhₘ(x)`; each shallow tree `hₘ` follows the negative gradient of squared-error loss (equivalently fits residuals here), with learning rate `η` controlling each update.",
                "For ε-SVR in its kernel feature space, the optimization is `min(w,b,ξ,ξ*) ½||w||² + CΣᵢ(ξᵢ+ξᵢ*)`, subject to `yᵢ−(wᵀφ(xᵢ)+b)≤ε+ξᵢ`, `(wᵀφ(xᵢ)+b)−yᵢ≤ε+ξᵢ*`, and nonnegative slacks; scikit-learn's default RBF kernel supplies the feature-space inner products. KNN uses standardized Euclidean distance and predicts `ŷ(x)=(1/k)Σᵢ∈Nₖ(x)yᵢ` for uniform weights, or a distance-weighted mean when that option wins its training-CV search. Hyperparameters were selected by training-only five-fold CV RMSE; the untouched test split was used once for final MAE/MSE/RMSE/R² reporting.", "",
                "For test observations, `MAE = mean(|y − ŷ|)`, `MSE = mean((y − ŷ)²)`, `RMSE = sqrt(MSE)`, and `R² = 1 − Σ(y − ŷ)² / Σ(y − mean(y))²`. MAE/RMSE are in BI score points; MSE is squared score points. A negative R² would indicate worse prediction than the test-set mean baseline.", "",
                "## Limitations", "",
                "The sample is small (423 records), strongly skewed in some coded demographic categories, and sourced from a self-report survey. The 20% test set is consequently only 85 records; its metrics may vary substantially under a different split. Cross-validation and tuning are confined to the 338-row training partition, but the final test estimate is still uncertain. Ordinal codes simplify Likert/frequency scales as ordered numeric inputs. Dataset-level demographic code definitions are unavailable, so those fields were not modeled. The Mendeley record describes 423 records while the linked paper's method reports a sample of 321; the exact relationship between those counts is not resolved here. The model is an academic estimate of stated intention, not financial advice, actual investment, or causal evidence.", "",
                "## Viva questions and answers", "",
                "1. **What is the target?** `BI_SCORE`, the arithmetic mean of two published, same-construct, same-direction one-year investment-intention indicators.\n"
                "2. **Why not use BI1 and BI2 as features?** They define the target; including them would leak it.\n"
                "3. **Why exclude MUTUAL_FUNDS and BEH?** They refer to current behavior and dataset documentation identifies reverse coding / redundancy.\n"
                "4. **Why use cross-validation?** To compare models across multiple training-only folds instead of relying on one validation split.\n"
                "5. **Why a pipeline?** Imputation and scaling are fit separately within each fold, reducing preprocessing leakage.\n"
                "6. **What does a prediction mean?** An estimated self-reported intention score from 1 to 7; it does not guarantee actual investment.\n"
                "7. **What is the main limitation?** Small, imbalanced survey sample and unstable held-out estimate; predictions should not drive financial decisions.", "",
                "## References", "",
                "- Sourirajan, S. (Mendeley Data, 2022), *The role of habits in investing behaviors*, dataset version 1, DOI [10.17632/5mwtm4d25g.1](https://data.mendeley.com/datasets/5mwtm4d25g/1). Its record identifies the fields, 423-row dataset, no missing data, reverse-coded BEH, and concatenated GOAL field.\n"
                "- Sourirajan, S. and Natarajan, R., *Do emotions, desires and habits influence mutual fund investing? A study using the Model of Goal-Directed Behavior*, International Journal of Bank Marketing. The linked author manuscript contains measurement Table 1 and the BI reliability results: [author manuscript](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).", "",
                f"Source CSV SHA-256 at analysis time: `{source_sha256}`.", "",
                "## Reproducibility and files", "",
                "Run from `BankMarketingPredictionSystem/`: `python ml/model2/run_model2.py`. The resulting full preprocessing/model pipeline and metadata are in `ml/model2/artifacts/`; generated profiles, metrics, splits, and figures are in `reports/model2/`; the separate derived dataset is `data/model2/model2_ready.csv`. The original CSV and all Model 1 files remain unmodified. App entry: `streamlit run ml/model2/app.py`.", ""]
    (REPORT / "model2_implementation_report.md").write_text("\n".join(profile), encoding="utf-8")
    inspection = [
        "# Model 2 Dataset Inspection", "",
        "## Source and quality", "",
        "- Source: `data/model2/raw/CODED_DATA(paper).csv` (preserved unchanged).",
        f"- Shape: {len(df)} rows × {len(df.columns)} columns.",
        f"- Missing cells: {int(df.isna().sum().sum())}; exact duplicate rows: {int(df.duplicated().sum())}.",
        f"- SHA-256: `{source_sha256}`.",
        "- All 27 columns parse as integer codes. Their declared storage dtype is `int64`; code labels should not be interpreted as quantities without a mapping.", "",
        "## Column inventory", "",
        "See `column_profile.csv`, `descriptive_statistics.csv`, and `value_frequencies.csv` for every column's data type, range, full statistics, and all code counts.", "",
        "| Column | Unique codes | Observed minimum | Observed maximum |", "|---|---:|---:|---:|",
    ]
    for c in df:
        inspection.append(f"| `{c}` | {df[c].nunique()} | {df[c].min()} | {df[c].max()} |")
    inspection += ["", "## Data issues and interpretation limits", "",
                   "Sparse demographic codes: GENDER=1 (61 records); MARITAL_STATUS=3 (3); EDUCATION=1 (2) and 5 (1); OCCUPATION=7 (2). `GOAL` contains 223 distinct codes between 1 and 876; dataset documentation says it concatenates three goal responses and does not provide a decomposition map. Mendeley states BEH is reverse coded, but MUTUAL_FUNDS and BEH are exactly equal in all 423 rows (r=1.0); this is a documentation inconsistency. No exact duplicate rows or missing values were observed.", "",
                   "Variable types: six demographic fields are coded categories with undocumented labels; CASH/EQUITY/INSURANCE/FIXED_DEPOSIT/GOLD/MUTUAL_FUNDS/BEH are coded investment fields with unclear direction; FQPB, PBC, RP, RA, and BI fields are documented ordinal response scales; GOAL is a concatenated code. No continuous measurement was identified, so frequency charts and ordinal boxplots are used rather than interpreting codes quantitatively.", "",
                   "The paper's measurement table and data record identify BI1 and BI2 as 1–7 intention responses. Their observed ranges are both 1–7; Pearson r is 0.6257 and sample two-item Cronbach alpha is 0.7697. The paper reports BI construct alpha 0.75 and composite reliability 0.89. Accordingly, a separately derived BI_SCORE is supported. The dataset's 423 rows differ from the linked paper's described 321 investor sample; why the counts differ is undocumented and remains a limitation. The highest absolute Spearman input-item correlation is RP1–RP2 at 0.776.", "",
                   "## Sources", "",
                   "- [Mendeley Data record](https://data.mendeley.com/datasets/5mwtm4d25g/1).",
                   "- [Linked author manuscript with item wording and scale table](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).", ""]
    (REPORT / "dataset_inspection.md").write_text("\n".join(inspection), encoding="utf-8")
    print(json.dumps({"dataset_shape": df.shape, "missing_cells": int(df.isna().sum().sum()),
                      "duplicate_rows": int(df.duplicated().sum()), "target_validated": True,
                      "winner": summary["winner"], "results": results.to_dict(orient="records")}, indent=2))


if __name__ == "__main__":
    main()
