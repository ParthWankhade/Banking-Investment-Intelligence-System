"""Read-only Model 2, decision-support, laboratory and learning pages."""

from __future__ import annotations

import json
import hashlib
from html import escape
import math
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from utils.dashboard import PROJECT_ROOT, render_page_header, render_section_heading
from utils import prediction as prediction_service
from utils.prediction import (
    get_model_schema,
    load_model_for_page,
    predict_model_results,
    validate_model_values,
)

M2_FEATURES = ["FQPB", "PBC1", "PBC2", "PBC3", "PBC4", "RP1", "RP2", "RP3", "RA1", "RA2", "RA3"]
_M1_CACHE_SIGNATURE = None
_M1_CACHE_LOCK = threading.Lock()
M2_HELP = {
    "FQPB": "Past-year mutual-fund investment frequency. The 1–7 scale anchors are not included in the available project documentation.",
    **{f"PBC{i}": f"Perceived behavioral control item {i}; use the ordered 1–7 source response. Full wording and scale anchors are unavailable." for i in range(1, 5)},
    **{f"RP{i}": f"Risk perception item {i}; use the ordered 1–7 source response. Full wording and scale anchors are unavailable." for i in range(1, 4)},
    **{f"RA{i}": f"Risk attitude item {i}; use the ordered 1–7 source response. Full wording and scale anchors are unavailable." for i in range(1, 4)},
}
M2_LABELS = {
    "FQPB": "Past-year mutual-fund investment frequency",
    **{f"PBC{i}": f"Perceived behavioral control item {i}" for i in range(1, 5)},
    **{f"RP{i}": f"Risk perception item {i}" for i in range(1, 4)},
    **{f"RA{i}": f"Risk attitude item {i}" for i in range(1, 4)},
}
M2_COLUMN_DESCRIPTIONS = {
    "AGE": "Coded age band; category mapping unavailable.", "GENDER": "Coded gender category; mapping unavailable.",
    "MARITAL_STATUS": "Coded marital-status category; mapping unavailable.", "GROSS_ANNUAL_INCOME": "Coded income band; mapping unavailable.",
    "EDUCATION": "Coded education category; mapping unavailable.", "OCCUPATION": "Coded occupation category; mapping unavailable.",
    "CASH": "Coded cash investment/behavior response; direction not fully established.", "EQUITY": "Coded equity investment/behavior response; direction not fully established.",
    "INSURANCE": "Coded insurance response; direction not fully established.", "FIXED_DEPOSIT": "Coded fixed-deposit response; excluded from predictors.",
    "GOLD": "Coded gold response; direction not fully established.", "MUTUAL_FUNDS": "Coded mutual-fund behavior response; equals BEH in this file.",
    "BEH": "Documented as reverse-coded, but equals MUTUAL_FUNDS in this file; discrepancy unresolved.",
    "RP1": "Risk-perception ordinal item 1 (1–7).", "RP2": "Risk-perception ordinal item 2 (1–7).", "RP3": "Risk-perception ordinal item 3 (1–7).",
    "RA1": "Risk-attitude ordinal item 1 (1–7).", "RA2": "Risk-attitude ordinal item 2 (1–7).", "RA3": "Risk-attitude ordinal item 3 (1–7).",
    "FQPB": "Past mutual-fund investment frequency (1–7).", "PBC1": "Perceived behavioral control ordinal item 1 (1–7).",
    "PBC2": "Perceived behavioral control ordinal item 2 (1–7).", "PBC3": "Perceived behavioral control ordinal item 3 (1–7).", "PBC4": "Perceived behavioral control ordinal item 4 (1–7).",
    "GOAL": "Concatenated code from three goal responses; decomposition map unavailable.",
    "BI1": "One-year mutual-fund investment likelihood; BI_SCORE component (1–7).", "BI2": "One-year investment time/money intention; BI_SCORE component (1–7).",
}


@st.cache_resource(show_spinner="Loading the saved Model 2 Lasso pipeline…")
def _load_m2(artifact_digest: str, metadata_digest: str):
    artifact = PROJECT_ROOT / "ml/model2/artifacts/intention_pipeline.joblib"
    metadata_path = PROJECT_ROOT / "ml/model2/artifacts/model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sklearn.__version__ != metadata["sklearn_version"]:
        raise RuntimeError(f"Model 2 requires scikit-learn {metadata['sklearn_version']}; runtime is {sklearn.__version__}.")
    if (metadata.get("features") != M2_FEATURES
            or metadata.get("model_name") != "Lasso"
            or metadata.get("target") != "(BI1 + BI2) / 2"):
        raise RuntimeError("Model 2 artifact metadata does not match the expected schema/model.")
    model = joblib.load(artifact)
    if (list(getattr(model, "feature_names_in_", [])) != M2_FEATURES
            or list(getattr(model, "named_steps", {})) != ["imputer", "scale", "model"]
            or type(model.named_steps["model"]).__name__ != "Lasso"
            or not callable(getattr(model, "predict", None))):
        raise RuntimeError("Model 2 saved pipeline does not match the expected Lasso/preprocessing contract.")
    return model, metadata


def _get_m2():
    """Check required resources on every rerun and invalidate cache on content changes."""
    artifact = PROJECT_ROOT / "ml/model2/artifacts/intention_pipeline.joblib"
    metadata = PROJECT_ROOT / "ml/model2/artifacts/model_metadata.json"
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in (artifact, metadata) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required Model 2 resource(s): " + ", ".join(missing))
    artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    metadata_digest = hashlib.sha256(metadata.read_bytes()).hexdigest()
    return _load_m2(artifact_digest, metadata_digest)


def _predict_m2(values: dict[str, object]) -> float:
    """Validate one complete survey profile and run the saved Model 2 pipeline."""
    missing = [name for name in M2_FEATURES if values.get(name) is None]
    if missing:
        raise ValueError("Enter all required responses (1–7): " + ", ".join(missing))
    for name in M2_FEATURES:
        value = values[name]
        if (not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(float(value))
                or not 1 <= float(value) <= 7
                or float(value) != int(value)):
            raise ValueError("Every response must be a whole-number value from 1 to 7.")
    model, _ = _get_m2()
    prediction = float(model.predict(pd.DataFrame([[values[name] for name in M2_FEATURES]], columns=M2_FEATURES))[0])
    if not math.isfinite(prediction):
        raise ValueError("Model returned a non-finite score")
    return prediction


def _csv(relative: str) -> pd.DataFrame:
    path = PROJECT_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    return pd.read_csv(path)


def ensure_model1_cache_current() -> bool:
    """Invalidate the protected Model 1 resource cache if its files changed."""
    global _M1_CACHE_SIGNATURE
    paths = (
        prediction_service.MODEL_PATH,
        prediction_service.TRAINING_CONFIG_PATH,
        prediction_service.FEATURE_METADATA_PATH,
    )
    signature = []
    missing = []
    for path in paths:
        try:
            stat = path.stat()
            signature.append((str(path), stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            signature.append((str(path), None, None))
            missing.append(str(path.relative_to(PROJECT_ROOT)))
    current = tuple(signature)
    with _M1_CACHE_LOCK:
        if _M1_CACHE_SIGNATURE != current:
            prediction_service._load_saved_pipeline.clear()
            _M1_CACHE_SIGNATURE = current
    if missing:
        st.error("Model 1 saved resources are missing: " + ", ".join(missing) + ". Restore the matching Model 1 artifact and metadata; no substitute is used.")
        return False
    return True


def _show_m2_unavailable(exc: Exception) -> None:
    st.error(f"Model 2 artifact or report is unavailable: {exc}")


def _m2_form(form_key: str, *, compact: bool = False):
    values = {}
    with st.form(form_key):
        st.caption(
            "Use the ordered 1–7 source responses. The questionnaire wording and scale "
            "anchors are unavailable for most items; do not infer endpoint meanings. "
            "For FQPB, the documented coding is 1=Never to 7=Very many times."
        )
        cols = st.columns(3)
        for index, feature in enumerate(M2_FEATURES):
            with cols[index % 3]:
                st.markdown(f"**{M2_LABELS[feature]}**")
                st.caption(f"Source code: `{feature}`")
                values[feature] = st.number_input(
                    "Response value (1–7)", min_value=1, max_value=7, value=None, step=1,
                    help=M2_HELP[feature], key=f"{form_key}_{feature}",
                )
        submitted = st.form_submit_button("Estimate intention score", type="primary")
    result_key = f"{form_key}_result"
    if not submitted:
        return st.session_state.get(result_key)
    try:
        st.session_state[result_key] = None
        prediction = _predict_m2(values)
        st.session_state[result_key] = prediction
        return prediction
    except Exception as exc:  # surfaced as an actionable page error
        st.error(f"Model 2 prediction failed: {exc}")
        return None


def _display_m2_prediction(value: float | None) -> None:
    if value is None:
        return
    st.metric("Estimated BI_SCORE", f"{value:.2f} / 7")
    if not 1 <= value <= 7:
        st.warning("The raw regression estimate is outside the questionnaire's 1–7 interval. It has not been clipped.")
    st.caption("This is an estimate of stated one-year intention, not observed investment or a guarantee of future behavior; it is not financial advice.")


def render_model2_page(section: str) -> None:
    """Render one of the seven integrated Model 2 pages."""
    descriptions = {
        "explorer": ("Investment Dataset Explorer", "Inspect the independently sourced investment-intention survey dataset and its documented fields."),
        "eda": ("Investment EDA & Analytics", "Explore observed distributions and fitted-model diagnostics from Model 2 artifacts."),
        "preprocessing": ("Investment Data Preprocessing", "Review the validated target construction, feature selection and fold-contained transformations."),
        "development": ("Investment Model Development", "Compare eight regression algorithms using their actual training-CV and holdout results."),
        "cv": ("Investment Train/Test & Cross-Validation", "Inspect the persisted 338/85 split and training-only five-fold results."),
        "evaluation": ("Investment Model Evaluation", "Review independently held-out regression performance, diagnostics and limitations."),
        "prediction": ("Investment Intention Prediction", "Estimate the documented intention score using the saved Lasso pipeline."),
    }
    title, description = descriptions[section]
    render_page_header(title, description, eyebrow="Layer 2 · Investment intention")
    try:
        comparison = _csv("reports/model2/model_comparison.csv")
    except Exception as exc:
        comparison = None
        _show_m2_unavailable(exc)

    if section == "explorer":
        try:
            data = _csv("data/model2/raw/CODED_DATA(paper).csv")
            profile = _csv("reports/model2/column_profile.csv")
            st.metric("Records", f"{len(data):,}")
            st.metric("Original columns", f"{len(data.columns)}")
            st.caption(f"Missing cells: {int(data.isna().sum().sum())}; exact duplicate rows: {int(data.duplicated().sum())}.")
            profile.insert(1, "description", profile["column"].map(M2_COLUMN_DESCRIPTIONS).fillna("Description unavailable in source documentation."))
            st.dataframe(profile, hide_index=True, width="stretch")
            with st.expander("Preview original records"):
                st.dataframe(data.head(25), hide_index=True, width="stretch")
            st.markdown("**Target:** `BI_SCORE = (BI1 + BI2) / 2`. Both target items are excluded from predictors. The 11 predictors are FQPB, four PBC items, three RP items and three RA items.")
            st.warning("Codebook limitations: demographics and several investment codes lack category mappings; GOAL is a concatenated code. Dataset documentation reports 423 records, while the linked paper reports 321; the difference is unresolved. The source also says BEH is reverse-coded although this file's BEH column equals MUTUAL_FUNDS row-for-row.")
        except Exception as exc:
            _show_m2_unavailable(exc)
    elif section == "eda":
        chart_paths = [
            ("coded_value_frequencies.png", "Observed coded-value frequencies. GOAL shows its 20 most frequent values."),
            ("scale_item_correlation_heatmap.png", "Spearman correlations among ordinal scale items; association is not causal evidence."),
            ("scale_item_boxplots.png", "Ordinal item distributions by response code."),
            ("intention_item_distributions.png", "Distributions of BI1 and BI2, the target components."),
            ("features_vs_target.png", "Observed feature versus target patterns; descriptive only."),
        ]
        for filename, caption in chart_paths:
            path = PROJECT_ROOT / "reports/model2/figures" / filename
            if path.is_file():
                st.image(str(path), caption=caption, width="stretch")
            else:
                st.error(f"Missing Model 2 figure: {filename}")
        st.info("The dataset is small and ordinal codes should not be treated as continuous measures without care.")
    elif section == "preprocessing":
        st.markdown("- Checked 423 × 27 raw records: zero missing cells and zero exact duplicate rows.\n- Constructed `BI_SCORE` as the arithmetic mean of BI1 and BI2 in a separate model-ready file.\n- Excluded BI1/BI2 (target leakage), ambiguous current-behavior/demographic fields, and concatenated GOAL.\n- Used 11 documented ordinal survey predictors.\n- Split once into 338 training and 85 holdout records (seed 42).\n- Median imputation and standard scaling are pipeline steps, fitted within every CV fold and the final training fit.\n- No one-hot encoding is used for Model 2; predictors are ordered 1–7 survey responses.")
        st.caption("The raw Model 2 CSV is retained; transformations and the model are separate from Model 1.")
    elif section in {"development", "cv", "evaluation"}:
        if comparison is None:
            return
        if section == "development":
            st.markdown("All searches used the same shuffled five-fold training CV, compact GridSearchCV parameter grids and negative RMSE scoring. The saved best Lasso is selected on mean CV RMSE.")
            results = comparison.rename(columns={"model": "Algorithm", "cv_rmse_mean": "Mean CV RMSE", "cv_rmse_std": "CV RMSE SD", "test_rmse": "Holdout RMSE", "test_r2": "Holdout R²"})
            st.dataframe(results[["Algorithm", "Mean CV RMSE", "CV RMSE SD", "Holdout RMSE", "Holdout R²"]], hide_index=True, width="stretch")
            st.markdown("**Algorithms:** Linear Regression (least-squares baseline); Ridge (L2-shrunk linear model); Lasso (sparse L1-shrunk model); Decision Tree (piecewise mean predictions); Random Forest (averaged bootstrapped trees); Gradient Boosting (sequential loss correction); SVR (epsilon-insensitive kernel regression); KNN (neighbor averaging). Tuning CSVs are retained for each algorithm.")
            tuning_files = {
                "Linear Regression": "linear_regression", "Ridge": "ridge", "Lasso": "lasso",
                "Decision Tree": "decision_tree", "Random Forest": "random_forest",
                "Gradient Boosting": "gradient_boosting", "SVR": "svr", "KNN": "knn",
            }
            selected_tuning = st.selectbox("Inspect saved tuning results", list(tuning_files))
            try:
                tuning = _csv(f"reports/model2/tuning_{tuning_files[selected_tuning]}.csv")
                tuning_view = pd.DataFrame({
                    "Parameter combination": tuning["params"],
                    "Mean CV RMSE": -tuning["mean_test_score"],
                    "CV RMSE SD": tuning["std_test_score"],
                    "CV rank (1 is best)": tuning["rank_test_score"],
                }).sort_values("CV rank (1 is best)")
                st.dataframe(tuning_view, hide_index=True, width="stretch")
            except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
                st.error(f"Saved tuning results are unavailable or invalid for {selected_tuning}: {exc}")
            st.image(str(PROJECT_ROOT / "reports/model2/figures/algorithm_rmse_comparison.png"), caption="Saved algorithm comparison figure; selected model ordering uses training-CV RMSE.", width="stretch")
        if section == "cv":
            tr = _csv("reports/model2/train_indices.csv")
            te = _csv("reports/model2/test_indices.csv")
            st.write(f"Training records: **{len(tr)}** · Holdout records: **{len(te)}** · Seed: **42** · Folds: **5**")
            st.dataframe(comparison[["model", "cv_rmse_mean", "cv_rmse_std"]].rename(columns={"model": "Algorithm", "cv_rmse_mean": "Mean CV RMSE", "cv_rmse_std": "CV standard deviation"}), hide_index=True, width="stretch")
            st.image(str(PROJECT_ROOT / "reports/model2/figures/cross_validation_rmse.png"), caption="Fold-based CV RMSE; model rankings are close relative to fold variation.", width="stretch")
            st.caption("All tuning and CV were training-only. The test split was reserved for final comparison and was not used in selection.")
        if section == "evaluation":
            best = comparison.loc[comparison.model == "Lasso"].iloc[0]
            kpis = st.columns(4)
            for col, label, key in zip(kpis, ("MAE", "MSE", "RMSE", "R²"), ("test_mae", "test_mse", "test_rmse", "test_r2")):
                col.metric(label, f"{best[key]:.4f}")
            st.caption(
                f"The saved 85-record holdout results are MAE {best['test_mae']:.4f}, "
                f"MSE {best['test_mse']:.4f}, RMSE {best['test_rmse']:.4f}, "
                f"and R² {best['test_r2']:.4f}."
            )
            render_section_heading(
                "How to read these metrics",
                "All values use the documented BI_SCORE target.",
            )
            metric_explanation = st.columns(4)
            metric_explanation[0].markdown(f"**MAE {best['test_mae']:.4f}**\n\nAverage absolute error in BI_SCORE points.")
            metric_explanation[1].markdown(f"**MSE {best['test_mse']:.4f}**\n\nMean squared error; larger residuals receive more weight.")
            metric_explanation[2].markdown(f"**RMSE {best['test_rmse']:.4f}**\n\nError scale in BI_SCORE points, with larger residuals emphasized.")
            metric_explanation[3].markdown(f"**R² {best['test_r2']:.4f}**\n\nApproximately {best['test_r2']:.2%} of evaluated target variation is explained. R² is not prediction accuracy.")
            st.image(str(PROJECT_ROOT / "reports/model2/figures/mae_rmse_r2_comparison.png"), caption="Actual saved holdout comparison across all eight regressors.", width="stretch")
            st.image(str(PROJECT_ROOT / "reports/model2/figures/best_model_diagnostics.png"), caption="Lasso actual-versus-predicted and residual diagnostics on the 85-record holdout.", width="stretch")
            st.image(str(PROJECT_ROOT / "reports/model2/figures/permutation_importance.png"), caption="Holdout permutation importance with uncertainty; error bars crossing zero are inconclusive.", width="stretch")
            st.caption(
                "Permutation importance measures how much holdout prediction error changes "
                "when one feature is shuffled. Larger increases indicate greater model reliance "
                "in this evaluation; it does not show causation, and intervals crossing zero "
                "are inconclusive."
            )
            st.dataframe(comparison[["model", "test_mae", "test_mse", "test_rmse", "test_r2"]], hide_index=True, width="stretch")
            st.info("Lasso was selected by the prespecified lowest mean CV RMSE (1.0498), not by holdout metric. Its advantage over Ridge is only about 0.0104 CV RMSE, small relative to fold variation. These metrics are uncertain for an 85-record holdout.")
    elif section == "prediction":
        st.markdown("Enter the 11 ordered 1–7 survey responses. The original data dictionary does not include full PBC/RP/RA item wording or anchors; use the same item order as the source questionnaire.")
        st.info(
            "`BI_SCORE = (BI1 + BI2) / 2` is the composite mutual-fund investment intention target. "
            "The predicted score estimates stated intention, not actual future investment behavior."
        )
        with st.expander("Research and data limitations"):
            st.markdown(
                "- The dataset contains 423 records.\n"
                "- The associated paper reports 321 participants; the 423-versus-321 difference is unresolved.\n"
                "- `BEH` exactly matches `MUTUAL_FUNDS` in all 423 records.\n"
                "- `BI1` and `BI2` construct `BI_SCORE` and are excluded from predictor inputs.\n"
                "- The 11 predictors are FQPB, PBC1–PBC4, RP1–RP3, and RA1–RA3.\n"
                "- Ambiguous variables, investment outcome fields, and `GOAL` are excluded."
            )
        result = _m2_form("integrated_model2_prediction")
        _display_m2_prediction(result)


def _m1_profile_form(model, schema, prefix: str):
    values = {}
    with st.form(f"{prefix}_m1_form"):
        st.markdown("**Model 1 · Bank campaign profile**")
        columns = st.columns(3)
        for i, field in enumerate(schema.feature_names):
            if field == "previously_contacted":
                continue  # derived by validate_model_values from pdays, exactly as in Model 1
            with columns[i % 3]:
                if field in schema.numeric_fields:
                    integer_field = field in {"age", "campaign", "pdays", "previous"}
                    values[field] = st.number_input(
                        field, value=None, step=1 if integer_field else 0.01,
                        key=f"{prefix}_m1_{field}",
                    )
                else:
                    options = list(schema.categories.get(field, ()))
                    values[field] = st.selectbox(
                        field.replace("_", " ").title(), options, index=None,
                        placeholder="Select a category", key=f"{prefix}_m1_{field}",
                    )
        submitted = st.form_submit_button("Predict campaign response", type="primary")
    result_key = f"{prefix}_m1_result"
    if not submitted:
        return st.session_state.get(result_key)
    prepared, errors = validate_model_values(values, schema)
    st.session_state[result_key] = None
    if errors or prepared is None:
        st.error("Model 1 input validation failed: " + "; ".join(errors))
        return None
    try:
        result = predict_model_results(model, [prepared], schema)[0]
        st.session_state[result_key] = result
        return result
    except Exception as exc:
        st.error(f"Model 1 prediction failed: {exc}")
        return None


def _rule(response: str, score: float) -> tuple[str, str, str]:
    if response not in {"yes", "no"}:
        raise ValueError("Model 1 output must be 'yes' or 'no'.")
    if not math.isfinite(float(score)) or not 1 <= float(score) <= 7:
        raise ValueError("Model 2 scenario score must be finite and between 1 and 7.")
    if score < 3:
        band = "Lower illustrative intention (<3)"
    elif score < 5:
        band = "Middle illustrative intention (3 to <5)"
    else:
        band = "Higher illustrative intention (≥5)"
    wording = {
        ("yes", "Lower illustrative intention (<3)"): ("Different output signals", "Review input profiles and model limitations before interpreting either output."),
        ("yes", "Middle illustrative intention (3 to <5)"): ("Campaign response with mid-range stated intention", "Assess out-of-sample stability and the separate questionnaire context."),
        ("yes", "Higher illustrative intention (≥5)"): ("Both independent outputs are higher/positive", "Compare performance within each dataset; do not infer a shared customer relationship."),
        ("no", "Lower illustrative intention (<3)"): ("Both independent outputs are lower", "Check model fit, subgroup support and data quality."),
        ("no", "Middle illustrative intention (3 to <5)"): ("Mixed signals across independent models", "Review threshold sensitivity and validate each model separately."),
        ("no", "Higher illustrative intention (≥5)"): ("Different output signals", "Review input profiles and model limitations before interpreting either output."),
    }
    interpretation, next_step = wording[(response, band)]
    return band, interpretation, next_step


def _render_scenario_table(rows: list[dict[str, str]]) -> None:
    headers = (
        "Model 1 output",
        "Model 2 band",
        "Rule",
        "Interpretation",
        "Next analytical step",
    )
    header_html = "".join(
        f'<th scope="col" style="padding:0.75rem;text-align:left;'
        f'background:#eaf3fb;color:#17324d;border:1px solid #dce5ed;">'
        f"{escape(header)}</th>"
        for header in headers
    )
    row_html = []
    for row in rows:
        cells = "".join(
            f'<td style="padding:0.75rem;vertical-align:top;white-space:normal;'
            f'overflow-wrap:anywhere;color:#17324d;border:1px solid #dce5ed;">'
            f"{escape(row.get(header, ''))}</td>"
            for header in headers
        )
        row_html.append(f"<tr>{cells}</tr>")

    st.markdown(
        '<div role="region" aria-label="Illustrative decision scenarios" '
        'style="width:100%;overflow-x:auto;border:1px solid #dce5ed;'
        'border-radius:10px;background:#ffffff;">'
        '<table style="width:100%;min-width:1040px;table-layout:fixed;'
        'border-collapse:collapse;font-size:0.92rem;">'
        '<colgroup><col style="width:10%"><col style="width:20%">'
        '<col style="width:19%"><col style="width:26%"><col style="width:25%">'
        f"</colgroup><thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(row_html)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def render_decision_support() -> None:
    render_page_header("Cross-Layer Decision Support", "Explore an illustrative rule-based interpretation of two independent model outputs.", eyebrow="Layer 3 · Independent application-level outputs")
    st.warning(
        "Model 1 and Model 2 are trained on independent datasets representing different populations. "
        "Their outputs are not linked customer-level predictions."
    )
    render_section_heading(
        "Three-stage workflow",
        "The stages remain separate; this page does not merge people, records, or datasets.",
    )
    stage_columns = st.columns(3)
    stage_columns[0].markdown("**Stage 1 — Model 1 Output**\n\nBank campaign subscription class and estimated class score.")
    stage_columns[1].markdown("**Stage 2 — Model 2 Output**\n\nIndependent mutual-fund investment intention score.")
    stage_columns[2].markdown("**Stage 3 — Rule-Based Interpretation**\n\nOne of six transparent illustrative scenarios.")
    st.caption("No third trained model is used and no synthetic linked customer record is created.")
    m1, schema = load_model_for_page()
    if m1 is None or schema is None:
        st.error("Model 1 artifact could not be loaded; its existing validated loader reported the error above.")
        m1_result = None
    else:
        with st.container(border=True):
            st.markdown("#### Stage 1 — Model 1 Output")
            st.caption("Independent bank campaign classification profile.")
            m1_result = _m1_profile_form(m1, schema, "decision")
    st.divider()
    with st.container(border=True):
        st.markdown("#### Stage 2 — Model 2 Output")
        st.caption("Independent mutual-fund questionnaire profile.")
        m2_result = _m2_form("decision_m2")
    if m1_result:
        st.metric("Model 1 campaign class", m1_result.predicted_label.upper())
        st.caption(f"Raw Random Forest class-1 score: {m1_result.probability_class_1:.3f}. It is an uncalibrated model score, not a calibrated probability.")
    _display_m2_prediction(m2_result)
    st.divider()
    with st.container(border=True):
        render_section_heading(
            "Stage 3 — Rule-Based Interpretation",
            "Six predefined combinations are illustrative scenarios, not validated customer outcomes.",
        )
        c1, c2 = st.columns(2)
        response = c1.selectbox("Model 1 scenario output", ["yes", "no"], format_func=lambda x: x.upper())
        score = c2.slider(
            "Enter the Model 2 predicted BI score here for illustrative rule-based interpretation.",
            min_value=1.0,
            max_value=7.0,
            value=4.0,
            step=0.1,
            format="%.2f",
        )
        st.metric("Selected Model 2 score", f"{score:.2f}")
        st.info(
            "This is a manually supplied score from the separate Model 2 prediction. "
            "The two models use independent datasets; entering both outputs does not "
            "create a validated joint customer-level prediction."
        )
        band, interpretation, next_step = _rule(response, score)
        st.success(f"Illustrative rule: Model 1 = {response.upper()} and Model 2 = {band}.")
        st.write(f"**Interpretation:** {interpretation}. **Next analytical step:** {next_step}")
        st.info(
            "Illustrative thresholds only: lower intention for score < 3; middle "
            "intention for 3 ≤ score < 5; higher intention for score ≥ 5. "
            "The project has no validated behavioral category boundaries."
        )
        combos = []
        for response_value in ("no", "yes"):
            for score_value, label in ((2.0, "Lower illustrative (<3)"), (4.0, "Middle illustrative (3 to <5)"), (6.0, "Higher illustrative (≥5)")):
                band, interp, action = _rule(response_value, score_value)
                combos.append({"Model 1": response_value.upper(), "Model 2 band": label, "Rule": f"{response_value.upper()} + {band}", "Interpretation": interp, "Next analytical step": action})
        _render_scenario_table(combos)
    st.divider()
    render_section_heading(
        "Architecture",
        "Each model is trained on its own dataset. The rule only demonstrates how separate outputs may be interpreted together; records are not linked.",
    )
    architecture_columns = st.columns(3, gap="medium")
    with architecture_columns[0]:
        with st.container(border=True):
            st.markdown("#### Model 1 branch")
            st.markdown("Independent Model 1 dataset")
            st.markdown("<div style='text-align:center;color:#17324d;font-size:1.35rem;'>↓</div>", unsafe_allow_html=True)
            st.markdown("**Model 1 classifier**")
            st.markdown("**Model 1 output →**")
    with architecture_columns[1]:
        with st.container(border=True):
            st.markdown("#### Interpretation")
            st.markdown("**← Independent outputs →**")
            st.markdown("### Transparent rule-based interpretation")
            st.caption("Illustrative only; not a trained third model or a linked-person prediction.")
    with architecture_columns[2]:
        with st.container(border=True):
            st.markdown("#### Model 2 branch")
            st.markdown("Independent Model 2 dataset")
            st.markdown("<div style='text-align:center;color:#17324d;font-size:1.35rem;'>↓</div>", unsafe_allow_html=True)
            st.markdown("**Model 2 regressor**")
            st.markdown("**← Model 2 output**")




def render_integrated_ethics() -> None:
    render_page_header("Ethical Considerations", "Interpret both models cautiously and preserve the boundary between independent datasets.", eyebrow="Responsible use")
    items = [
        "Model 1 target classes are imbalanced; accuracy alone hides minority-class behavior.",
        "Model 1 class-1 score is a Random Forest score and has not been verified as a calibrated probability.",
        "Model 2 uses a small 423-record self-report dataset and an 85-record holdout; estimates can vary substantially.",
        "Model 2's 423-row dataset and the paper's reported 321-person sample are not reconciled; BEH coding also conflicts with the observed file.",
        "Model 2 estimates stated intention, not actual investment; it does not guarantee behavior and is not financial advice.",
        "Model 2 R² of 0.4807 means approximately 48.07% of evaluated target variation is explained, not 48.07% prediction accuracy.",
        "Model 1 and Model 2 populations are independent; no records are linked or merged.",
        "Layer 3 rule thresholds are illustrative only, have no validated category boundaries, and are not personal financial recommendations.",
        "Neither model is a substitute for professional financial advice or qualified human judgment.",
    ]
    for item in items:
        st.markdown(f"- {item}")
    st.info("Use predictions for academic exploration and model evaluation only. Validate data provenance, subgroup performance, calibration and external generalization before considering consequential use.")


def investment_dataset_explorer(): render_model2_page("explorer")
def investment_eda(): render_model2_page("eda")
def investment_preprocessing(): render_model2_page("preprocessing")
def investment_development(): render_model2_page("development")
def investment_cv(): render_model2_page("cv")
def investment_evaluation(): render_model2_page("evaluation")
def investment_prediction(): render_model2_page("prediction")

