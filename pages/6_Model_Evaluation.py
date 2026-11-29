"""Display the one-time duplicate-safe v2 held-out test evaluation."""

import altair as alt
import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    load_csv,
    load_image,
    load_json,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


_REPORT_DIR = "reports/model_evaluation/duplicate_safe_v2"
_BANK_SKY = "#5DA8D8"
_BANK_INK = "#17324D"
_BANK_MUTED = "#60758A"
_METRICS = (
    ("accuracy", "Accuracy"),
    ("precision", "Precision (yes)"),
    ("recall", "Recall (yes)"),
    ("f1_score", "F1 (yes)"),
    ("roc_auc", "ROC-AUC"),
    ("average_precision", "Average Precision"),
)


def _render_confusion_matrix(matrix_table, expected_total: int) -> None:
    if matrix_table is None:
        return
    required_columns = {"predicted_no", "predicted_yes"}
    if not required_columns.issubset(matrix_table.columns):
        st.error("The v2 confusion matrix is missing predicted-class columns.")
        return
    actual_column = next(
        (column for column in matrix_table.columns if column not in required_columns),
        None,
    )
    if actual_column is None:
        st.error("The v2 confusion matrix is missing actual-class labels.")
        return
    rows = {row[actual_column]: row for row in matrix_table.rows}
    if set(rows) != {"actual_no", "actual_yes"}:
        st.error("The v2 confusion matrix must contain actual no and yes rows.")
        return
    try:
        values = [
            [int(rows["actual_no"]["predicted_no"]), int(rows["actual_no"]["predicted_yes"])],
            [int(rows["actual_yes"]["predicted_no"]), int(rows["actual_yes"]["predicted_yes"])],
        ]
    except (KeyError, ValueError):
        st.error("The v2 confusion matrix contains an invalid count.")
        return
    if any(value < 0 for row in values for value in row):
        st.error("The v2 confusion matrix contains a negative count.")
        return
    if sum(sum(row) for row in values) != expected_total:
        st.error("The v2 confusion matrix does not match the recorded test row count.")
        return

    matrix_frame = pd.DataFrame(
        values,
        index=["Actual no", "Actual yes"],
        columns=["Predicted no", "Predicted yes"],
    )
    st.dataframe(matrix_frame, width="stretch")
    chart_data = pd.DataFrame(
        [
            {
                "actual": actual,
                "predicted": predicted,
                "count": values[row_index][column_index],
            }
            for row_index, actual in enumerate(("no", "yes"))
            for column_index, predicted in enumerate(("no", "yes"))
        ]
    )
    base = alt.Chart(chart_data).encode(
        x=alt.X("predicted:N", title="Predicted class", sort=["no", "yes"]),
        y=alt.Y("actual:N", title="Actual class", sort=["yes", "no"]),
        tooltip=[
            alt.Tooltip("actual:N", title="Actual"),
            alt.Tooltip("predicted:N", title="Predicted"),
            alt.Tooltip("count:Q", title="Records", format=","),
        ],
    )
    heatmap = base.mark_rect(cornerRadius=5).encode(
        color=alt.Color(
            "count:Q",
            title="Records",
            scale=alt.Scale(domain=[0, expected_total], range=["#EAF3FB", _BANK_SKY]),
            legend=None,
        )
    )
    labels = base.mark_text(fontSize=15, fontWeight="bold", color=_BANK_INK).encode(
        text=alt.Text("count:Q", format=",")
    )
    st.altair_chart(
        (heatmap + labels)
        .properties(height=300, title="Random Forest · final v2 test confusion matrix")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=_BANK_MUTED,
            titleColor=_BANK_INK,
            grid=False,
            domainColor="#DCE5ED",
        )
        .configure_title(color=_BANK_INK, anchor="start", fontSize=16),
        width="stretch",
        theme=None,
        key="v2_test_confusion_matrix",
    )
    st.caption(
        "Rows are actual labels; columns are predicted labels. Top-left = true no, "
        "top-right = false yes, bottom-left = missed yes, bottom-right = true yes."
    )


def _render_classification_report(report: dict) -> None:
    display_rows = []
    for label in ("no", "yes", "macro avg", "weighted avg"):
        metrics = report.get(label)
        if not isinstance(metrics, dict):
            continue
        display_rows.append(
            {
                "Class": label,
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall"),
                "F1-score": metrics.get("f1-score"),
                "Support": int(metrics.get("support", 0)),
            }
        )
    st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")


def _render_model_evaluation() -> None:
    apply_theme()
    render_page_header(
        "Model Evaluation",
        "Review the one-time final held-out test evaluation for the selected "
        "duplicate-safe v2 Random Forest.",
        eyebrow="Modeling · duplicate_safe_v2 · final test",
    )

    metrics = load_json(f"{_REPORT_DIR}/test_metrics.json", "v2 final test metrics")
    classification_report = load_json(
        f"{_REPORT_DIR}/classification_report.json",
        "v2 classification report",
    )
    matrix_table = load_csv(
        f"{_REPORT_DIR}/confusion_matrix.csv",
        "v2 confusion matrix",
    )
    if metrics is None or classification_report is None or matrix_table is None:
        return
    required_metrics = {field for field, _ in _METRICS} | {"test_rows"}
    if not required_metrics.issubset(metrics):
        st.error("The v2 test-metrics summary is missing required fields.")
        return

    st.info(
        "These are the final held-out v2 test results for Random Forest. The test "
        "set was evaluated once and must not be reused for tuning or model selection."
    )
    st.markdown("**Current experiment:** duplicate_safe_v2 · **Model:** Random Forest")
    metric_columns = st.columns(3, gap="medium")
    for index, (field, label) in enumerate(_METRICS):
        with metric_columns[index % len(metric_columns)]:
            render_kpi_card(label, f"{float(metrics[field]):.4f}")
    render_kpi_card(
        "Held-out test records",
        f"{int(metrics['test_rows']):,}",
        context="Final v2 test partition",
    )

    render_section_heading(
        "How to interpret the held-out metrics",
        "These definitions apply to the final Random Forest test evaluation.",
    )
    explanation_columns = st.columns(3, gap="medium")
    explanations = (
        ("Accuracy", "Overall fraction of test records classified correctly; can look strong despite missed positive cases."),
        ("Precision", "Among records predicted `yes`, the fraction that were actually `yes`."),
        ("Recall", "Among actual `yes` records, the fraction detected by the model."),
        ("F1-score", "Harmonic mean of precision and recall for the `yes` class."),
        ("ROC-AUC", "How consistently the model ranks a positive above a negative across thresholds."),
        ("Average Precision", "A ranking summary emphasizing positive predictions across recall levels."),
    )
    for index, (label, explanation) in enumerate(explanations):
        with explanation_columns[index % len(explanation_columns)]:
            st.markdown(f"**{label}**\n\n{explanation}")

    st.divider()
    render_section_heading(
        "Confusion matrix",
        "Counts are displayed from the saved v2 confusion-matrix artifact; no test predictions are recomputed.",
    )
    _render_confusion_matrix(matrix_table, int(metrics["test_rows"]))

    st.divider()
    render_section_heading(
        "Classification report",
        "Per-class precision, recall, F1, and support from the saved report.",
    )
    _render_classification_report(classification_report)
    no_support = classification_report.get("no", {}).get("support")
    yes_support = classification_report.get("yes", {}).get("support")
    st.warning(
        "The test labels are imbalanced: the `no` class has substantially more "
        f"support ({no_support:,.0f}) than `yes` ({yes_support:,.0f}). Accuracy can "
        "therefore hide missed subscribers; consider positive-class precision, recall, "
        "F1, and the confusion matrix as well."
    )

    st.divider()
    render_section_heading(
        "Ranking curves",
        "Both curves are the saved one-time v2 test evaluation artifacts.",
    )
    curve_columns = st.columns(2, gap="large")
    roc_image = load_image(f"{_REPORT_DIR}/roc_curve.png", "v2 ROC curve")
    pr_image = load_image(
        f"{_REPORT_DIR}/precision_recall_curve.png",
        "v2 precision-recall curve",
    )
    with curve_columns[0]:
        if roc_image is not None:
            st.image(roc_image, caption="Random Forest · final v2 test ROC curve", width="stretch")
    with curve_columns[1]:
        if pr_image is not None:
            st.image(
                pr_image,
                caption="Random Forest · final v2 test precision-recall curve",
                width="stretch",
            )
    st.caption(
        "ROC-AUC and average precision describe ranking performance across thresholds; "
        "they do not verify probability calibration."
    )


_render_model_evaluation()
