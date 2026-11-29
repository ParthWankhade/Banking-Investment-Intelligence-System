"""Display the duplicate-safe v2 training-partition model comparison."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    load_csv,
    load_json,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


_BANK_BLUE = "#1D5F96"
_BANK_TEAL = "#388F8B"
_BANK_INK = "#17324D"
_BANK_MUTED = "#60758A"
_REPORT_DIR = "reports/model_training/duplicate_safe_v2"
_METRIC_FIELDS = (
    ("mean_f1", "Mean CV F1"),
    ("std_f1", "CV F1 standard deviation"),
    ("mean_precision", "Mean precision"),
    ("mean_recall", "Mean recall"),
    ("mean_accuracy", "Mean accuracy"),
)


def _render_model_development() -> None:
    apply_theme()
    render_page_header(
        "Model Development",
        "Compare the six algorithms evaluated with duplicate-safe, group-aware "
        "cross-validation on the v2 training partition.",
        eyebrow="Modeling · duplicate_safe_v2",
    )

    comparison = load_csv(
        f"{_REPORT_DIR}/model_comparison_summary.csv",
        "duplicate_safe_v2 model comparison",
    )
    configuration = load_json(
        f"{_REPORT_DIR}/training_configuration.json",
        "duplicate_safe_v2 training configuration",
    )
    warnings_report = load_json(
        f"{_REPORT_DIR}/warnings.json",
        "duplicate_safe_v2 recorded training warnings",
    )
    if comparison is None or configuration is None or warnings_report is None:
        return

    required = {
        "model",
        "display_name",
        "parameters",
        "training_duration_seconds",
        *(field for field, _ in _METRIC_FIELDS),
    }
    if not required.issubset(comparison.columns):
        st.error("The v2 comparison report is missing required fields.")
        return

    rows = []
    try:
        for row in comparison.rows:
            rows.append(
                {
                    **row,
                    **{
                        field: float(row[field])
                        for field, _ in _METRIC_FIELDS
                    },
                    "training_duration_seconds": float(
                        row["training_duration_seconds"]
                    ),
                }
            )
    except (KeyError, ValueError):
        st.error("The v2 comparison report contains invalid metric values.")
        return

    if len(rows) != 6:
        st.error(f"Expected six v2 algorithms in the report; found {len(rows)}.")
        return
    selected_model = configuration.get("selected_model")
    if selected_model != "random_forest" or not any(
        row["model"] == selected_model for row in rows
    ):
        st.error("The training configuration does not identify a listed v2 model.")
        return

    selected_row = next(row for row in rows if row["model"] == selected_model)
    render_section_heading(
        "Current experiment: duplicate_safe_v2",
        "Results below are cross-validation summaries from the v2 training partition. "
        "The held-out test results are shown separately on Model Evaluation.",
    )
    summary_columns = st.columns(4, gap="medium")
    summary_items = (
        ("Algorithms evaluated", str(len(rows)), "v2 comparison report"),
        ("Selected model", "Random Forest", "Highest mean CV F1"),
        ("Mean CV F1", f"{selected_row['mean_f1']:.4f}", "Training partition"),
        (
            "CV F1 standard deviation",
            f"{selected_row['std_f1']:.4f}",
            "Across group-aware folds",
        ),
    )
    for column, (label, value, context) in zip(summary_columns, summary_items):
        with column:
            render_kpi_card(label, value, context=context)

    st.info(
        "Random Forest was selected because it had the highest mean CV F1 among "
        "the six candidates. Its CV search took approximately "
        f"{selected_row['training_duration_seconds']:,.0f} seconds "
        f"({selected_row['training_duration_seconds'] / 60:.1f} minutes)."
    )

    warning_count = sum(
        warning.get("model") == "mlp"
        and warning.get("category") == "ConvergenceWarning"
        for warning in warnings_report
    ) if isinstance(warnings_report, list) else 0
    if warning_count:
        st.warning(
            f"The recorded run contains {warning_count} MLP convergence warnings. "
            "MLP reached its configured 300-iteration limit, and convergence was "
            "not established. Its reported CV results should be interpreted with this limitation."
        )

    render_section_heading(
        "Six-model cross-validation comparison",
        "All figures are means across the recorded v2 group-aware CV folds; no "
        "held-out test metrics are mixed into this table.",
    )
    display_rows = []
    for row in sorted(rows, key=lambda item: item["mean_f1"], reverse=True):
        display_rows.append(
            {
                "Model": row["display_name"],
                "Mean CV F1": row["mean_f1"],
                "F1 standard deviation": row["std_f1"],
                "Mean precision": row["mean_precision"],
                "Mean recall": row["mean_recall"],
                "Mean accuracy": row["mean_accuracy"],
            }
        )
    st.dataframe(
        pd.DataFrame(display_rows),
        hide_index=True,
        width="stretch",
        column_config={
            field: st.column_config.NumberColumn(field, format="%.4f")
            for field in (
                "Mean CV F1",
                "F1 standard deviation",
                "Mean precision",
                "Mean recall",
                "Mean accuracy",
            )
        },
    )

    chart_frame = pd.DataFrame(rows).sort_values("mean_f1", ascending=False)
    chart_order = chart_frame["display_name"].tolist()
    chart = (
        alt.Chart(chart_frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "mean_f1:Q",
                title="Mean CV F1",
                scale=alt.Scale(domain=[0, 0.55]),
            ),
            y=alt.Y("display_name:N", title=None, sort=chart_order),
            color=alt.condition(
                alt.datum.model == selected_model,
                alt.value(_BANK_TEAL),
                alt.value(_BANK_BLUE),
            ),
            tooltip=[
                alt.Tooltip("display_name:N", title="Model"),
                alt.Tooltip("mean_f1:Q", title="Mean CV F1", format=".4f"),
                alt.Tooltip("std_f1:Q", title="F1 standard deviation", format=".4f"),
                alt.Tooltip(
                    "training_duration_seconds:Q",
                    title="Search seconds",
                    format=",.1f",
                ),
            ],
        )
        .properties(height=260, title="duplicate_safe_v2 training-partition CV")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=_BANK_MUTED,
            titleColor=_BANK_INK,
            gridColor="#E8EEF3",
            domainColor="#DCE5ED",
        )
        .configure_title(color=_BANK_INK, anchor="start", fontSize=16)
    )
    st.altair_chart(chart, width="stretch", theme=None, key="v2_cv_comparison_chart")

    render_section_heading(
        "Best hyperparameters",
        "Parameters are read from the v2 model-comparison report generated during training.",
    )
    for start in range(0, len(rows), 2):
        columns = st.columns(2, gap="large")
        for column, row in zip(columns, rows[start : start + 2]):
            with column:
                with st.container(border=True):
                    selected_tag = " · selected" if row["model"] == selected_model else ""
                    st.markdown(f"#### {row['display_name']}{selected_tag}")
                    st.metric("Mean CV F1", f"{row['mean_f1']:.4f}")
                    st.caption(
                        f"Precision {row['mean_precision']:.4f} · "
                        f"Recall {row['mean_recall']:.4f} · "
                        f"Accuracy {row['mean_accuracy']:.4f}"
                    )
                    try:
                        parameters = json.loads(row["parameters"])
                    except (TypeError, json.JSONDecodeError):
                        parameters = row["parameters"]
                    st.json(parameters)


_render_model_development()
