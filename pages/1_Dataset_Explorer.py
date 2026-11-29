"""Read-only exploration of the original bank marketing dataset."""

import re

import altair as alt
import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    infer_column_type,
    load_csv,
    load_text,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


_BANK_BLUE = "#1D5F96"
_BANK_TEAL = "#388F8B"
_BANK_INK = "#17324D"
_BANK_MUTED = "#60758A"


def _column_documentation(document: str) -> dict[str, dict[str, str]]:
    attributes: dict[str, dict[str, str]] = {}
    sections = re.finditer(
        r"^### \d+\.\s+`([^`]+)`\s*\n(.*?)(?=^### \d+\.\s+`|\Z)",
        document,
        flags=re.MULTILINE | re.DOTALL,
    )
    for section in sections:
        details: dict[str, str] = {}
        for key, label in (
            ("represents", "Represents"),
            ("data_type", "Data type"),
            ("relevance", "Prediction relevance"),
        ):
            match = re.search(
                rf"^- \*\*{re.escape(label)}:\*\*\s*(.*?)(?=\n- \*\*|\Z)",
                section.group(2),
                flags=re.MULTILINE | re.DOTALL,
            )
            if match:
                details[key] = " ".join(match.group(1).split())
        attributes[section.group(1)] = details
    return attributes


def _column_summary_index(
    summary: list[dict[str, str]],
) -> dict[str, dict[str, str]]:
    required = {"column", "unique_values", "empty_values", "missing_fields"}
    if not summary or not required.issubset(summary[0]):
        raise ValueError("The dataset column summary is missing required fields.")
    return {row["column"]: row for row in summary}


def _duplicate_count(inspection_report: str) -> int | None:
    match = re.search(
        r"Duplicate rows beyond first (?:copy|occurrence):\s*([\d,]+)",
        inspection_report,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return int(match.group(1).replace(",", ""))


def _table_frame(
    rows: list[dict[str, str]],
    columns: list[str],
    numeric_columns: set[str] | None = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns)
    for column in numeric_columns or set():
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _render_target_chart(target_rows: list[dict[str, str]]) -> None:
    required = {"y", "records", "percent"}
    if not target_rows or not required.issubset(target_rows[0]):
        st.error("The existing target distribution report is missing required fields.")
        return

    frame = _table_frame(
        target_rows,
        ["y", "records", "percent"],
        {"records", "percent"},
    )
    frame = frame.rename(
        columns={"y": "Outcome", "records": "Customer records", "percent": "Share"}
    )
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Outcome:N",
                title="Subscription outcome",
                sort=["no", "yes"],
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Customer records:Q", title="Customer records"),
            color=alt.Color(
                "Outcome:N",
                title="Outcome",
                scale=alt.Scale(
                    domain=["no", "yes"],
                    range=[_BANK_BLUE, _BANK_TEAL],
                ),
            ),
            tooltip=[
                alt.Tooltip("Outcome:N", title="Outcome"),
                alt.Tooltip("Customer records:Q", title="Records", format=","),
                alt.Tooltip("Share:Q", title="Share (%)", format=".2f"),
            ],
        )
        .properties(height=290, title="Subscription outcomes")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=_BANK_MUTED,
            titleColor=_BANK_INK,
            gridColor="#E8EEF3",
            domainColor="#DCE5ED",
        )
        .configure_title(color=_BANK_INK, anchor="start", fontSize=16)
        .configure_legend(labelColor=_BANK_INK, titleColor=_BANK_INK)
    )
    st.altair_chart(chart, width="stretch", theme=None, key="dataset_target_chart")


def _render_dataset_explorer() -> None:
    apply_theme()
    render_page_header(
        "Dataset Explorer",
        "Explore the Bank Marketing dataset, understand its attributes and inspect customer records.",
        eyebrow="Data & insights",
    )

    dataset = load_csv("data/raw/01_original_dataset.csv", "Original dataset")
    column_summary = load_csv(
        "reports/dataset_analysis/column_summary.csv",
        "Dataset column summary",
    )
    numeric_summary = load_csv(
        "reports/statistical_summary/numeric_summary.csv",
        "Numeric statistical summary",
    )
    categorical_summary = load_csv(
        "reports/statistical_summary/categorical_summary.csv",
        "Categorical statistical summary",
    )
    target_distribution = load_csv(
        "reports/dataset_analysis/target_distribution.csv",
        "Target distribution",
    )
    inspection_report = load_text(
        "reports/dataset_analysis/dataset_inspection.md",
        "Dataset inspection report",
    )
    attribute_document = load_text(
        "docs/dataset_description.md",
        "Dataset description",
    )
    statistical_report = load_text(
        "reports/statistical_summary/statistical_summary.md",
        "Statistical summary report",
    )

    if dataset is None:
        return

    try:
        column_index = _column_summary_index(
            column_summary.rows if column_summary is not None else []
        )
    except ValueError as exc:
        st.error(str(exc))
        column_index = {}

    missing_value_count: int | None = None
    if column_index:
        try:
            missing_value_count = sum(
                int(row["empty_values"]) + int(row["missing_fields"])
                for row in column_index.values()
            )
        except (KeyError, ValueError):
            st.error("The dataset column summary contains invalid missing-value counts.")

    duplicate_count = (
        _duplicate_count(inspection_report)
        if inspection_report is not None
        else None
    )
    if inspection_report is not None and duplicate_count is None:
        st.error("The dataset inspection report does not contain a duplicate count.")

    input_features = len(dataset.columns) - int("y" in dataset.columns)
    overview = (
        ("Total records", f"{len(dataset.rows):,}", "Original source CSV"),
        ("Original attributes", f"{len(dataset.columns):,}", "Including the target"),
        ("Input features", f"{input_features:,}", "Excludes target y"),
        (
            "Target variable",
            "y" if "y" in dataset.columns else "Unavailable",
            "Subscription outcome",
        ),
        (
            "Missing values",
            f"{missing_value_count:,}" if missing_value_count is not None else "Unavailable",
            "From the validated inspection report",
        ),
        (
            "Duplicate occurrences",
            f"{duplicate_count:,}" if duplicate_count is not None else "Unavailable",
            "Occurrences beyond the first copy",
        ),
    )
    render_section_heading(
        "Dataset overview",
        "Read-only source characteristics from the CSV and validated inspection reports.",
    )
    for start in range(0, len(overview), 3):
        metric_columns = st.columns(3, gap="medium")
        for column, (label, value, context) in zip(
            metric_columns,
            overview[start : start + 3],
        ):
            with column:
                render_kpi_card(label, value, context=context)

    st.divider()
    render_section_heading(
        "Customer record preview",
        "Search the original records and choose how many matching rows to display.",
    )
    control_columns = st.columns((2, 1, 1), gap="medium")
    with control_columns[0]:
        search_query = st.text_input(
            "Search values",
            placeholder="Search any field, e.g. admin. or yes",
            key="dataset_search_query",
        )
    with control_columns[1]:
        search_column = st.selectbox(
            "Search within",
            ["All columns", *dataset.columns],
            key="dataset_search_column",
        )
    with control_columns[2]:
        preview_limit = st.selectbox(
            "Rows to display",
            [10, 25, 50, 100, 200],
            index=1,
            key="dataset_preview_limit",
        )

    filtered_rows = dataset.rows
    if search_query:
        query = search_query.casefold()
        if search_column == "All columns":
            filtered_rows = [
                row
                for row in dataset.rows
                if any(query in str(value or "").casefold() for value in row.values())
            ]
        else:
            filtered_rows = [
                row
                for row in dataset.rows
                if query in str(row.get(search_column, "") or "").casefold()
            ]

    st.caption(
        f"{len(filtered_rows):,} of {len(dataset.rows):,} records match the current search."
    )
    if not filtered_rows:
        st.info("No records match this search. Try another value or search scope.")
    else:
        numeric_columns = (
            {
                row["column"]
                for row in numeric_summary.rows
                if "column" in row
            }
            if numeric_summary is not None
            else set()
        )
        preview = _table_frame(
            filtered_rows[:preview_limit],
            dataset.columns,
            numeric_columns,
        )
        numeric_column_config = {
            column: st.column_config.NumberColumn(
                label=column,
                format="localized",
            )
            for column in numeric_columns
            if column in preview.columns
        }
        st.dataframe(
            preview,
            column_config=numeric_column_config,
            hide_index=True,
            height=440,
            width="stretch",
        )

    st.divider()
    render_section_heading(
        "Attribute explorer",
        "Inspect each field’s stored values, documented meaning, and prediction relevance.",
    )
    selected_attribute = st.selectbox(
        "Select an attribute",
        dataset.columns,
        key="dataset_selected_attribute",
    )
    selected_summary = column_index.get(selected_attribute)
    documentation = (
        _column_documentation(attribute_document)
        if attribute_document is not None
        else {}
    )
    selected_documentation = documentation.get(selected_attribute, {})
    example_values = list(
        dict.fromkeys(
            str(row.get(selected_attribute, ""))
            for row in dataset.rows
            if row.get(selected_attribute, "") not in (None, "")
        )
    )[:5]
    unique_count = (
        selected_summary.get("unique_values", "Unavailable")
        if selected_summary is not None
        else "Unavailable"
    )
    try:
        attribute_missing = (
            int(selected_summary["empty_values"])
            + int(selected_summary["missing_fields"])
            if selected_summary is not None
            else None
        )
    except (KeyError, ValueError):
        attribute_missing = None
        st.error("The selected attribute has invalid missing-value counts.")

    with st.container(border=True):
        st.markdown(f"#### `{selected_attribute}`")
        details_columns = st.columns(4)
        details_columns[0].metric(
            "Stored data type",
            infer_column_type(dataset.rows, selected_attribute),
        )
        details_columns[1].metric("Unique values", unique_count)
        details_columns[2].metric(
            "Missing values",
            f"{attribute_missing:,}" if attribute_missing is not None else "Unavailable",
        )
        details_columns[3].metric(
            "Documented type",
            selected_documentation.get("data_type", "Unavailable"),
        )
        st.markdown(
            f"**Description:** {selected_documentation.get('represents', 'No description is available in the dataset documentation.')}"
        )
        st.markdown(
            f"**Prediction relevance:** {selected_documentation.get('relevance', 'No prediction relevance is documented for this attribute.')}"
        )
        st.markdown(
            "**Example values:** "
            + (", ".join(f"`{value}`" for value in example_values) if example_values else "None available")
        )

    st.divider()
    render_section_heading(
        "Statistical summary",
        "Existing summary reports are displayed as generated; these statistics are not recomputed here.",
    )
    numeric_tab, categorical_tab, target_tab = st.tabs(
        ["Numeric summary", "Categorical summary", "Target distribution"]
    )
    with numeric_tab:
        if numeric_summary is None:
            st.info("The numeric summary report is unavailable.")
        else:
            numeric_frame = _table_frame(
                numeric_summary.rows,
                numeric_summary.columns,
                {
                    "count",
                    "mean",
                    "median",
                    "minimum",
                    "maximum",
                    "range",
                    "standard_deviation_sample",
                    "parse_failures",
                },
            )
            numeric_frame = numeric_frame.rename(
                columns={
                    "column": "Attribute",
                    "standard_deviation_sample": "Sample standard deviation",
                    "parse_failures": "Parse failures",
                }
            )
            st.dataframe(
                numeric_frame,
                hide_index=True,
                height=410,
                width="stretch",
            )
    with categorical_tab:
        if categorical_summary is None:
            st.info("The categorical summary report is unavailable.")
        else:
            categorical_frame = _table_frame(
                categorical_summary.rows,
                categorical_summary.columns,
                {
                    "total_records",
                    "distinct_categories",
                    "mode_frequency",
                    "mode_percentage",
                },
            )
            categorical_frame = categorical_frame.rename(
                columns={
                    "column": "Attribute",
                    "total_records": "Total records",
                    "distinct_categories": "Distinct categories",
                    "mode": "Mode(s)",
                    "mode_frequency": "Mode frequency",
                    "mode_percentage": "Mode percentage",
                }
            )
            st.dataframe(
                categorical_frame,
                hide_index=True,
                height=410,
                width="stretch",
            )
    with target_tab:
        if target_distribution is None:
            st.info("The target distribution report is unavailable.")
        else:
            _render_target_chart(target_distribution.rows)

    if statistical_report is not None:
        with st.expander("Statistical summary methodology and notes"):
            st.markdown(statistical_report)


_render_dataset_explorer()
