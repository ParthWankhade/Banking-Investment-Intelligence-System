"""Present the existing preprocessing report and processed artifacts."""

import csv
import hashlib
import re
from itertools import islice
from typing import TypedDict

import pandas as pd
import streamlit as st

from utils.dashboard import (
    PROJECT_ROOT,
    apply_theme,
    load_csv,
    load_text,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


class DatasetPreview(TypedDict):
    columns: list[str]
    rows: list[dict[str, str]]
    total_rows: int


@st.cache_data(show_spinner=False)
def _read_dataset_preview(relative_path: str, digest: str, limit: int = 100) -> DatasetPreview:
    """Read a small preview while counting rows without retaining the full file."""
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise csv.Error("CSV is missing its header row.")
        rows = list(islice(reader, limit))
        total_rows = len(rows) + sum(1 for _ in reader)
        return {
            "columns": list(reader.fieldnames),
            "rows": rows,
            "total_rows": total_rows,
        }


def _reported_count(pattern: str, report: str | None) -> int | None:
    if report is None:
        return None
    match = re.search(pattern, report, flags=re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1).replace(",", ""))


def _render_preprocessing() -> None:
    apply_theme()
    render_page_header(
        "Preprocessing",
        "Review the documented data-quality checks, feature transformations, encoding, and scaling outputs.",
        eyebrow="Data preparation",
    )

    source = load_csv("data/raw/01_original_dataset.csv", "Original dataset")
    encoding = load_csv(
        "reports/preprocessing/encoding_summary.csv",
        "Encoding summary",
    )
    scaling = load_csv(
        "reports/preprocessing/scaling_parameters.csv",
        "Scaling parameters",
    )
    report = load_text(
        "reports/preprocessing/preprocessing_report.md",
        "Preprocessing report",
    )

    processed: DatasetPreview | None = None
    try:
        processed_path = PROJECT_ROOT / "data/processed/02_preprocessed_dataset.csv"
        processed = _read_dataset_preview(
            "data/processed/02_preprocessed_dataset.csv",
            hashlib.sha256(processed_path.read_bytes()).hexdigest(),
            limit=100,
        )
    except FileNotFoundError:
        st.error("Processed dataset is unavailable.")
    except (csv.Error, UnicodeDecodeError, OSError) as exc:
        st.error(f"Processed dataset could not be read: {exc}")

    if source is None or encoding is None or scaling is None:
        return

    missing_count = _reported_count(r"Empty cells:\s*([\d,]+)", report)
    duplicate_count = _reported_count(
        r"Duplicate rows:\s*([\d,]+)\s+extra occurrences",
        report,
    )
    if report is not None and (missing_count is None or duplicate_count is None):
        st.error("The preprocessing report is missing data-quality counts.")

    render_section_heading(
        "Dataset shape comparison",
        "The processed preview is streamed from the existing CSV; source artifacts remain read-only.",
    )
    overview = (
        ("Original records", f"{len(source.rows):,}", "Original source CSV"),
        (
            "Processed records",
            f"{processed['total_rows']:,}" if processed is not None else "Unavailable",
            "Existing processed artifact",
        ),
        ("Original columns", f"{len(source.columns):,}", "Includes target y"),
        (
            "Processed columns",
            f"{len(processed['columns']):,}" if processed is not None else "Unavailable",
            "Includes separate target y",
        ),
    )
    overview_columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(overview_columns, overview):
        with column:
            render_kpi_card(label, value, context=context)

    quality_columns = st.columns(4, gap="medium")
    quality_metrics = (
        (
            "Empty cells",
            f"{missing_count:,}" if missing_count is not None else "Unavailable",
            "From the preprocessing report",
        ),
        (
            "Duplicate occurrences",
            f"{duplicate_count:,}" if duplicate_count is not None else "Unavailable",
            "Retained; no rows removed",
        ),
        ("One-hot columns", str(sum(row["encoding_type"] == "one_hot" for row in encoding.rows)), "From the encoding map"),
        (
            "Processed input features",
            (
                f"{len(processed['columns']) - int('y' in processed['columns']):,}"
                if processed is not None
                else "Unavailable"
            ),
            "Target y kept separate",
        ),
    )
    for column, (label, value, context) in zip(quality_columns, quality_metrics):
        with column:
            render_kpi_card(label, value, context=context)

    st.info(
        "The selected model receives 20 input features: 19 fields supplied in the "
        "prediction form plus `previously_contacted`, derived from `pdays`. One-hot "
        "encoding expands categorical inputs into multiple binary columns for the "
        "estimator; those encoded columns are a transformed representation, not extra "
        "customer questions or additional original features."
    )

    st.divider()
    render_section_heading(
        "Preprocessing workflow",
        "The sequence below reflects the recorded preprocessing report and generated CSV artifacts.",
    )
    workflow = (
        (
            "01 · Validate",
            "No empty cells or malformed row widths were reported. Duplicate rows were retained.",
        ),
        (
            "02 · Prepare features",
            "Keep categorical unknown values; map pdays=999 to 0 and preserve contact history separately.",
        ),
        (
            "03 · Encode and scale",
            "One-hot encode categorical inputs and standardize the nine documented numeric features.",
        ),
        (
            "04 · Prevent leakage",
            "Exclude duration from prospective prediction inputs; keep y separate from features.",
        ),
    )
    workflow_columns = st.columns(4, gap="medium")
    for column, (step, description) in zip(workflow_columns, workflow):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {step}")
                st.caption(description)

    st.divider()
    handling_columns = st.columns(2, gap="large")
    with handling_columns[0]:
        with st.container(border=True):
            render_section_heading(
                "Categorical encoding",
                "Each observed category receives its own 0/1 output column.",
            )
            st.markdown(
                "**`unknown` is a recorded category, not missing data.** "
                "It is preserved and encoded like the other observed categories."
            )
            if encoding.rows:
                encoding_frame = pd.DataFrame(encoding.rows, columns=encoding.columns)
                st.dataframe(
                    encoding_frame,
                    hide_index=True,
                    height=350,
                    width="stretch",
                )
            else:
                st.info("The existing encoding summary contains no rows.")
    with handling_columns[1]:
        with st.container(border=True):
            render_section_heading(
                "Numeric scaling",
                "The demonstration uses z-scores with population standard deviation (ddof=0).",
            )
            st.markdown(
                "These recorded parameters were calculated over **all source records**. "
                "They are for demonstration only and must not be used as leakage-safe "
                "evaluation parameters; model pipelines fit transformations inside each CV fold."
            )
            scaling_frame = pd.DataFrame(scaling.rows, columns=scaling.columns)
            st.dataframe(
                scaling_frame,
                hide_index=True,
                height=350,
                width="stretch",
            )

    indicator_rows = [
        row
        for row in encoding.rows
        if row.get("source_column") == "pdays"
        and row.get("encoding_type") == "binary_indicator"
    ]
    no_contact = next(
        (row for row in indicator_rows if row.get("source_category") == "999 (no prior contact)"),
        None,
    )
    prior_contact = next(
        (row for row in indicator_rows if row.get("source_category") == "not 999 (prior contact)"),
        None,
    )
    if no_contact is None or prior_contact is None:
        st.error("The encoding summary is missing the pdays contact-history mapping.")
    else:
        special_columns = st.columns(2, gap="large")
        with special_columns[0]:
            with st.container(border=True):
                render_section_heading("Sentinel handling · pdays")
                st.markdown(
                    "`pdays=999` means no earlier contact; it is recoded to `0` "
                    "in the demonstration data before scaling."
                )
                st.metric("Rows with pdays=999", f"{int(no_contact['records']):,}")
        with special_columns[1]:
            with st.container(border=True):
                render_section_heading("Preserved contact history")
                st.markdown(
                    "`previously_contacted` preserves the distinction after recoding: "
                    "`0` for sentinel rows and `1` for the other observed rows."
                )
                st.metric("Previously contacted", f"{int(prior_contact['records']):,}")

    st.warning(
        "`duration` is omitted from prospective prediction inputs because its final "
        "value is known only after the call and would leak future information. "
        "It remains unchanged in the original dataset."
    )

    if processed is not None:
        st.divider()
        render_section_heading(
            "Processed dataset preview",
            "A compact, read-only view of the existing processed artifact.",
        )
        preview_limit = st.selectbox(
            "Preview rows",
            [10, 25, 50, 100],
            index=1,
            key="processed_preview_limit",
        )
        preview_frame = pd.DataFrame(
            processed["rows"][:preview_limit],
            columns=processed["columns"],
        )
        st.dataframe(
            preview_frame,
            hide_index=True,
            height=440,
            width="stretch",
        )
        st.caption(
            f"Showing {min(preview_limit, processed['total_rows']):,} of "
            f"{processed['total_rows']:,} processed rows."
        )

    if report is not None:
        with st.expander("Full preprocessing report and methodology"):
            st.markdown(report)


_render_preprocessing()
