"""Validate a customer CSV and predict with the selected v2 Random Forest."""

import csv
import io

import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from utils.prediction import (
    MAX_UPLOAD_ROWS,
    get_limited_upload_content,
    load_model_for_page,
    predict_bulk_csv,
    sanitize_csv_rows,
)


apply_theme()
render_page_header(
    "Bulk Prediction",
    "Upload multiple customer records to validate them and generate class predictions with the selected v2 Random Forest.",
    eyebrow="Batch prediction",
)

model, schema = load_model_for_page()
if model is None or schema is None:
    st.stop()

with st.container(border=True):
    st.markdown("#### Current prediction model")
    st.markdown("**Random Forest - duplicate_safe_v2**")
    st.info(
        "Predictions are estimates, not guarantees. Upload only approved customer "
        "data; the app does not store prediction history."
    )

workflow_steps = (
    ("01 · Upload CSV", "Select the input file."),
    ("02 · Validate", "Check headers and each row."),
    ("03 · Predict", "Use the selected v2 Random Forest for valid rows."),
    ("04 · Download", "Export predictions and validation results."),
)
workflow_columns = st.columns(4, gap="small")
for column, (title, description) in zip(workflow_columns, workflow_steps):
    with column:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.caption(description)

st.divider()
render_section_heading(
    "Input file requirements",
    "The upload contract is unchanged. Required columns are read from the saved model schema.",
)
with st.container(border=True):
    st.markdown(
        "**Format:** UTF-8 CSV (BOM accepted), maximum 10 MiB and "
        f"{MAX_UPLOAD_ROWS:,} data rows."
    )
    upload_size_limit = st.get_option("server.maxUploadSize")
    if upload_size_limit is not None:
        st.caption(
            f"Current Streamlit upload limit: {upload_size_limit:,} MB per file."
        )
    st.markdown(
        "`duration` and target `y` are not required or passed to the model. "
        "If supplied, they are preserved in the output. "
        "`previously_contacted` is derived from `pdays`; an uploaded column with "
        "that name is preserved but ignored."
    )
    st.caption(
        "Additional input columns are retained in the output. Blank or duplicate "
        "headers, missing required columns, reserved output names, malformed "
        "rows, and invalid field values are handled by the existing validator."
    )
    with st.expander(
        f"Required input columns ({len(schema.required_upload_fields)})"
    ):
        required_columns = st.columns(3, gap="small")
        for index, field in enumerate(schema.required_upload_fields):
            required_columns[index % len(required_columns)].markdown(f"`{field}`")

st.divider()
render_section_heading(
    "Upload and process",
    "Validation and prediction run only after you submit the selected CSV.",
)
with st.container(border=True):
    with st.form("bulk_prediction_form", border=False):
        uploaded_file = st.file_uploader(
            "Customer input CSV",
            type=["csv"],
            help=(
                "Include every required model input column in the header row. "
                "UTF-8 CSV only; maximum 10 MiB and 10,000 data rows."
            ),
            max_upload_size=10,
        )
        submitted = st.form_submit_button(
            "Generate Predictions",
            type="primary",
        )

if not submitted:
    with st.container(border=True):
        render_section_heading(
            "Ready for a CSV",
            "No file has been processed yet.",
        )
        st.caption(
            "After you submit a file, the page will show the processed row count, "
            "validation status, a compact result preview, and any row-level errors."
        )
elif uploaded_file is None:
    st.error("Choose a CSV file before generating predictions.")
else:
    try:
        with st.spinner(
            "Validating records and generating class predictions with the v2 Random Forest..."
        ):
            result = predict_bulk_csv(
                get_limited_upload_content(uploaded_file),
                model,
                schema,
            )
    except ValueError as exc:
        st.error(f"The CSV could not be processed: {exc}")
    except ImportError:
        st.error(
            "Prediction dependencies are unavailable. Install the packages "
            "listed in `requirements.txt` and restart the application."
        )
    except (AttributeError, RuntimeError, TypeError):
        st.error(
            "The saved model could not produce all requested predictions. "
            "No incomplete result was returned; check the model artifact and "
            "installed dependencies."
        )
    else:
        if "duration" in result.output_columns or "y" in result.output_columns:
            st.info(
                "`duration` and/or `y` were preserved in the output file but "
                "were not used as prediction inputs."
            )
        if "previously_contacted" in result.output_columns:
            st.info(
                "The uploaded `previously_contacted` column was preserved but "
                "ignored; the model input indicator was derived from `pdays`."
            )

        total_rows = len(result.output_rows)
        invalid_count = len(result.invalid_rows)
        valid_count = result.predicted_yes + result.predicted_no
        st.caption(f"Processed file: `{uploaded_file.name}`")

        if invalid_count:
            st.warning(
                f"Validation completed with {invalid_count:,} invalid row(s). "
                "Valid rows were predicted; invalid rows remain in the output "
                "with their validation reasons."
            )
        else:
            st.success("All uploaded rows passed validation and received predictions.")

        render_section_heading(
            "Processing summary",
            "Counts are from this upload and the existing prediction result.",
        )
        result_metrics = (
            ("Uploaded records", total_rows),
            ("Valid predictions", valid_count),
            ("Predicted yes", result.predicted_yes),
            ("Predicted no", result.predicted_no),
            ("Invalid records", invalid_count),
        )
        result_columns = st.columns(5, gap="small")
        for column, (label, value) in zip(result_columns, result_metrics):
            with column:
                render_kpi_card(label, f"{value:,}")

        render_section_heading(
            "Results preview",
            "Original columns and row order are preserved; valid and invalid rows are clearly marked.",
        )
        preview_count = min(total_rows, 20)
        st.caption(f"Showing {preview_count:,} of {total_rows:,} processed rows.")
        st.dataframe(
            pd.DataFrame(
                result.output_rows[:preview_count],
                columns=result.output_columns,
            ),
            hide_index=True,
            width="stretch",
        )

        if result.invalid_rows:
            render_section_heading(
                "Rows requiring correction",
                "These rows were not predicted; their original records and reasons remain in the downloaded output.",
            )
            if invalid_count > 100:
                st.caption(
                    f"Showing the first 100 of {invalid_count:,} invalid rows; "
                    "all row-level errors are included in the download."
                )
            st.dataframe(
                pd.DataFrame(result.invalid_rows[:100]),
                hide_index=True,
                width="stretch",
            )

        unseen = {}
        for field in schema.categorical_fields:
            values = sorted({
                row.get(field, "") for row in result.output_rows
                if row.get("prediction_status") == "Predicted"
                and row.get(field, "") not in schema.categories.get(field, ())
            })
            if values:
                unseen[field] = values
        if unseen:
            st.warning(
                "Some values were not present during training. Check possible spelling "
                "mistakes; intentional values were still accepted without replacement: "
                + "; ".join(f"{field}: {', '.join(map(repr, values))}" for field, values in unseen.items())
            )

        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output,
            fieldnames=result.output_columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        prediction_fields = {
            "source_row_number", "predicted_class", "prediction_label",
            "prediction_status", "validation_errors", "unmapped_extra_values",
        }
        uploaded_columns = set(result.output_columns) - prediction_fields
        writer.writerows(sanitize_csv_rows(result.output_rows, uploaded_columns))
        st.download_button(
            "Download predictions and validation results",
            data=output.getvalue().encode("utf-8-sig"),
            file_name="bank_marketing_predictions.csv",
            mime="text/csv",
        )
        st.caption(
            "The download preserves uploaded columns and existing class/status fields. "
            "Uploaded text cells beginning with =, +, -, or @ are prefixed with an apostrophe "
            "to reduce spreadsheet formula execution; ordinary numeric values and prediction "
            "fields are unchanged. "
            "It does not include probability-score columns. Model scores are not "
            "guaranteed subscription chances, and calibration has not been verified. "
            "The app does not save prediction history."
        )
