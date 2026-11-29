"""Predict one record with the selected duplicate-safe v2 Random Forest."""

from typing import Any

import streamlit as st

from utils.dashboard import (
    apply_theme,
    render_page_header,
    render_section_heading,
    render_table,
)
from utils.prediction import (
    load_model_for_page,
    predict_model_results,
    validate_model_values,
)


_NUMERIC_LABELS = {
    "age": "Age in years",
    "campaign": "Contacts during this campaign",
    "pdays": "Days since prior campaign contact",
    "previous": "Contacts before this campaign",
    "emp.var.rate": "Employment variation rate",
    "cons.price.idx": "Consumer price index",
    "cons.conf.idx": "Consumer confidence index",
    "euribor3m": "Euribor 3-month rate",
    "nr.employed": "Number of employees",
}

_INPUT_SECTIONS = (
    (
        "Customer Profile",
        "Pre-call age and customer attributes.",
        ("age",),
        ("job", "marital", "education"),
    ),
    (
        "Financial and Account Information",
        "Recorded credit, housing, and personal-loan categories.",
        (),
        ("default", "housing", "loan"),
    ),
    (
        "Campaign Contact Information",
        "Current campaign contact channel, timing, and contact count.",
        ("campaign", "pdays"),
        ("contact", "month", "day_of_week"),
    ),
    (
        "Previous Campaign History",
        "Prior campaign contact counts and outcome.",
        ("previous",),
        ("poutcome",),
    ),
    (
        "Economic Context",
        "Economic indicators recorded with the campaign data.",
        (
            "emp.var.rate",
            "cons.price.idx",
            "cons.conf.idx",
            "euribor3m",
            "nr.employed",
        ),
        (),
    ),
)


def _numeric_constraints(field: str) -> tuple[int | None, int | None, int | float]:
    technical_limit = 2**53 - 1
    limits = {
        "age": (0, 120), "campaign": (1, technical_limit), "pdays": (0, 999),
        "previous": (0, technical_limit),
        "emp.var.rate": (-technical_limit, technical_limit),
        "cons.price.idx": (0, technical_limit),
        "cons.conf.idx": (-technical_limit, technical_limit),
        "euribor3m": (-technical_limit, technical_limit),
        "nr.employed": (0, technical_limit),
    }
    minimum, maximum = limits.get(field, (None, None))
    integer_field = field in {"age", "campaign", "pdays", "previous"}
    if not integer_field:
        minimum = float(minimum) if minimum is not None else None
        maximum = float(maximum) if maximum is not None else None
    step = 1 if integer_field else 0.01
    return minimum, maximum, step


def _render_customer_form(
    numeric_fields: tuple[str, ...],
    categorical_fields: tuple[str, ...],
) -> tuple[dict[str, Any], bool]:
    customer_values: dict[str, Any] = {}
    rendered_numeric: set[str] = set()
    rendered_categorical: set[str] = set()

    with st.form("customer_prediction_form", border=False):
        for title, description, numeric_group, categorical_group in _INPUT_SECTIONS:
            section_numeric = tuple(
                field for field in numeric_group if field in numeric_fields
            )
            section_categorical = tuple(
                field for field in categorical_group if field in categorical_fields
            )
            if not section_numeric and not section_categorical:
                continue

            with st.container(border=True):
                render_section_heading(title, description)
                if section_numeric:
                    numeric_columns = st.columns(
                        2 if len(section_numeric) <= 2 else 3,
                        gap="medium",
                    )
                    for index, field in enumerate(section_numeric):
                        minimum, maximum, step = _numeric_constraints(field)
                        with numeric_columns[index % len(numeric_columns)]:
                            customer_values[field] = st.number_input(
                                f"{_NUMERIC_LABELS.get(field, field)} (`{field}`)",
                                min_value=minimum,
                                max_value=maximum,
                                value=None,
                                step=step,
                                key=f"customer_{field}",
                            )
                        rendered_numeric.add(field)

                if section_categorical:
                    category_columns = st.columns(
                        2 if len(section_categorical) > 1 else 1,
                        gap="medium",
                    )
                    for index, field in enumerate(section_categorical):
                        with category_columns[index % len(category_columns)]:
                            customer_values[field] = st.text_input(
                                field.replace("_", " ").title(),
                                value="",
                                placeholder="Enter a category",
                                help="Unseen values are accepted, but the app will flag them before prediction.",
                                key=f"customer_{field}",
                            )
                        rendered_categorical.add(field)

        remaining_numeric = tuple(
            field for field in numeric_fields if field not in rendered_numeric
        )
        remaining_categorical = tuple(
            field
            for field in categorical_fields
            if field not in rendered_categorical
        )
        if remaining_numeric or remaining_categorical:
            with st.container(border=True):
                render_section_heading(
                    "Additional model inputs",
                    "These fields are included by the loaded saved-model schema.",
                )
                if remaining_numeric:
                    numeric_columns = st.columns(
                        2 if len(remaining_numeric) <= 2 else 3,
                        gap="medium",
                    )
                    for index, field in enumerate(remaining_numeric):
                        minimum, maximum, step = _numeric_constraints(field)
                        with numeric_columns[index % len(numeric_columns)]:
                            customer_values[field] = st.number_input(
                                f"{_NUMERIC_LABELS.get(field, field)} (`{field}`)",
                                min_value=minimum,
                                max_value=maximum,
                                value=None,
                                step=step,
                                key=f"customer_{field}",
                            )
                if remaining_categorical:
                    category_columns = st.columns(
                        2 if len(remaining_categorical) > 1 else 1,
                        gap="medium",
                    )
                    for index, field in enumerate(remaining_categorical):
                        with category_columns[index % len(category_columns)]:
                            customer_values[field] = st.text_input(
                                field.replace("_", " ").title(),
                                value="",
                                placeholder="Enter a category",
                                help="Unseen values are accepted, but the app will flag them before prediction.",
                                key=f"customer_{field}",
                            )

        submitted = st.form_submit_button(
            "Predict Subscription",
            type="primary",
        )
    return customer_values, submitted


apply_theme()
render_page_header(
    "Customer Prediction",
    "Enter customer and campaign information to estimate the selected v2 model's subscription class.",
    eyebrow="Individual prediction | duplicate_safe_v2",
)

model, schema = load_model_for_page()
if model is None or schema is None:
    st.stop()

with st.container(border=True):
    st.markdown("#### Current prediction model")
    st.markdown("**Random Forest - duplicate_safe_v2**")
    st.info(
        "The model returns class predictions and predict_proba score estimates. "
        "Scores are not guaranteed subscription chances, and calibration has not been verified."
    )

st.caption(
    "All 19 user-supplied fields are required. `duration` and target `y` are "
    "not requested or sent to the model. `previously_contacted` is derived from "
    "`pdays`; unseen non-empty categories are accepted by the trained encoder."
)

render_section_heading(
    "Customer and campaign inputs",
    "Enter the recorded category and numeric values. Non-empty unseen categories "
    "are accepted; semantic bounds and a broad technical magnitude guard apply.",
)
customer_values, submitted = _render_customer_form(
    schema.numeric_fields,
    schema.categorical_fields,
)

if not submitted:
    with st.container(border=True):
        render_section_heading(
            "Prediction status",
            "No prediction has been generated from this form submission yet.",
        )
        st.caption(
            "Complete the required fields and select Predict Subscription. "
            "The result will reflect the values submitted to the v2 Random Forest."
        )
else:
    model_values, validation_errors = validate_model_values(customer_values, schema)
    if validation_errors or model_values is None:
        st.error("Complete the required fields and correct the values below.")
        render_table(
            ["Input issue"],
            [{"Input issue": issue} for issue in validation_errors],
        )
    else:
        unseen_categories = {
            field: model_values[field]
            for field in schema.categorical_fields
            if model_values[field] not in schema.categories.get(field, ())
        }
        if unseen_categories:
            st.warning(
                "These values were not present during training: "
                + ", ".join(f"{field}={value!r}" for field, value in unseen_categories.items())
                + ". Check spelling. If intentional, you may proceed; the fitted encoder handles unseen categories without substituting another value."
            )
        try:
            with st.spinner("Generating a prediction with the v2 Random Forest..."):
                prediction = predict_model_results(model, [model_values], schema)[0]
        except ImportError:
            st.error(
                "Prediction dependencies are unavailable. Install the packages "
                "listed in `requirements.txt` and restart the application."
            )
        except ValueError:
            st.error(
                "The saved model rejected the prepared input or returned invalid "
                "scores. No prediction was produced; check the artifact and schema."
            )
        except (AttributeError, RuntimeError, TypeError):
            st.error(
                "The saved model could not produce a prediction. No result was "
                "returned; check the model artifact and installed dependencies."
            )
        else:
            with st.container(border=True):
                render_section_heading(
                    "Prediction Result",
                    "Result from the selected duplicate_safe_v2 Random Forest.",
                )
                if prediction.predicted_class == 1:
                    render_section_heading(
                        "Predicted subscription: yes",
                        "The selected v2 Random Forest predicts class yes for these inputs.",
                    )
                    st.success("Likely to Subscribe (yes)")
                else:
                    render_section_heading(
                        "Predicted subscription: no",
                        "The selected v2 Random Forest predicts class no for these inputs.",
                    )
                    st.info("Unlikely to Subscribe (no)")
                score_columns = st.columns(2)
                with score_columns[0]:
                    st.metric(
                        "Class 0 (no) model-estimated score",
                        f"{prediction.probability_class_0:.1%}",
                    )
                with score_columns[1]:
                    st.metric(
                        "Class 1 (yes) model-estimated score",
                        f"{prediction.probability_class_1:.1%}",
                    )
                st.caption(
                    "Scores are the model's predict_proba estimates for the submitted "
                    "inputs. They are not guaranteed subscription chances, and their "
                    "calibration has not been verified."
                )
