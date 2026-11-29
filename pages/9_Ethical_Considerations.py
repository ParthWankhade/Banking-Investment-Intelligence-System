"""Explain responsible use and known limits of campaign predictions."""

import streamlit as st

from utils.dashboard import (
    apply_theme,
    load_csv,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


def _target_distribution() -> dict[str, tuple[int, float]] | None:
    report = load_csv(
        "reports/dataset_analysis/target_distribution.csv",
        "Target distribution",
    )
    if report is None:
        return None

    required_columns = {"y", "records", "percent"}
    if not required_columns.issubset(report.columns):
        st.error("The target distribution report is missing required fields.")
        return None

    if any(not isinstance(row.get("y"), str) for row in report.rows):
        st.error("The target distribution report contains an invalid class label.")
        return None

    rows_by_label = {row["y"].strip().casefold(): row for row in report.rows}
    if len(rows_by_label) != len(report.rows) or set(rows_by_label) != {"no", "yes"}:
        st.error("The target distribution report must contain one row for each class.")
        return None

    try:
        distribution = {
            label: (
                int(rows_by_label[label]["records"]),
                float(rows_by_label[label]["percent"]),
            )
            for label in ("no", "yes")
        }
    except (KeyError, TypeError, ValueError):
        st.error("The target distribution report contains invalid values.")
        return None

    if any(
        records < 0 or not 0 <= percentage <= 100
        for records, percentage in distribution.values()
    ):
        st.error("The target distribution report contains out-of-range values.")
        return None
    return distribution


def _render_principle_card(title: str, context: str, explanation: str) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(context)
        st.markdown(explanation)


def _render_ethical_considerations() -> None:
    apply_theme()
    render_page_header(
        "Ethical Considerations",
        "Understand the privacy, fairness, transparency, and reliability limits "
        "that matter when interpreting campaign subscription predictions.",
        eyebrow="Guidance",
    )

    st.warning(
        "Use predictions only as decision support. A model output is not a "
        "guarantee, and it should not be the sole basis for a consequential "
        "decision about a customer."
    )

    render_section_heading(
        "Class balance in the source data",
        "The original target distribution shows why positive-class errors need careful attention.",
    )
    distribution = _target_distribution()
    if distribution is not None:
        balance_columns = st.columns(2, gap="medium")
        with balance_columns[0]:
            records, percentage = distribution["no"]
            render_kpi_card(
                "Did not subscribe · no",
                f"{percentage:.2f}%",
                context=f"{records:,} records in the source dataset",
            )
        with balance_columns[1]:
            records, percentage = distribution["yes"]
            render_kpi_card(
                "Subscribed · yes",
                f"{percentage:.2f}%",
                context=f"{records:,} records in the source dataset",
            )

    render_section_heading(
        "Responsible-use principles",
        "These are considerations and recommendations, not claims of implemented controls or certifications.",
    )
    principles = (
        (
            "Customer privacy and data protection",
            "Minimize data",
            "Use only the fields needed for the prediction and avoid unnecessary "
            "direct identifiers. This project has no prediction-history database "
            "and does not intentionally persist uploaded prediction history. "
            "That does not replace host-level access, storage, or retention "
            "controls; use an environment approved for the data.",
        ),
        (
            "Dataset limitations and potential bias",
            "Historical records are not a neutral view of every customer",
            "The model reflects patterns in the historical campaign records and "
            "may carry forward selection effects, contact practices, or other "
            "biases. Fairness has not been established through subgroup "
            "evaluation; no fairness audit or finding that the model is unbiased "
            "has been established. Performance may not transfer to different "
            "populations or changed campaign conditions.",
        ),
        (
            "Class imbalance",
            "The positive class is the minority",
            "The source data contains substantially more `no` than `yes` "
            "outcomes. Accuracy alone can obscure missed subscribers, so review "
            "class-specific precision, recall, and the error patterns relevant "
            "to the intended use.",
        ),
        (
            "False positives and false negatives",
            "Different mistakes have different consequences",
            "A false positive can prompt unnecessary outreach to someone who "
            "does not subscribe. A false negative can exclude a potentially "
            "interested person from a relevant offer. Consider both customer "
            "impact and operational cost; do not assume one error type is "
            "harmless or universally more important.",
        ),
        (
            "Explainability and transparency",
            "A class label is not an explanation",
            "The application currently uses the `duplicate_safe_v2` Random "
            "Forest and displays class-estimated scores from its prediction "
            "interface. Probability calibration has not been verified, and a "
            "score is not a guaranteed subscription outcome. Do not describe it "
            "as calibrated confidence, certainty, or a causal explanation.",
        ),
        (
            "Human oversight",
            "Keep a person accountable",
            "A qualified person should consider the customer’s circumstances "
            "and review proposed actions. Do not automatically approve or reject "
            "customers, or use a prediction as the sole basis for eligibility, "
            "pricing, service access, or other consequential decisions.",
        ),
        (
            "Responsible use of predictions",
            "Limit use to the stated campaign context",
            "Treat predictions as estimates for prioritizing review, not as "
            "evidence of an individual’s preferences or a reason to pressure a "
            "customer. Follow applicable organizational policies and provide "
            "appropriate ways to review decisions.",
        ),
        (
            "Model reliability and monitoring",
            "Past test performance is not a future guarantee",
            "The recorded held-out test results describe one evaluation split "
            "from the available dataset; they do not establish external "
            "validity or future performance. No live drift-monitoring process "
            "is provided by this page. Any operational use needs governed "
            "monitoring and new evaluation data.",
        ),
        (
            "Model 2 sample and target limitations",
            "Small data and stated intention",
            "Model 2 uses 423 source records and an 85-record holdout. It "
            "estimates stated mutual-fund investment intention, not actual "
            "behavior. The source count differs from a reported paper sample "
            "of 321 participants, and the BEH coding discrepancy remains "
            "unresolved.",
        ),
        (
            "Model 2 R² and cross-layer limits",
            "Regression variation is not classification accuracy",
            "Model 2 R² of 0.4807 means approximately 48.07% of evaluated "
            "target variation is explained; it is not 48.07% prediction "
            "accuracy. Model 1 and Model 2 use independent datasets and "
            "populations, so Layer 3 is only illustrative rule-based support.",
        ),
    )
    for start in range(0, len(principles), 2):
        card_columns = st.columns(2, gap="large")
        for column, (title, context, explanation) in zip(
            card_columns,
            principles[start : start + 2],
        ):
            with column:
                _render_principle_card(title, context, explanation)

    st.divider()
    render_section_heading(
        "Prediction and evaluation safeguards",
        "Important project-specific constraints when interpreting or reviewing results.",
    )
    safeguard_columns = st.columns(2, gap="large")
    with safeguard_columns[0]:
        _render_principle_card(
            "Duration is excluded",
            "Avoiding target leakage",
            "`duration` is known only after a call. It is not requested or passed "
            "to the prediction pipeline because it would expose information "
            "unavailable at the time of a prospective outreach decision.",
        )
    with safeguard_columns[1]:
        _render_principle_card(
            "Keep the test set separate",
            "No tuning on final evaluation data",
            "The held-out test set has already been used for final evaluation. "
            "Do not reuse it for model fitting, hyperparameter or threshold "
            "selection, or iterative development.",
        )

    st.info(
        "This is a local Streamlit project, not a compliance certification or "
        "a complete privacy/security control system. Deployment-level access, "
        "transport, storage, and organizational safeguards must be reviewed "
        "separately."
    )


_render_ethical_considerations()
