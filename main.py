"""Bank Marketing Analytics dashboard and native multi-page navigation."""

import streamlit as st

import config
from utils.dashboard import (
    CsvTable,
    apply_theme,
    load_csv,
    load_json,
    load_svg,
    render_kpi_card,
    render_navigation_card,
    render_page_header,
    render_section_heading,
    render_sidebar_brand,
    render_svg,
)
from utils.integrated_pages import (
    investment_cv,
    investment_dataset_explorer,
    investment_development,
    investment_eda,
    investment_evaluation,
    investment_prediction,
    investment_preprocessing,
    ensure_model1_cache_current,
    render_decision_support,
    render_integrated_ethics,
)


st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout=config.PAGE_LAYOUT,
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar_brand()
ensure_model1_cache_current()

_INVESTMENT_PREDICTION_PAGE = st.Page(
    investment_prediction, title="Investment Intention Prediction", icon=":material/trending_up:"
)
_DECISION_SUPPORT_PAGE = st.Page(
    render_decision_support, title="Cross-Layer Decision Support", icon=":material/account_tree:"
)


def _target_counts(
    dataset: CsvTable | None,
) -> dict[str, int]:
    counts = {"no": 0, "yes": 0}
    if dataset is not None and "y" in dataset.columns:
        for row in dataset.rows:
            label = row.get("y", "").strip().casefold()
            if label in counts:
                counts[label] += 1
        return counts

    return counts


def render_dashboard() -> None:
    render_page_header(
        "Banking & Investment Intelligence System",
        "An Integrated Machine Learning and Decision Support Platform. Explore two "
        "independent prediction layers and a transparent rule-based interpretation.",
        eyebrow="Project overview",
    )

    render_section_heading(
        "System at a glance",
        "Three layers with clearly separated populations and purposes.",
    )
    layer_preview = st.columns(3, gap="medium")
    layer_preview[0].markdown(
        "**Layer 1 — Bank Marketing Campaign Subscription Prediction**\n\n"
        "Classification estimates whether a customer will subscribe to a bank term deposit."
    )
    layer_preview[1].markdown(
        "**Layer 2 — Mutual Fund Investment Intention Prediction**\n\n"
        "Regression estimates mutual-fund investment intention from behavioural and psychological questionnaire variables."
    )
    layer_preview[2].markdown(
        "**Layer 3 — Cross-Layer Decision Support**\n\n"
        "Transparent rule-based interpretation of the independent outputs of Model 1 and Model 2."
    )
    st.info(
        "Layer 1 and Layer 2 use independent datasets and populations. Their records are not linked."
    )

    dataset = load_csv("data/raw/01_original_dataset.csv", "Original dataset")
    cv_comparison = load_csv(
        "reports/model_training/duplicate_safe_v2/model_comparison_summary.csv",
        "duplicate_safe_v2 cross-validation comparison",
    )
    test_metrics = load_json(
        "reports/model_evaluation/duplicate_safe_v2/test_metrics.json",
        "duplicate_safe_v2 final test metrics",
    )
    training_configuration = load_json(
        "reports/model_training/duplicate_safe_v2/training_configuration.json",
        "duplicate_safe_v2 training configuration",
    )
    feature_manifest = load_json(
        "reports/splitting/duplicate_safe_v2/manifest.json",
        "duplicate_safe_v2 feature manifest",
    )

    class_counts = _target_counts(dataset)
    if dataset is not None:
        record_count = len(dataset.rows)
    else:
        record_count = None
    input_features = (
        len(feature_manifest["model_feature_columns"])
        if feature_manifest and feature_manifest.get("model_feature_columns")
        else None
    )

    source_has_target = dataset is not None and "y" in dataset.columns
    total_target_count = (
        record_count
        if source_has_target and record_count is not None
        else sum(class_counts.values())
    )
    target_available = total_target_count > 0 and sum(class_counts.values()) > 0
    subscription_rate = (
        class_counts["yes"] / total_target_count * 100
        if target_available
        else None
    )
    evaluated_algorithm_count = len(cv_comparison.rows) if cv_comparison else None
    selected_model = training_configuration.get("selected_model") if training_configuration else None
    selected_model_name = {"random_forest": "Random Forest"}.get(selected_model)
    selected_model_cv = next(
        (row for row in (cv_comparison.rows if cv_comparison else []) if row.get("model") == selected_model),
        None,
    )

    render_section_heading("Campaign at a glance")
    kpi_columns = st.columns(4)
    with kpi_columns[0]:
        render_kpi_card(
            "Campaign records",
            f"{record_count:,}" if record_count is not None else "Unavailable",
            context="Original source CSV · read-only",
        )
    with kpi_columns[1]:
        feature_value = f"{input_features}" if input_features is not None and source_has_target else "Unavailable"
        render_kpi_card(
            "Model 1 input features",
            feature_value,
            context="Selected model input schema",
            help_text="Target y is not counted among the model input features.",
        )
    with kpi_columns[2]:
        render_kpi_card(
            "Subscription rate",
            f"{subscription_rate:.2f}%" if subscription_rate is not None else "Unavailable",
            context=(
                f"{class_counts['yes']:,} positive labels"
                if subscription_rate is not None
                else "Target counts are unavailable"
            ),
        )
    with kpi_columns[3]:
        render_kpi_card(
            "Model 1 algorithms",
            str(evaluated_algorithm_count) if evaluated_algorithm_count is not None else "Unavailable",
            context="Current duplicate-safe experiment",
        )

    st.divider()
    overview_columns = st.columns((1.05, 0.95), gap="large")
    with overview_columns[0]:
        with st.container(border=True):
            render_section_heading(
                "Subscription overview",
                "The target distribution from the original campaign dataset.",
            )
            target_columns = st.columns(2)
            target_columns[0].metric(
                "Subscribed · yes",
                f"{class_counts['yes']:,}" if target_available else "Unavailable",
            )
            target_columns[1].metric(
                "Did not subscribe · no",
                f"{class_counts['no']:,}" if target_available else "Unavailable",
            )
            target_chart = load_svg(
                "reports/eda/target_distribution.svg",
                "Target distribution chart",
            )
            if target_chart is not None:
                render_svg(target_chart, "Subscription class distribution")
            elif dataset is None:
                st.info("The target chart is not available.")
    with overview_columns[1]:
        with st.container(border=True):
            render_section_heading(
                "Current experiment: duplicate_safe_v2",
                f"{selected_model_name} selected using training-partition cross-validation."
                if selected_model_name else "Selected model is unavailable in the saved training configuration.",
            )
            st.markdown(f"**Selected model: {selected_model_name or 'Unavailable'}**")
            cv_column, test_f1_column = st.columns(2)
            with cv_column:
                st.metric(
                    "Mean CV F1 (training partition)",
                    f"{float(selected_model_cv['mean_f1']):.4f}"
                    if selected_model_cv
                    else "Unavailable",
                )
            with test_f1_column:
                st.metric(
                    "Final held-out test F1",
                    f"{float(test_metrics['f1_score']):.4f}"
                    if test_metrics
                    else "Unavailable",
                )
            test_recall_column, test_auc_column = st.columns(2)
            with test_recall_column:
                st.metric(
                    "Final held-out test recall",
                    f"{float(test_metrics['recall']):.4f}"
                    if test_metrics
                    else "Unavailable",
                )
            with test_auc_column:
                st.metric(
                    "Final held-out test ROC-AUC",
                    f"{float(test_metrics['roc_auc']):.4f}"
                    if test_metrics
                    else "Unavailable",
                )
            st.caption(
                "CV and final test metrics come from separate v2 partitions. The "
                "held-out test set has already been used and must not be reused for tuning."
            )

    render_section_heading(
        "duplicate_safe_v2 cross-validation comparison",
        "All six algorithms on the v2 training partition. These are CV results, not test scores.",
    )
    if cv_comparison is None:
        st.info("The v2 cross-validation comparison is unavailable.")
    else:
        overview_rows = []
        for row in cv_comparison.rows:
            try:
                overview_rows.append(
                    {
                        "Model": row["display_name"],
                        "Mean CV F1": f"{float(row['mean_f1']):.4f}",
                    }
                )
            except (KeyError, ValueError):
                continue
        st.dataframe(overview_rows, hide_index=True, width="stretch")

    st.divider()
    render_section_heading(
        "Explore the project",
        "Open a completed analysis page or use the existing prediction workflow.",
    )
    navigation_cards = (
        (
            "Dataset Explorer",
            "Browse the original data, summaries, and target distribution.",
            "pages/1_Dataset_Explorer.py",
            ":material/table_view:",
        ),
        (
            "EDA & Analytics",
            "Review the five existing exploratory analysis charts and findings.",
            "pages/2_EDA_Analytics.py",
            ":material/insights:",
        ),
        (
            "Model Development",
            "See the six duplicate-safe v2 models and training-partition CV results.",
            "pages/4_Model_Development.py",
            ":material/model_training:",
        ),
        (
            "Model Evaluation",
            "Review the final held-out v2 test metrics, confusion matrix, and curves.",
            "pages/6_Model_Evaluation.py",
            ":material/assessment:",
        ),
        (
            "Customer Prediction",
            "Use the selected v2 Random Forest for one validated customer record.",
            "pages/7_Customer_Prediction.py",
            ":material/person_search:",
        ),
        (
            "Bulk Prediction",
            "Validate a CSV and download predictions with row-level errors.",
            "pages/8_Bulk_Prediction.py",
            ":material/upload_file:",
        ),
    )
    navigation_columns = st.columns(3, gap="medium")
    for index, (title, description, page_path, icon) in enumerate(navigation_cards):
        with navigation_columns[index % len(navigation_columns)]:
            render_navigation_card(title, description, page_path, icon)

    st.info(
        "Model Development shows v2 group-aware cross-validation on the training "
        "partition. Model Evaluation shows the separate, one-time held-out v2 test results."
    )

    st.divider()
    m2_metrics = load_csv("reports/model2/model_comparison.csv", "Model 2 comparison")
    m2_dataset = load_csv("data/model2/raw/CODED_DATA(paper).csv", "Model 2 dataset")
    selected_m2 = next((r for r in m2_metrics.rows if r.get("model") == "Lasso"), None) if m2_metrics else None
    render_section_heading("Layer 2 · Mutual fund investment intention", "A separate 423-record survey study; these records are not linked to Model 1 customers.")
    model2_columns = st.columns(3)
    for col, label, value in zip(model2_columns, ("Survey records", "Original columns", "Algorithms compared"),
                                (f"{len(m2_dataset.rows):,}" if m2_dataset else "Unavailable",
                                 str(len(m2_dataset.columns)) if m2_dataset else "Unavailable",
                                 str(len(m2_metrics.rows)) if m2_metrics else "Unavailable")):
        col.metric(label, value)
    model2_detail_cols = st.columns(3)
    for col, label, value in zip(model2_detail_cols, ("Selected algorithm", "Holdout R²", "Holdout RMSE"),
                                 ("Lasso Regression" if selected_m2 else "Unavailable",
                                  f"{float(selected_m2['test_r2']):.4f}" if selected_m2 else "Unavailable",
                                  f"{float(selected_m2['test_rmse']):.4f}" if selected_m2 else "Unavailable")):
        col.metric(label, value)
    if selected_m2:
        st.caption(f"Eight regression algorithms · holdout RMSE {float(selected_m2['test_rmse']):.4f} · selected by lowest mean training-CV RMSE {float(selected_m2['cv_rmse_mean']):.4f}.")
    render_section_heading(
        "Three-layer system",
        "A first-time guide to the purpose of each part of this project.",
    )
    layer_cards = st.columns(3, gap="large")
    layer_descriptions = (
        (
            "Layer 1 \u2014 Bank Marketing Campaign Subscription Prediction",
            "Classification estimates whether a record will subscribe to a bank term deposit.",
        ),
        (
            "Layer 2 \u2014 Mutual Fund Investment Intention Prediction",
            "Regression estimates stated mutual-fund intention from behavioural and psychological questionnaire variables.",
        ),
        (
            "Layer 3 \u2014 Cross-Layer Decision Support",
            "Transparent, illustrative rules interpret independent outputs from Model 1 and Model 2.",
        ),
    )
    for column, (title, description) in zip(layer_cards, layer_descriptions):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.write(description)
    st.warning(
        "Layer 1 and Layer 2 were trained on independent datasets representing "
        "different populations. Their records are not linked, and the cross-layer "
        "rules do not produce a validated same-customer prediction."
    )
    shortcut_cols = st.columns(3)
    shortcut_cols[0].page_link("pages/7_Customer_Prediction.py", label="Layer 1 customer prediction", icon=":material/person_search:")
    shortcut_cols[1].page_link(_INVESTMENT_PREDICTION_PAGE, label="Layer 2 intention prediction", icon=":material/trending_up:")
    shortcut_cols[2].page_link(_DECISION_SUPPORT_PAGE, label="Layer 3 decision support", icon=":material/account_tree:")


page_groups = {
    "Overview": [
        st.Page(
            render_dashboard,
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
    ],
    "LAYER 1 — BANK MARKETING PREDICTION": [
        st.Page(
            "pages/1_Dataset_Explorer.py",
            title="Dataset Explorer",
            icon=":material/table_view:",
        ),
        st.Page(
            "pages/2_EDA_Analytics.py",
            title="EDA & Analytics",
            icon=":material/insights:",
        ),
        st.Page(
            "pages/3_Preprocessing.py",
            title="Preprocessing",
            icon=":material/tune:",
        ),
        st.Page(
            "pages/4_Model_Development.py",
            title="Model Development",
            icon=":material/model_training:",
        ),
        st.Page(
            "pages/5_Train_Test_Split_CV.py",
            title="Train/Test Split & Cross-Validation",
            icon=":material/splitscreen:",
        ),
        st.Page(
            "pages/6_Model_Evaluation.py",
            title="Model Evaluation",
            icon=":material/assessment:",
        ),
        st.Page(
            "pages/7_Customer_Prediction.py",
            title="Customer Prediction",
            icon=":material/person_search:",
        ),
        st.Page(
            "pages/8_Bulk_Prediction.py",
            title="Bulk Prediction",
            icon=":material/upload_file:",
        ),
    ],
    "LAYER 2 — INVESTMENT INTENTION PREDICTION": [
        st.Page(investment_dataset_explorer, title="Investment Dataset Explorer", icon=":material/table_view:"),
        st.Page(investment_eda, title="Investment EDA & Analytics", icon=":material/insights:"),
        st.Page(investment_preprocessing, title="Investment Data Preprocessing", icon=":material/tune:"),
        st.Page(investment_development, title="Investment Model Development", icon=":material/model_training:"),
        st.Page(investment_cv, title="Investment Train/Test & Cross-Validation", icon=":material/splitscreen:"),
        st.Page(investment_evaluation, title="Investment Model Evaluation", icon=":material/assessment:"),
        _INVESTMENT_PREDICTION_PAGE,
    ],
    "LAYER 3 — CROSS-LAYER DECISION SUPPORT": [
        _DECISION_SUPPORT_PAGE,
    ],
    "Ethics & guidance": [
        st.Page(
            render_integrated_ethics,
            title="Ethical Considerations",
            icon=":material/verified_user:",
        ),
    ],
}
navigation = st.navigation(page_groups)
navigation.run()
