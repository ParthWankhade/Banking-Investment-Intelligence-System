"""Display the recorded duplicate-safe v2 split and CV summary."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


def _render_split_page() -> None:
    apply_theme()
    render_page_header(
        "Train/Test Split & Cross-Validation",
        "Recorded group-aware assignments for the current duplicate_safe_v2 experiment.",
        eyebrow="Modeling · duplicate_safe_v2",
    )
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / "reports/splitting/duplicate_safe_v2/manifest.json"
    folds_path = root / "reports/splitting/duplicate_safe_v2/cross_validation_fold_summary.csv"
    if not manifest_path.is_file() or not folds_path.is_file():
        st.error("The recorded duplicate_safe_v2 split manifest or fold summary is unavailable.")
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds = pd.read_csv(folds_path)
    if manifest.get("experiment_version") != "v2" or len(folds) != 5:
        st.error("The v2 split artifacts do not have the expected experiment or five-fold summary.")
        return
    if not all(manifest.get("validation", {}).values()):
        st.error("One or more validation checks recorded in the v2 manifest failed.")
        return

    render_section_heading(
        "Current split: duplicate_safe_v2",
        "Values below are read from the checked-in v2 manifest and fold summary. This page does not generate assignments.",
    )
    train, test = manifest["train_class_distribution"], manifest["test_class_distribution"]
    metrics = (
        ("Training rows", f"{manifest['train_rows']:,}", f"No {train['no']:,} · Yes {train['yes']:,}"),
        ("Test rows", f"{manifest['test_rows']:,}", f"No {test['no']:,} · Yes {test['yes']:,}"),
        ("Train/test method", manifest["train_test_method"], "3 group-stratified partitions; one held out"),
        ("CV method", manifest["cv_method"], "5 folds; training partition only"),
    )
    columns = st.columns(4, gap="medium")
    for column, (label, value, context) in zip(columns, metrics):
        with column:
            render_kpi_card(label, value, context=context)

    st.markdown("#### Training and test class distributions")
    st.dataframe(pd.DataFrame([
        {"Split": "Training", "Rows": manifest["train_rows"], "No": train["no"], "Yes": train["yes"]},
        {"Split": "Test", "Rows": manifest["test_rows"], "No": test["no"], "Yes": test["yes"]},
    ]), hide_index=True, width="stretch")

    parameters = manifest["cv_parameters"]
    st.markdown("#### Five CV validation fold distributions")
    st.caption(
        f"{manifest['cv_method']}: n_splits={parameters['n_splits']}, "
        f"shuffle={str(parameters['shuffle']).lower()}, random_state={parameters['random_state']}. "
        "These recorded folds cover training rows only; the test set is excluded."
    )
    st.dataframe(folds.rename(columns={
        "fold": "Fold", "validation_records": "Validation rows",
        "no": "No", "yes": "Yes", "no_percent": "No share (%)", "yes_percent": "Yes share (%)",
    }), hide_index=True, width="stretch")

    duplicate = manifest["duplicate_analysis"]
    st.markdown("#### Why groups stay together")
    st.write(
        f"Rows with identical model inputs are assigned as a group, so a repeated input "
        f"cannot appear on both sides of a train/test or CV boundary. The v2 audit found "
        f"{duplicate['model_feature_duplicate_rows']:,} rows across "
        f"{duplicate['model_feature_distinct_duplicate_groups']:,} repeated-input groups. "
        "This reduces leakage from seeing the same input during fitting and validation."
    )
    st.write(
        f"{duplicate['identical_feature_conflicting_target_groups']:,} groups had identical "
        "model inputs but mixed target labels. They were retained because their observed "
        "outcomes conflict; dropping them would discard real records and bias the data. "
        "Group assignment still keeps each such group intact."
    )
    checks = manifest["validation"]
    if checks.get("no_duplicate_group_train_test") and checks.get("no_duplicate_group_cross_cv"):
        st.success("Verified by the v2 manifest: no duplicate group crosses train/test or CV validation boundaries.")
    else:
        st.error("The v2 manifest reports duplicate groups crossing a split boundary.")

    st.info(
        "The test set has already been used for the project's final evaluation. "
        "Do not reuse it for training, tuning, threshold selection, or iterative development."
    )
    st.caption(
        "Historical split results remain in `reports/splitting/` and `reports/splitting/duplicate_safe_v1/`; "
        "they are not the current v2 assignments."
    )


_render_split_page()
