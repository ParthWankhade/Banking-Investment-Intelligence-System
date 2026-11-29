"""Interactive presentation of the existing exploratory analysis results."""

import calendar
import re

import altair as alt
import pandas as pd
import streamlit as st

from utils.dashboard import (
    apply_theme,
    load_text,
    render_page_header,
    render_section_heading,
)


_BANK_BLUE = "#1D5F96"
_BANK_TEAL = "#388F8B"
_BANK_INK = "#17324D"
_BANK_MUTED = "#60758A"
_MONTH_NAMES = {
    calendar.month_abbr[index].casefold(): calendar.month_name[index]
    for index in range(1, 13)
}


def _report_table(report: str, heading_fragment: str) -> list[dict[str, str]]:
    lines = report.splitlines()
    heading_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("#") and heading_fragment.casefold() in line.casefold()
        ),
        None,
    )
    if heading_index is None:
        raise ValueError(f"The EDA report is missing the '{heading_fragment}' section.")

    table_start = next(
        (
            index
            for index in range(heading_index + 1, len(lines))
            if lines[index].strip().startswith("|")
        ),
        None,
    )
    if table_start is None:
        raise ValueError(f"The EDA report has no table in the '{heading_fragment}' section.")

    table_lines: list[str] = []
    for line in lines[table_start:]:
        if not line.strip().startswith("|"):
            break
        table_lines.append(line.strip())

    parsed_rows: list[list[str]] = []
    for line in table_lines:
        cells = [
            cell.strip().replace("`", "")
            for cell in line.strip("|").split("|")
        ]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        parsed_rows.append(cells)

    if len(parsed_rows) < 2:
        raise ValueError(f"The EDA report table for '{heading_fragment}' is empty.")

    headers = parsed_rows[0]
    if any(len(row) != len(headers) for row in parsed_rows[1:]):
        raise ValueError(f"The EDA report table for '{heading_fragment}' is malformed.")
    return [
        dict(zip(headers, row))
        for row in parsed_rows[1:]
    ]


def _number(row: dict[str, str], field: str) -> float:
    value = row[field].replace(",", "").replace("%", "").strip()
    return float(value)


def _eda_frames(report: str) -> dict[str, pd.DataFrame]:
    target_rows = _report_table(report, "1. Target distribution")
    age_rows = _report_table(report, "2. Age distribution")
    job_rows = _report_table(report, "3. Job-wise subscription analysis")
    month_rows = _report_table(report, "4. Month-wise subscription analysis")
    matrix_rows = _report_table(report, "Correlation matrix")

    target = pd.DataFrame(
        [
            {
                "Outcome": row["Outcome"],
                "Customers": int(_number(row, "Customers")),
                "Percentage": _number(row, "Percentage"),
            }
            for row in target_rows
        ]
    )
    age = pd.DataFrame(
        [
            {
                "Age interval": row["Age interval (years)"],
                "Customers": int(_number(row, "Customers")),
                "Percentage": _number(row, "Percentage"),
            }
            for row in age_rows
        ]
    )
    jobs = pd.DataFrame(
        [
            {
                "Job": row["Job category"],
                "Customers": int(_number(row, "Customers")),
                "Yes customers": int(_number(row, "yes customers")),
                "Subscription rate (%)": _number(row, "Subscription rate"),
            }
            for row in job_rows
        ]
    )
    months = pd.DataFrame(
        [
            {
                "Month": _MONTH_NAMES.get(row["Month"].casefold(), row["Month"]),
                "Customers": int(_number(row, "Customers")),
                "Yes customers": int(_number(row, "yes customers")),
                "Subscription rate (%)": _number(row, "Subscription rate"),
            }
            for row in month_rows
        ]
    )

    variables = [field for field in matrix_rows[0] if field != "Numeric field"]
    correlations = pd.DataFrame(
        [
            {
                "Variable": row["Numeric field"],
                "Other variable": variable,
                "Pearson r": _number(row, variable),
            }
            for row in matrix_rows
            for variable in variables
        ]
    )
    return {
        "target": target,
        "age": age,
        "jobs": jobs,
        "months": months,
        "correlations": correlations,
        "correlation_variables": pd.DataFrame({"Variable": variables}),
    }


def _style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelColor=_BANK_MUTED,
            titleColor=_BANK_INK,
            gridColor="#E8EEF3",
            domainColor="#DCE5ED",
            tickColor="#DCE5ED",
        )
        .configure_title(color=_BANK_INK, anchor="start", fontSize=16)
        .configure_legend(labelColor=_BANK_INK, titleColor=_BANK_INK)
    )


def _chart_card(chart: alt.Chart, key: str, note: str | None = None) -> None:
    with st.container(border=True):
        st.altair_chart(
            _style_chart(chart),
            width="stretch",
            theme=None,
            key=key,
        )
        if note:
            st.caption(note)


def _insight_card(title: str, value: str, context: str) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(f"### {value}")
        st.caption(context)


def _render_eda() -> None:
    apply_theme()
    render_page_header(
        "EDA & Analytics",
        "Explore validated campaign outcomes, customer profiles, response patterns, and numeric relationships.",
        eyebrow="Data & insights",
    )

    report = load_text("reports/eda/eda_report.md", "EDA report")
    if report is None:
        return
    try:
        frames = _eda_frames(report)
    except (KeyError, ValueError) as exc:
        st.error(f"The existing EDA report could not be rendered: {exc}")
        return

    target = frames["target"]
    age = frames["age"]
    jobs = frames["jobs"]
    months = frames["months"]
    correlations = frames["correlations"]

    no_result = target.loc[target["Outcome"].str.casefold() == "no"].iloc[0]
    yes_result = target.loc[target["Outcome"].str.casefold() == "yes"].iloc[0]
    largest_age = age.loc[age["Customers"].idxmax()]
    highest_job = jobs.loc[jobs["Subscription rate (%)"].idxmax()]
    highest_month = months.loc[months["Subscription rate (%)"].idxmax()]
    key_correlation = correlations.loc[
        (
            (correlations["Variable"] == "emp.var.rate")
            & (correlations["Other variable"] == "euribor3m")
        )
        | (
            (correlations["Variable"] == "euribor3m")
            & (correlations["Other variable"] == "emp.var.rate")
        )
    ]
    if key_correlation.empty:
        st.error(
            "The existing EDA correlation matrix does not contain "
            "emp.var.rate and euribor3m."
        )
        return
    correlation_value = float(key_correlation.iloc[0]["Pearson r"])

    render_section_heading(
        "Validated findings",
        "Descriptive results from the existing EDA report; these observations do not establish causation.",
    )
    insight_columns = st.columns(3, gap="medium")
    insights = (
        (
            "Did not subscribe",
            f"{no_result['Percentage']:.2f}%",
            f"{int(no_result['Customers']):,} customer records",
        ),
        (
            "Subscribed",
            f"{yes_result['Percentage']:.2f}%",
            f"{int(yes_result['Customers']):,} customer records",
        ),
        (
            "Largest age interval",
            largest_age["Age interval"],
            f"{int(largest_age['Customers']):,} customers · {largest_age['Percentage']:.2f}%",
        ),
        (
            "Highest observed job rate",
            highest_job["Job"],
            f"{highest_job['Subscription rate (%)']:.2f}% · "
            f"{int(highest_job['Yes customers']):,} / {int(highest_job['Customers']):,}",
        ),
        (
            "Highest observed month rate",
            highest_month["Month"],
            f"{highest_month['Subscription rate (%)']:.2f}% · "
            f"{int(highest_month['Yes customers']):,} / {int(highest_month['Customers']):,}",
        ),
        (
            "Strong positive correlation",
            f"r = {correlation_value:.3f}",
            "emp.var.rate and euribor3m · correlation does not imply causation",
        ),
    )
    for index, insight in enumerate(insights):
        with insight_columns[index % len(insight_columns)]:
            _insight_card(*insight)

    st.divider()
    render_section_heading(
        "Campaign outcomes & customer profile",
        "Counts and shares are taken directly from the report tables that generated the original EDA charts.",
    )
    target_chart = (
        alt.Chart(target)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Outcome:N",
                title="Subscription outcome",
                sort=["no", "yes"],
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Customers:Q", title="Customer records"),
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
                alt.Tooltip("Customers:Q", title="Customers", format=","),
                alt.Tooltip("Percentage:Q", title="Share (%)", format=".2f"),
            ],
        )
        .properties(height=290, title="Target distribution")
    )
    age_chart = (
        alt.Chart(age)
        .mark_bar(color=_BANK_BLUE, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Age interval:N",
                title="Age interval (years)",
                sort=age["Age interval"].tolist(),
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Customers:Q", title="Customer records"),
            tooltip=[
                alt.Tooltip("Age interval:N", title="Age interval"),
                alt.Tooltip("Customers:Q", title="Customers", format=","),
                alt.Tooltip("Percentage:Q", title="Share (%)", format=".2f"),
            ],
        )
        .properties(height=290, title="Age distribution")
    )
    chart_columns = st.columns(2, gap="large")
    with chart_columns[0]:
        _chart_card(target_chart, "eda_target_chart")
    with chart_columns[1]:
        _chart_card(age_chart, "eda_age_chart")

    st.divider()
    render_section_heading(
        "Response by campaign segment",
        "Hover over a bar for the reported rate and group size. Filters change only the displayed categories.",
    )
    filter_columns = st.columns(2, gap="medium")
    with filter_columns[0]:
        selected_jobs = st.multiselect(
            "Job categories",
            jobs["Job"].tolist(),
            default=jobs["Job"].tolist(),
            key="eda_job_filter",
        )
    with filter_columns[1]:
        selected_months = st.multiselect(
            "Campaign months",
            months["Month"].tolist(),
            default=months["Month"].tolist(),
            key="eda_month_filter",
        )

    filtered_jobs = jobs.loc[jobs["Job"].isin(selected_jobs)]
    filtered_months = months.loc[months["Month"].isin(selected_months)]
    if filtered_jobs.empty:
        st.info("Select at least one job category to display its subscription rate.")
    else:
        job_order = filtered_jobs["Job"].tolist()
        job_chart = (
            alt.Chart(filtered_jobs)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X(
                    "Subscription rate (%):Q",
                    title="Customers who subscribed (%)",
                    scale=alt.Scale(domain=[0, max(35, float(jobs["Subscription rate (%)"].max()) * 1.1)]),
                ),
                y=alt.Y("Job:N", title="Job category", sort=job_order),
                color=alt.condition(
                    alt.datum.Job == str(highest_job["Job"]),
                    alt.value(_BANK_TEAL),
                    alt.value(_BANK_BLUE),
                ),
                tooltip=[
                    alt.Tooltip("Job:N", title="Job"),
                    alt.Tooltip("Subscription rate (%):Q", title="Rate (%)", format=".2f"),
                    alt.Tooltip("Customers:Q", title="Customers", format=","),
                    alt.Tooltip("Yes customers:Q", title="Subscribed", format=","),
                ],
            )
            .properties(height=360, title="Subscription rate by job")
        )
        with st.container(border=True):
            st.altair_chart(
                _style_chart(job_chart),
                width="stretch",
                theme=None,
                key="eda_job_chart",
            )
            st.caption(
                "Rates are descriptive and should be considered alongside each category’s group size."
            )

    if filtered_months.empty:
        st.info("Select at least one month to display its subscription rate.")
    else:
        month_order = filtered_months["Month"].tolist()
        month_chart = (
            alt.Chart(filtered_months)
            .mark_bar(color=_BANK_BLUE, cornerRadiusEnd=4)
            .encode(
                x=alt.X(
                    "Month:N",
                    title="Campaign contact month",
                    sort=month_order,
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y(
                    "Subscription rate (%):Q",
                    title="Customers who subscribed (%)",
                ),
                tooltip=[
                    alt.Tooltip("Month:N", title="Month"),
                    alt.Tooltip("Subscription rate (%):Q", title="Rate (%)", format=".2f"),
                    alt.Tooltip("Customers:Q", title="Customers", format=","),
                    alt.Tooltip("Yes customers:Q", title="Subscribed", format=","),
                ],
            )
            .properties(height=360, title="Subscription rate by month")
        )
        with st.container(border=True):
            st.altair_chart(
                _style_chart(month_chart),
                width="stretch",
                theme=None,
                key="eda_month_chart",
            )
            st.caption(
                "Calendar order and group sizes follow the existing EDA report."
            )

    st.divider()
    render_section_heading(
        "Numeric correlation",
        "Pearson correlations from the existing report; color indicates direction and strength of linear association.",
    )
    correlation_variables = frames["correlation_variables"]["Variable"].tolist()
    correlation_chart = (
        alt.Chart(correlations)
        .mark_rect()
        .encode(
            x=alt.X(
                "Other variable:N",
                title=None,
                sort=correlation_variables,
                axis=alt.Axis(labelAngle=-35, labelLimit=150, labelFontSize=10),
            ),
            y=alt.Y(
                "Variable:N",
                title=None,
                sort=correlation_variables,
                axis=alt.Axis(labelFontSize=10),
            ),
            color=alt.Color(
                "Pearson r:Q",
                title="Pearson r",
                scale=alt.Scale(
                    domain=[-1, 0, 1],
                    range=["#C36A5B", "#F4F7FA", _BANK_BLUE],
                ),
                legend=alt.Legend(format=".1f"),
            ),
            tooltip=[
                alt.Tooltip("Variable:N", title="Numeric field"),
                alt.Tooltip("Other variable:N", title="Compared with"),
                alt.Tooltip("Pearson r:Q", title="Pearson r", format=".3f"),
            ],
        )
        .properties(height=430, title="Numeric correlation heatmap")
    )
    _chart_card(
        correlation_chart,
        "eda_correlation_chart",
        "pdays is excluded because 999 is a sentinel code; y is categorical. "
        "duration is included for descriptive correlation only and remains excluded from prospective prediction. "
        "Correlation does not imply causation.",
    )

    report_without_image_links = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", report)
    with st.expander("Full EDA report and methodology"):
        st.markdown(report_without_image_links)


_render_eda()
