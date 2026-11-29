"""Shared read-only artifact loaders and Streamlit presentation helpers."""

import csv
import hashlib
import json
from html import escape
from pathlib import Path
from typing import NamedTuple
import xml.etree.ElementTree as ET

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_THEME_CSS = """
<style>
    :root {
        --bank-blue: #1d5f96;
        --bank-blue-dark: #174b78;
        --bank-blue-soft: #eaf3fb;
        --bank-sky: #5da8d8;
        --bank-teal: #388f8b;
        --bank-ink: #17324d;
        --bank-muted: #60758a;
        --bank-line: #dce5ed;
        --bank-canvas: #f4f7fa;
        --bank-surface: #ffffff;
        --bank-shadow: 0 5px 18px rgba(27, 55, 82, 0.06);
    }
    html, body, [class*="css"] {
        font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--bank-canvas);
        color: var(--bank-ink);
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 250, 0.92);
        border-bottom: 1px solid rgba(220, 229, 237, 0.7);
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding: 1.65rem 2rem 3rem;
    }
    h1, h2, h3, h4 {
        color: var(--bank-ink);
        letter-spacing: -0.025em;
    }
    h1 {
        font-size: clamp(1.8rem, 3vw, 2.45rem);
        font-weight: 720;
        line-height: 1.15;
    }
    h2, h3 {
        font-weight: 680;
    }
    p, label, li {
        color: var(--bank-ink);
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: var(--bank-muted);
    }
    [data-testid="stSidebar"] {
        background: #f9fbfd;
        border-right: 1px solid var(--bank-line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: var(--bank-ink);
    }
    [data-testid="stSidebarNav"] {
        padding: 0.4rem 0.75rem 1rem;
    }
    [data-testid="stSidebarNav"] a {
        border-radius: 9px;
        color: #435b72;
        margin: 0.12rem 0;
        transition: background-color 160ms ease, color 160ms ease, transform 160ms ease;
    }
    [data-testid="stSidebarNav"] a:hover {
        background: #edf4fa;
        color: var(--bank-blue-dark);
        transform: translateX(2px);
    }
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: var(--bank-blue-soft);
        border-left: 3px solid var(--bank-blue);
        color: var(--bank-blue-dark);
        font-weight: 700;
    }
    [data-testid="stMetric"] {
        background: var(--bank-surface);
        border: 1px solid var(--bank-line);
        border-radius: 13px;
        box-shadow: var(--bank-shadow);
        color: var(--bank-ink);
        min-height: 112px;
        padding: 1rem 1.1rem;
        transition: transform 170ms ease, box-shadow 170ms ease, border-color 170ms ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: #c4d7e7;
        box-shadow: 0 9px 22px rgba(27, 55, 82, 0.1);
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
    [data-testid="stMetricDelta"] {
        color: var(--bank-ink) !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.86rem;
        font-weight: 620;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.9rem !important;
        font-weight: 730 !important;
        line-height: 1.2;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--bank-surface);
        border: 1px solid var(--bank-line);
        border-radius: 14px;
        box-shadow: var(--bank-shadow);
        transition: transform 170ms ease, box-shadow 170ms ease, border-color 170ms ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #c4d7e7;
        box-shadow: 0 9px 22px rgba(27, 55, 82, 0.09);
        transform: translateY(-2px);
    }
    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"] {
        background: transparent;
        border: 0;
        box-shadow: none;
        min-height: 0;
        padding: 0;
    }
    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMetric"]:hover {
        border: 0;
        box-shadow: none;
        transform: none;
    }
    .stButton > button, .stDownloadButton > button,
    [data-testid="stPageLink"] a {
        border-radius: 9px;
        font-weight: 650;
        transition: background-color 150ms ease, color 150ms ease,
                    border-color 150ms ease, box-shadow 150ms ease, transform 100ms ease;
    }
    .stButton > button[kind="primary"] {
        background: var(--bank-blue);
        border-color: var(--bank-blue);
        color: white;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--bank-blue);
        box-shadow: 0 4px 12px rgba(29, 95, 150, 0.15);
        color: var(--bank-blue-dark);
        transform: translateY(-1px);
    }
    .stButton > button:active, .stDownloadButton > button:active {
        transform: scale(0.985);
    }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
    [data-testid="stPageLink"] a:focus-visible {
        box-shadow: 0 0 0 3px rgba(93, 168, 216, 0.3);
        outline: 2px solid var(--bank-blue);
        outline-offset: 2px;
    }
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
    [data-baseweb="select"] > div {
        background: white;
        border-radius: 8px;
    }
    [data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
    [data-baseweb="select"]:focus-within {
        border-color: var(--bank-blue);
        box-shadow: 0 0 0 2px rgba(29, 95, 150, 0.12);
    }
    .stMarkdownContainer table {
        border-collapse: separate;
        border-spacing: 0;
        border: 1px solid var(--bank-line);
        border-radius: 10px;
        overflow: hidden;
        width: 100%;
    }
    .stMarkdownContainer th {
        background: #eef4f8;
        color: var(--bank-ink);
        font-weight: 680;
    }
    .stMarkdownContainer th, .stMarkdownContainer td {
        border-bottom: 1px solid #e8eef3;
        padding: 0.58rem 0.72rem;
        text-align: left;
    }
    .stMarkdownContainer tr:last-child td {
        border-bottom: 0;
    }
    [data-testid="stImage"] img {
        border-radius: 11px;
        height: auto;
        max-width: 100%;
    }
    @keyframes bank-page-enter {
        from { opacity: 0.86; transform: translateY(5px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 760px) {
        [data-testid="stAppViewContainer"] .main .block-container {
            padding: 1.15rem 1rem 2rem;
        }
        [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }
        [data-testid="stMetric"] {
            min-height: 0;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: 0.01ms !important;
        }
    }
</style>
"""

class CsvTable(NamedTuple):
    columns: list[str]
    rows: list[dict[str, str]]


@st.cache_data(show_spinner=False)
def _read_csv(relative_path: str, digest: str) -> CsvTable:
    """Read and cache a project CSV without changing it."""
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise csv.Error("CSV is missing its header row.")
        return CsvTable(list(reader.fieldnames), list(reader))


def load_csv(relative_path: str, label: str) -> CsvTable | None:
    """Load a cached CSV and show a useful page-level error if unavailable."""
    try:
        path = PROJECT_ROOT / relative_path
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return _read_csv(relative_path, digest)
    except FileNotFoundError:
        st.error(f"{label} is unavailable: `{relative_path}` was not found.")
    except (csv.Error, UnicodeDecodeError, OSError) as exc:
        st.error(f"{label} could not be read: {exc}")
    return None


def count_saved_model_files() -> int:
    """Count the existing serialized model artifacts without loading them."""
    model_directory = PROJECT_ROOT / "ml" / "saved_models"
    if not model_directory.is_dir():
        return 0
    return sum(
        1
        for model_path in model_directory.glob("*_model.joblib")
        if model_path.is_file()
    )


@st.cache_data(show_spinner=False)
def _read_text(relative_path: str, digest: str) -> str:
    """Read and cache a project text artifact as UTF-8."""
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    return path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def _read_json(relative_path: str, digest: str):
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


@st.cache_data(show_spinner=False)
def _read_image(relative_path: str, digest: str) -> bytes:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    return path.read_bytes()


def _artifact_digest(relative_path: str) -> str:
    """Key cached file reads by current contents so replacements are not stale."""
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(relative_path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_text(relative_path: str, label: str) -> str | None:
    """Read a cached text artifact and show a useful page-level error."""
    try:
        return _read_text(relative_path, _artifact_digest(relative_path))
    except FileNotFoundError:
        st.error(f"{label} is unavailable: `{relative_path}` was not found.")
    except (UnicodeDecodeError, OSError) as exc:
        st.error(f"{label} could not be read: {exc}")
    return None


def load_json(relative_path: str, label: str):
    """Load a cached JSON artifact and show a useful page-level error."""
    try:
        return _read_json(relative_path, _artifact_digest(relative_path))
    except FileNotFoundError:
        st.error(f"{label} is unavailable: `{relative_path}` was not found.")
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        st.error(f"{label} could not be read: {exc}")
    return None


def load_image(relative_path: str, label: str) -> bytes | None:
    try:
        content = _read_image(relative_path, _artifact_digest(relative_path))
    except FileNotFoundError:
        st.error(f"{label} is unavailable: `{relative_path}` was not found.")
        return None
    except OSError as exc:
        st.error(f"{label} could not be read: {exc}")
        return None
    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        st.error(f"{label} is not a valid PNG image.")
        return None
    return content


def load_svg(relative_path: str, label: str) -> str | None:
    """Read and validate a local SVG before handing it to Streamlit's renderer."""
    content = load_text(relative_path, label)
    if content is None:
        return None

    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        st.error(f"{label} is not valid SVG/XML: {exc}")
        return None

    if not root.tag.endswith("svg"):
        st.error(f"{label} is not an SVG image.")
        return None
    return content


def apply_theme() -> None:
    """Apply the shared light corporate banking design system."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render the app logo in Streamlit's native navigation header."""
    st.logo(
        str(PROJECT_ROOT / "assets" / "bank_marketing_analytics.svg"),
        size="large",
        icon_image=":material/account_balance:",
    )


def render_page_header(title: str, description: str, eyebrow: str | None = None) -> None:
    """Render a consistent title and short page introduction."""
    if eyebrow:
        st.caption(eyebrow.upper())
    st.title(title)
    st.write(description)


def render_section_heading(title: str, description: str | None = None) -> None:
    """Render a consistent section title with optional supporting text."""
    st.subheader(title)
    if description:
        st.caption(description)


def render_kpi_card(
    label: str,
    value: str,
    *,
    context: str | None = None,
    help_text: str | None = None,
) -> None:
    """Render a compact KPI card using Streamlit's native metric component."""
    with st.container(border=True):
        st.metric(label, value, help=help_text)
        if context:
            st.caption(context)


def render_navigation_card(
    title: str,
    description: str,
    page: str,
    icon: str,
) -> None:
    """Render a navigation card linked to a registered Streamlit page."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(description)
        st.page_link(page, label=f"Open {title}", icon=icon)


def _markdown_cell(value: object) -> str:
    text = escape(str(value), quote=True).replace("\r", " ").replace("\n", " ")
    return text.replace("|", r"\|")


def render_table(
    columns: list[str],
    rows: list[dict[str, object]],
) -> None:
    """Render tabular values as an escaped Markdown table."""
    if not columns:
        st.info("No columns are available to display.")
        return
    if not rows:
        st.info("No records are available to display.")
        return

    header = "| " + " | ".join(_markdown_cell(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_markdown_cell(row.get(column, "")) for column in columns) + " |"
        for row in rows
    ]
    st.markdown("\n".join([header, separator, *body]))


def show_csv(
    relative_path: str,
    label: str,
    *,
    max_rows: int | None = 500,
) -> CsvTable | None:
    """Display a CSV table and return its loaded data for page-specific views."""
    data = load_csv(relative_path, label)
    if data is None:
        return None

    rows = data.rows
    if max_rows is not None and len(rows) > max_rows:
        st.caption(f"Showing {max_rows:,} of {len(rows):,} rows.")
        rows = rows[:max_rows]
    render_table(data.columns, rows)
    return data


def show_report(relative_path: str, label: str) -> str | None:
    """Render a Markdown report without enabling embedded HTML."""
    content = load_text(relative_path, label)
    if content is not None:
        st.markdown(content)
    return content


def render_svg(content: str, caption: str) -> None:
    """Render validated SVG content using Streamlit's image renderer."""
    st.image(content, caption=caption, width="stretch")


def infer_column_type(rows: list[dict[str, str]], column: str) -> str:
    """Infer a simple display type from observed CSV values."""
    values = [row.get(column, "") for row in rows if row.get(column, "") != ""]
    if not values:
        return "empty"

    try:
        for value in values:
            int(value)
        return "integer"
    except ValueError:
        pass

    try:
        for value in values:
            float(value)
        return "numeric"
    except ValueError:
        return "text"
