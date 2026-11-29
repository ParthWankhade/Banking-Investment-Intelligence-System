"""Compatibility entry point for the integrated Model 2 prediction page.

The supported application is the project's existing ``main.py`` site. This
module remains available for callers that referenced the former Model 2 page.
"""


def render_prediction_page() -> None:
    """Render the same saved-pipeline page used by the main application."""
    from utils.integrated_pages import investment_prediction

    investment_prediction()


if __name__ == "__main__":
    import streamlit as st

    st.info("Model 2 is part of the integrated application. Start it with: `streamlit run main.py`.")
