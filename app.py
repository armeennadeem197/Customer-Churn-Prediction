"""ZephyrLink customer churn dashboard entry point."""

import streamlit as st


st.set_page_config(
    page_title="ZephyrLink | Churn Intelligence",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)


pages = {
    "Workspace": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("app_pages/analytics.py", title="Customer analytics", icon=":material/groups:"),
        st.Page("app_pages/model_performance.py", title="Model performance", icon=":material/model_training:"),
        st.Page("app_pages/churn_prediction.py", title="Churn prediction", icon=":material/psychology:"),
        st.Page("app_pages/prediction_results.py", title="Prediction results", icon=":material/table_view:"),
    ]
}

page = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.markdown("## ◈ ZephyrLink")
    st.caption("Churn intelligence workspace")
    st.divider()
    st.caption("MODEL STATUS")
    st.success("Balanced logistic regression loaded", icon=":material/check_circle:")
    st.divider()
    st.caption("Data sources")
    st.caption("Customer analytics · original CSV")
    st.caption("Model evaluation · prediction CSV")
    st.caption("Last artifact refresh · 24 Dec 2026")

page.run()
