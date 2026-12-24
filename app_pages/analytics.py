"""Customer analytics page."""

import plotly.express as px
import streamlit as st

from utils.data import clean_category_values, load_customer_data
from utils.ui import render_page_header, render_plot


customers = load_customer_data()
render_page_header(
    "Churn intelligence / customer analytics",
    "Customer analytics",
    "Explore churn distribution, demographics, plans, and contract behavior from the original customer CSV.",
    ":material/groups:",
)

with st.sidebar:
    st.markdown("### Analytics filters")
    state_options = ["All states", *clean_category_values(customers, "State")]
    plan_options = ["All plans", *clean_category_values(customers, "Plan")]
    selected_state = st.selectbox("State", state_options, key="analytics_state")
    selected_plan = st.selectbox("Plan", plan_options, key="analytics_plan")

filtered = customers.copy()
if selected_state != "All states":
    filtered = filtered[filtered["State"].astype(str) == selected_state]
if selected_plan != "All plans":
    filtered = filtered[filtered["Plan"].astype(str) == selected_plan]

if filtered.empty:
    st.warning("No customers match the selected filters. Choose a broader segment to continue.", icon=":material/filter_alt_off:")
else:
    churned = int((filtered["Churned"].astype(str) == "Yes").sum())
    metrics = st.columns(4)
    metrics[0].metric("Customers in view", f"{len(filtered):,}", border=True)
    metrics[1].metric("Churned", f"{churned:,}", border=True)
    metrics[2].metric("Churn rate", f"{churned / len(filtered):.1%}", border=True)
    metrics[3].metric("Avg. tenure", f"{filtered['TenureMonths'].mean():.1f} mo", border=True)

    top_left, top_right = st.columns(2)
    with top_left:
        with st.container(border=True):
            st.subheader("Churn distribution")
            distribution = filtered["Churned"].astype(str).value_counts().rename_axis("Churned").reset_index(name="Customers")
            figure = px.bar(
                distribution,
                x="Churned",
                y="Customers",
                color="Churned",
                text="Customers",
                color_discrete_map={"No": "#22d3ee", "Yes": "#f472b6"},
            )
            render_plot(figure, "Number of retained and churned customers in the selected segment", height=320)

    with top_right:
        with st.container(border=True):
            st.subheader("Age-band profile")
            age_summary = (
                filtered.groupby(["AgeBand", "Churned"], dropna=False)
                .size()
                .reset_index(name="Customers")
            )
            age_summary["Churned"] = age_summary["Churned"].astype(str)
            figure = px.bar(
                age_summary,
                x="AgeBand",
                y="Customers",
                color="Churned",
                barmode="group",
                color_discrete_map={"No": "#22d3ee", "Yes": "#f472b6"},
            )
            render_plot(figure, "Retained and churned customers grouped by age band", height=320)

    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        with st.container(border=True):
            st.subheader("Churn rate by plan")
            plan_summary = (
                filtered.assign(ChurnFlag=(filtered["Churned"].astype(str) == "Yes").astype(int))
                .groupby("Plan", as_index=False)
                .agg(Customers=("CustomerID", "count"), Churn_Rate=("ChurnFlag", "mean"))
                .sort_values("Churn_Rate", ascending=True)
            )
            figure = px.bar(
                plan_summary,
                x="Churn_Rate",
                y="Plan",
                orientation="h",
                text=plan_summary["Churn_Rate"].map(lambda value: f"{value:.1%}"),
                color="Churn_Rate",
                color_continuous_scale=["#22d3ee", "#9b8afb", "#f472b6"],
                hover_data={"Customers": True, "Churn_Rate": ":.1%"},
            )
            figure.update_layout(coloraxis_showscale=False)
            render_plot(figure, "Churn rate across ZephyrLink customer plans", height=370)

    with bottom_right:
        with st.container(border=True):
            st.subheader("Contract mix")
            contract_summary = (
                filtered["ContractType"].fillna("Unknown").replace("", "Unknown").value_counts()
                .rename_axis("ContractType")
                .reset_index(name="Customers")
            )
            figure = px.pie(
                contract_summary,
                names="ContractType",
                values="Customers",
                hole=0.48,
                color_discrete_sequence=["#9b8afb", "#22d3ee", "#f472b6", "#fbbf24"],
            )
            render_plot(figure, "Customer distribution across contract types", height=370)

    with st.container(border=True):
        st.subheader("Data quality pulse")
        missing_values = filtered.isna().sum().sort_values(ascending=False)
        missing_values = missing_values[missing_values > 0].head(8).rename_axis("Field").reset_index(name="Missing values")
        if missing_values.empty:
            st.success("No missing values in the selected segment.", icon=":material/check_circle:")
        else:
            st.dataframe(
                missing_values,
                hide_index=True,
                width="stretch",
                alt="Missing-value counts in the selected customer segment",
            )
