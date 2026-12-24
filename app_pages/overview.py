"""Overview page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data import get_balanced_metrics, load_customer_data, load_model_artifacts, load_prediction_data
from utils.ui import format_inr, render_page_header, render_plot


customers = load_customer_data()
predictions = load_prediction_data()
load_model_artifacts()
metrics = get_balanced_metrics(predictions)

render_page_header(
    "Churn intelligence / executive view",
    "Customer churn overview",
    "A decision-ready snapshot of retention risk across the ZephyrLink customer base.",
    ":material/dashboard:",
)

total_customers = len(customers)
churned_customers = int((customers["Churned"].astype(str) == "Yes").sum())
churn_rate = churned_customers / total_customers if total_customers else 0
avg_monthly_charge = float(customers["MonthlyChargeINR"].mean())

kpi_columns = st.columns(4)
kpi_columns[0].metric("Total customers", f"{total_customers:,}", border=True)
kpi_columns[1].metric("Churned customers", f"{churned_customers:,}", border=True)
kpi_columns[2].metric("Customer churn rate", f"{churn_rate:.1%}", border=True)
kpi_columns[3].metric("Balanced model accuracy", f"{metrics['accuracy']:.1%}", border=True)

st.caption(
    f"Average monthly charge: {format_inr(avg_monthly_charge)} · "
    f"Evaluation set: {len(predictions):,} customers · Saved model artifact verified"
)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Churn mix")
        churn_mix = customers["Churned"].astype(str).value_counts().rename_axis("Status").reset_index(name="Customers")
        figure = px.pie(
            churn_mix,
            names="Status",
            values="Customers",
            hole=0.66,
            color="Status",
            color_discrete_map={"No": "#22d3ee", "Yes": "#f472b6"},
        )
        figure.update_traces(textinfo="percent", textfont_size=14)
        render_plot(figure, "Customer mix split between retained and churned customers", height=310)

with right:
    with st.container(border=True):
        st.subheader("Risk by contract")
        contract_summary = (
            customers.assign(ChurnFlag=(customers["Churned"].astype(str) == "Yes").astype(int))
            .groupby("ContractType", dropna=False, as_index=False)
            .agg(Customers=("CustomerID", "count"), Churn_Rate=("ChurnFlag", "mean"))
            .sort_values("Churn_Rate", ascending=True)
        )
        contract_summary["ContractType"] = contract_summary["ContractType"].fillna("Unknown").replace("", "Unknown")
        figure = px.bar(
            contract_summary,
            x="Churn_Rate",
            y="ContractType",
            orientation="h",
            text=contract_summary["Churn_Rate"].map(lambda value: f"{value:.1%}"),
            color="Churn_Rate",
            color_continuous_scale=["#22d3ee", "#9b8afb", "#f472b6"],
            hover_data={"Customers": True, "Churn_Rate": ":.1%"},
        )
        figure.update_layout(coloraxis_showscale=False)
        render_plot(figure, "Churn rate by customer contract type", height=310)

st.subheader("Portfolio signals")
signal_columns = st.columns(3)
with signal_columns[0]:
    with st.container(border=True):
        st.caption("Highest-risk plan")
        plan_rates = (
            customers.assign(ChurnFlag=(customers["Churned"].astype(str) == "Yes").astype(int))
            .groupby("Plan", as_index=False)["ChurnFlag"]
            .mean()
            .sort_values("ChurnFlag", ascending=False)
        )
        top_plan = plan_rates.iloc[0]
        st.metric(str(top_plan["Plan"]), f"{float(top_plan['ChurnFlag']):.1%} churn")
with signal_columns[1]:
    with st.container(border=True):
        st.caption("Average customer tenure")
        st.metric("Tenure", f"{customers['TenureMonths'].mean():.1f} months")
with signal_columns[2]:
    with st.container(border=True):
        st.caption("Prediction coverage")
        st.metric("Scored customers", f"{len(predictions) / total_customers:.1%}")

with st.container(border=True):
    st.subheader("How to read this workspace")
    st.markdown(
        "Use **Customer analytics** to explore the original customer population, "
        "**Model performance** to review the saved evaluation evidence, "
        "**Churn prediction** to score a new customer with the saved balanced model, "
        "and **Prediction results** to inspect and download the held-out predictions."
    )
