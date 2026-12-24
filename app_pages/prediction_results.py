"""Saved prediction results page."""

import plotly.express as px
import streamlit as st

from utils.data import get_balanced_metrics, load_prediction_data
from utils.ui import render_page_header, render_plot


predictions = load_prediction_data().copy()
predictions["Result"] = predictions.apply(
    lambda row: "Correct" if row["Actual_Churn"] == row["Predicted_Churn"] else "Incorrect",
    axis=1,
)

render_page_header(
    "Churn intelligence / evaluation evidence",
    "Prediction results",
    "Review actual vs predicted churn from the saved held-out evaluation CSV and download the evidence set.",
    ":material/table_view:",
)

metrics = get_balanced_metrics(predictions)
incorrect_count = int((predictions["Result"] == "Incorrect").sum())
summary = st.columns(4)
summary[0].metric("Rows scored", f"{len(predictions):,}", border=True)
summary[1].metric("Actual churn", f"{(predictions['Actual_Churn'] == 'Yes').sum():,}", border=True)
summary[2].metric("Predicted churn", f"{(predictions['Predicted_Churn'] == 'Yes').sum():,}", border=True)
summary[3].metric("Incorrect calls", f"{incorrect_count:,}", border=True)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Actual vs predicted")
        comparison = predictions.melt(
            value_vars=["Actual_Churn", "Predicted_Churn"],
            var_name="Series",
            value_name="Churn",
        )
        counts = comparison.groupby(["Series", "Churn"]).size().reset_index(name="Customers")
        counts["Series"] = counts["Series"].map({"Actual_Churn": "Actual", "Predicted_Churn": "Predicted"})
        figure = px.bar(
            counts,
            x="Churn",
            y="Customers",
            color="Series",
            barmode="group",
            text="Customers",
            color_discrete_map={"Actual": "#22d3ee", "Predicted": "#9b8afb"},
        )
        render_plot(figure, "Actual and predicted counts for No and Yes churn", height=330)

with right:
    with st.container(border=True):
        st.subheader("Churn probability by actual class")
        figure = px.box(
            predictions,
            x="Actual_Churn",
            y="Churn_Probability",
            color="Actual_Churn",
            points=False,
            color_discrete_map={"No": "#22d3ee", "Yes": "#f472b6"},
        )
        figure.update_yaxes(range=[0, 1], tickformat=".0%")
        render_plot(figure, "Saved churn probabilities grouped by actual churn class", height=330)

st.subheader("Saved prediction rows")
filter_columns = st.columns([1, 1, 2])
with filter_columns[0]:
    result_filter = st.selectbox("Result", ["All rows", "Correct", "Incorrect"], key="result_filter")
with filter_columns[1]:
    churn_filter = st.selectbox("Actual churn", ["All", "Yes", "No"], key="actual_churn_filter")
with filter_columns[2]:
    minimum_probability = st.slider("Minimum churn probability", 0.0, 1.0, 0.0, 0.05, key="minimum_probability")

visible = predictions.copy()
if result_filter != "All rows":
    visible = visible[visible["Result"] == result_filter]
if churn_filter != "All":
    visible = visible[visible["Actual_Churn"] == churn_filter]
visible = visible[visible["Churn_Probability"] >= minimum_probability]
visible = visible.sort_values("Churn_Probability", ascending=False)

display_columns = ["CustomerID", "Actual_Churn", "Predicted_Churn", "Churn_Probability", "Result"]
table = visible[display_columns].copy()
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "Churn_Probability": st.column_config.ProgressColumn(
            "Churn probability",
            format="%.1f%%",
            min_value=0,
            max_value=1,
        ),
    },
    alt="Saved actual versus predicted churn rows",
)

download_columns = ["CustomerID", "Actual_Churn", "Predicted_Churn", "Churn_Probability"]
download_data = visible[download_columns].to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered CSV",
    data=download_data,
    file_name="zephyrlink_churn_predictions_filtered.csv",
    mime="text/csv",
    icon=":material/download:",
    width="content",
)

st.caption(
    f"Showing {len(visible):,} of {len(predictions):,} saved rows · "
    f"Balanced model accuracy: {metrics['accuracy']:.1%} · Source: customer_churn_predictions.csv"
)
