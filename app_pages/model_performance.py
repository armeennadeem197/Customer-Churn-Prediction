"""Model performance page."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data import get_balanced_metrics, get_original_baseline_metrics, load_prediction_data
from utils.ui import render_page_header, render_plot


predictions = load_prediction_data()
balanced = get_balanced_metrics(predictions)
original = get_original_baseline_metrics()

render_page_header(
    "Churn intelligence / model governance",
    "Model performance",
    "Transparent evaluation of the original and class-balanced Logistic Regression approaches.",
    ":material/model_training:",
)

st.info(
    "The balanced model is loaded directly from customer_churn_model.pkl. "
    "The original unweighted baseline is reconstructed once, using the deterministic split and saved preprocessor from check_dataset.py, because the supplied pickle stores only the balanced model.",
    icon=":material/verified:",
)

comparison = pd.DataFrame(
    [
        {
            "Model": "Original Logistic Regression",
            "Accuracy": original["accuracy"],
            "Precision": original["precision"],
            "Recall": original["recall"],
            "F1-score": original["f1"],
        },
        {
            "Model": "Balanced Logistic Regression",
            "Accuracy": balanced["accuracy"],
            "Precision": balanced["precision"],
            "Recall": balanced["recall"],
            "F1-score": balanced["f1"],
        },
    ]
)

kpis = st.columns(4)
kpis[0].metric("Balanced accuracy", f"{balanced['accuracy']:.1%}", border=True)
kpis[1].metric("Balanced precision", f"{balanced['precision']:.1%}", border=True)
kpis[2].metric("Balanced recall", f"{balanced['recall']:.1%}", border=True)
kpis[3].metric("Balanced F1-score", f"{balanced['f1']:.1%}", border=True)

left, right = st.columns([1.2, 1])
with left:
    with st.container(border=True):
        st.subheader("Original vs balanced model")
        long_comparison = comparison.melt(id_vars="Model", var_name="Metric", value_name="Score")
        figure = px.bar(
            long_comparison,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=long_comparison["Score"].map(lambda value: f"{value:.1%}"),
            color_discrete_map={
                "Original Logistic Regression": "#64748b",
                "Balanced Logistic Regression": "#9b8afb",
            },
        )
        figure.update_yaxes(range=[0, 1], tickformat=".0%")
        render_plot(figure, "Comparison of accuracy, precision, recall, and F1-score by model", height=370)

with right:
    with st.container(border=True):
        st.subheader("Balanced confusion matrix")
        matrix = balanced["confusion_matrix"]
        figure = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=["Predicted: No", "Predicted: Yes"],
                y=["Actual: No", "Actual: Yes"],
                text=matrix,
                texttemplate="%{text}",
                textfont={"size": 20, "color": "#f8fafc"},
                colorscale=[[0, "#172554"], [0.5, "#4c1d95"], [1, "#db2777"]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Customers: %{z}<extra></extra>",
            )
        )
        render_plot(figure, "Balanced model confusion matrix for No and Yes churn classes", height=370)

st.subheader("Evaluation detail")
detail = comparison.copy()
for column in ["Accuracy", "Precision", "Recall", "F1-score"]:
    detail[column] = detail[column].map(lambda value: f"{value:.1%}")
st.dataframe(detail, hide_index=True, width="stretch", alt="Original and balanced model evaluation metrics")

detail_columns = st.columns(4)
detail_columns[0].metric("True negatives", f"{balanced['true_negative']:,}", border=True)
detail_columns[1].metric("False positives", f"{balanced['false_positive']:,}", border=True)
detail_columns[2].metric("False negatives", f"{balanced['false_negative']:,}", border=True)
detail_columns[3].metric("True positives", f"{balanced['true_positive']:,}", border=True)

st.caption(
    f"Balanced evaluation source: customer_churn_predictions.csv · {len(predictions):,} saved held-out rows · "
    "higher recall is favored here because missed churn is usually more costly than an extra retention review."
)
