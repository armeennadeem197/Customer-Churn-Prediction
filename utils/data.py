"""Data loading, model inference, and evaluation helpers for the dashboard."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS_PATH = PROJECT_ROOT / "zephyrlink_customers_clean.csv"
MODEL_PATH = PROJECT_ROOT / "customer_churn_model.pkl"
PREDICTIONS_PATH = PROJECT_ROOT / "customer_churn_predictions.csv"

NUMERIC_COLUMNS = [
    "MonthlyChargeINR",
    "TotalChargesINR",
    "TenureMonths",
    "SupportTickets90d",
    "AvgMonthlyDataGB",
]

MODEL_FEATURES = [
    "City",
    "State",
    "Gender",
    "AgeBand",
    "Plan",
    "ContractType",
    "PaymentMethod",
    "PaperlessBilling",
    "MonthlyChargeINR",
    "TotalChargesINR",
    "TenureMonths",
    "SupportTickets90d",
    "AvgMonthlyDataGB",
    "StreamingAddOn",
]

TARGET_LABELS = ["No", "Yes"]


def _require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source.name} is missing required columns: {', '.join(missing)}")


@st.cache_data(show_spinner=False)
def load_customer_data() -> pd.DataFrame:
    """Load the original customer CSV used for analytics."""

    if not CUSTOMERS_PATH.exists():
        raise FileNotFoundError(f"Customer data file not found: {CUSTOMERS_PATH}")

    frame = pd.read_csv(CUSTOMERS_PATH)
    _require_columns(frame, ["CustomerID", "Churned", *MODEL_FEATURES], CUSTOMERS_PATH)

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in ["SignupDate", "ChurnDate"]:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")

    return frame


@st.cache_data(show_spinner=False)
def load_prediction_data() -> pd.DataFrame:
    """Load the saved held-out actual-vs-predicted CSV."""

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Prediction data file not found: {PREDICTIONS_PATH}")

    frame = pd.read_csv(PREDICTIONS_PATH)
    _require_columns(
        frame,
        ["CustomerID", "Actual_Churn", "Predicted_Churn", "Churn_Probability"],
        PREDICTIONS_PATH,
    )
    frame["Churn_Probability"] = pd.to_numeric(frame["Churn_Probability"], errors="coerce")
    frame["Churn_Probability"] = frame["Churn_Probability"].clip(lower=0, upper=1)
    return frame


@st.cache_resource(show_spinner=False)
def load_model_artifacts() -> dict[str, Any]:
    """Load the saved preprocessor and balanced Logistic Regression model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    artifacts = joblib.load(MODEL_PATH)
    if not isinstance(artifacts, dict) or "preprocessor" not in artifacts or "model" not in artifacts:
        raise ValueError(
            "customer_churn_model.pkl must contain a dictionary with 'preprocessor' and 'model' keys."
        )
    return artifacts


def build_model_features(values: dict[str, Any]) -> pd.DataFrame:
    """Create a correctly ordered, model-ready raw feature frame."""

    features = pd.DataFrame([values])
    for column in MODEL_FEATURES:
        if column not in features.columns:
            features[column] = np.nan
    return features[MODEL_FEATURES].copy()


def predict_customer(values: dict[str, Any]) -> dict[str, Any]:
    """Run one prediction through the saved preprocessor and balanced model."""

    artifacts = load_model_artifacts()
    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]
    raw_features = build_model_features(values)
    transformed_features = preprocessor.transform(raw_features)

    prediction = str(model.predict(transformed_features)[0])
    probabilities = model.predict_proba(transformed_features)[0]
    classes = [str(label) for label in model.classes_]
    if "Yes" not in classes:
        raise ValueError("Saved model does not expose a 'Yes' churn class.")

    probability_yes = float(probabilities[classes.index("Yes")])
    return {
        "prediction": prediction,
        "probability_yes": probability_yes,
        "probability_no": float(probabilities[classes.index("No")]) if "No" in classes else 1 - probability_yes,
    }


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, Any]:
    """Calculate evaluation metrics with stable No/Yes label ordering."""

    actual_values = actual.astype(str)
    predicted_values = predicted.astype(str)
    matrix = confusion_matrix(actual_values, predicted_values, labels=TARGET_LABELS)
    return {
        "accuracy": float(accuracy_score(actual_values, predicted_values)),
        "precision": float(precision_score(actual_values, predicted_values, pos_label="Yes", zero_division=0)),
        "recall": float(recall_score(actual_values, predicted_values, pos_label="Yes", zero_division=0)),
        "f1": float(f1_score(actual_values, predicted_values, pos_label="Yes", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def get_balanced_metrics(predictions: pd.DataFrame | None = None) -> dict[str, Any]:
    """Calculate balanced-model metrics from the saved prediction CSV."""

    frame = predictions if predictions is not None else load_prediction_data()
    return calculate_metrics(frame["Actual_Churn"], frame["Predicted_Churn"])


@st.cache_data(show_spinner="Building the original baseline for comparison...")
def get_original_baseline_metrics() -> dict[str, Any]:
    """Recreate the original unweighted baseline only when comparison is requested.

    The supplied pickle stores the preprocessor and balanced model, not the original
    model. This follows the deterministic split and preprocessing in check_dataset.py
    so the dashboard can show an evidence-based original-vs-balanced comparison.
    """

    customers = load_customer_data()
    artifacts = load_model_artifacts()
    preprocessor = artifacts["preprocessor"]

    X = customers.drop(columns=["CustomerID", "SignupDate", "Churned", "ChurnDate"], errors="ignore")
    y = customers["Churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    original_model = LogisticRegression(max_iter=1000)
    original_model.fit(X_train_processed, y_train)
    original_predicted = original_model.predict(X_test_processed)
    metrics = calculate_metrics(y_test, pd.Series(original_predicted, index=y_test.index))
    metrics["evaluation_rows"] = int(len(y_test))
    metrics["source"] = "Recreated from check_dataset.py split"
    return metrics


def clean_category_values(frame: pd.DataFrame, column: str) -> list[str]:
    """Return display-ready observed categories, excluding blank values."""

    values = frame[column].dropna().astype(str).str.strip()
    return sorted(value for value in values.unique().tolist() if value)
