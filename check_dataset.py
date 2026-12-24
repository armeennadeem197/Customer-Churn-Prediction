
# =====================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# =====================================================


# STEP 1: Import Libraries

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# STEP 2: Load Dataset

df = pd.read_csv("zephyrlink_customers_clean.csv")

print("\n--- DATASET INFORMATION ---")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Customer IDs:")
print(df["CustomerID"].duplicated().sum())


# STEP 3: Explore Dataset

print("\n--- CHURN DISTRIBUTION ---")
print(df["Churned"].value_counts())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- CONTRACT TYPE ---")
print(df["ContractType"].value_counts(dropna=False))

print("\n--- SUPPORT TICKETS ---")
print(df["SupportTickets90d"].describe())

print("\n--- AVERAGE MONTHLY DATA ---")
print(df["AvgMonthlyDataGB"].describe())

print("\n--- TENURE ---")
print(df["TenureMonths"].describe())

print("\n--- CHURN PERCENTAGE ---")
print(df["Churned"].value_counts(normalize=True) * 100)


# STEP 4: Analyze Missing Total Charges

print("\n--- TOTAL CHARGES ANALYSIS ---")

missing_total = df[df["TotalChargesINR"].isnull()]

print("Missing Total Charges:", len(missing_total))

print("\nTenure of Missing Total Charges:")
print(missing_total["TenureMonths"].value_counts())

print("\nChurn Status of Missing Total Charges:")
print(missing_total["Churned"].value_counts())

print("\nZero Tenure Customers:")
print((df["TenureMonths"] == 0).sum())


# STEP 5: Check Category Values

print("\n--- CATEGORY VALUES ---")

columns = [
    "Gender",
    "AgeBand",
    "Plan",
    "ContractType",
    "PaymentMethod",
    "PaperlessBilling",
    "StreamingAddOn",
    "Churned"
]

for col in columns:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))


# STEP 6: Separate Target and Features

# Target column
y = df["Churned"]

# Remove unnecessary columns
# ChurnDate is excluded to avoid data leakage
X = df.drop(
    columns=[
        "CustomerID",
        "SignupDate",
        "Churned",
        "ChurnDate"
    ]
)

print("\n--- FEATURES AND TARGET ---")

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nSelected Features:")
print(X.head())


# STEP 7: Identify Numerical and Categorical Features

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

print("\nTotal Numerical Features:", len(numerical_features))
print("Total Categorical Features:", len(categorical_features))


# STEP 8: Split Data into Training and Testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- TRAIN TEST SPLIT ---")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Churn Distribution:")
print(y_train.value_counts())

print("\nTesting Churn Distribution:")
print(y_test.value_counts())


# STEP 9: Create Preprocessing Pipeline

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\nPreprocessing Pipeline Created Successfully!")


# STEP 10: Apply Preprocessing

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\n--- PREPROCESSING RESULTS ---")

print("Original Training Shape:", X_train.shape)
print("Processed Training Shape:", X_train_processed.shape)

print("Original Testing Shape:", X_test.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nMissing Values Handled and Categories Encoded!")


# STEP 11: Train Original Logistic Regression Model

model = LogisticRegression(max_iter=1000)

model.fit(X_train_processed, y_train)

print("\nOriginal Logistic Regression Model Trained Successfully!")


# STEP 12: Make Original Model Predictions

y_pred = model.predict(X_test_processed)

print("\nFirst 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])


# STEP 13: Evaluate Original Model

original_accuracy = accuracy_score(y_test, y_pred)

print("\n--- ORIGINAL MODEL ACCURACY ---")
print(round(original_accuracy * 100, 2), "%")

print("\n--- ORIGINAL CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

print("\n--- ORIGINAL CONFUSION MATRIX ---")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["No", "Yes"]
    )
)


# STEP 14: Train Balanced Logistic Regression Model

balanced_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

balanced_model.fit(X_train_processed, y_train)

print("\nBalanced Logistic Regression Model Trained Successfully!")


# STEP 15: Make Balanced Model Predictions

balanced_pred = balanced_model.predict(X_test_processed)


# STEP 16: Evaluate Balanced Model

balanced_accuracy = accuracy_score(y_test, balanced_pred)

print("\n--- BALANCED MODEL ACCURACY ---")
print(round(balanced_accuracy * 100, 2), "%")

print("\n--- BALANCED CLASSIFICATION REPORT ---")
print(classification_report(y_test, balanced_pred))

print("\n--- BALANCED CONFUSION MATRIX ---")

print(
    confusion_matrix(
        y_test,
        balanced_pred,
        labels=["No", "Yes"]
    )
)


# STEP 17: Compare Both Models

print("\n--- MODEL COMPARISON ---")

print(
    "Original Model Accuracy:",
    round(original_accuracy * 100, 2), "%"
)

print(
    "Balanced Model Accuracy:",
    round(balanced_accuracy * 100, 2), "%"
)

print("\nCustomer Churn Prediction Completed Successfully!")


# STEP 19: Save Trained Model and Export Predictions

import joblib

# Save preprocessing and balanced model together
joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": balanced_model
    },
    "customer_churn_model.pkl"
)

print("\nTrained Model Saved Successfully!")


# Create prediction results
prediction_results = pd.DataFrame({
    "CustomerID": df.loc[X_test.index, "CustomerID"].values,
    "Actual_Churn": y_test.values,
    "Predicted_Churn": balanced_pred,
    "Churn_Probability": balanced_model.predict_proba(
        X_test_processed
    )[:, list(balanced_model.classes_).index("Yes")]
})

# Save predictions to CSV
prediction_results.to_csv(
    "customer_churn_predictions.csv",
    index=False
)

print("\nPrediction CSV Exported Successfully!")
print(prediction_results.head())

print("\nFinal Project Files Created!")
