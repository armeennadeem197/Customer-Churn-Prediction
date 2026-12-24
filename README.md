# 🚀 Customer Churn Prediction Using Machine Learning

A Machine Learning project that predicts customer churn using customer data and Logistic Regression. The project includes data preprocessing, model training, performance evaluation, and an interactive Streamlit dashboard for customer churn analysis and prediction.

## 📌 Project Overview

Customer churn occurs when customers stop using a company's products or services.

The goal of this project is to identify customers who are more likely to leave by analyzing customer information and applying Machine Learning techniques.

The project uses a dataset containing **4,000 customer records** and builds a predictive model to classify customers into:

- **Yes:** Customer is likely to churn.
- **No:** Customer is not predicted to churn.

## 🎯 Project Objectives

- Clean and prepare customer data.
- Handle missing values and categorical variables.
- Perform feature encoding and scaling.
- Train Machine Learning classification models.
- Evaluate model performance using standard metrics.
- Predict customer churn probability.
- Build an interactive dashboard using Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data cleaning and manipulation |
| Scikit-learn | Machine Learning and preprocessing |
| NumPy | Numerical operations |
| Streamlit | Interactive dashboard |
| Joblib | Saving the trained model |

## ⚙️ Machine Learning Workflow

1. **Data Preparation:** Loaded and inspected the customer dataset.
2. **Data Preprocessing:** Handled missing values and prepared numerical and categorical features.
3. **Feature Engineering:** Applied One-Hot Encoding and Standard Scaling.
4. **Train-Test Split:** Divided the data into 80% training and 20% testing sets.
5. **Model Training:** Trained Logistic Regression and Balanced Logistic Regression.
6. **Model Evaluation:** Evaluated accuracy, precision, recall, F1-score, and confusion matrix.
7. **Model Saving:** Saved the trained model and preprocessing pipeline using Joblib.
8. **Dashboard Development:** Built an interactive Streamlit application.

## 📊 Model Performance

The project compares two Logistic Regression models.

| Metric | Original Model | Balanced Model |
|---|---:|---:|
| Accuracy | 78.38% | 67.75% |
| Churn Recall | 14% | 71% |
| Churn F1-Score | 22% | 49% |

### Selected Model: Balanced Logistic Regression

The Balanced Logistic Regression model was selected because identifying customers who may churn is an important project objective.

Although its accuracy is lower, it achieves a higher churn recall of **71%**, identifying 123 out of 173 actual churn customers in the test dataset.

## 📈 Dashboard Features

The interactive dashboard includes:

- **Overview:** Total customers, churned customers, churn rate, and model accuracy.
- **Customer Analytics:** Customer demographics, subscription plans, and contract analysis.
- **Model Performance:** Model comparison, evaluation metrics, and confusion matrix.
- **Churn Prediction:** Enter a new customer profile and generate a churn prediction with probability.
- **Prediction Results:** Explore actual versus predicted customer churn results.

## 📂 Project Files

- `zephyrlink_customers_clean.csv` — Cleaned customer dataset.
- `check_dataset.py` — Data preparation and model training script.
- `customer_churn_model.pkl` — Saved preprocessing pipeline and trained model.
- `customer_churn_predictions.csv` — Predictions for the test dataset.
- `app.py` — Streamlit dashboard application.
- `requirements.txt` — Project dependencies.

## ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the Project Folder

```bash
cd YOUR_PROJECT_FOLDER
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## 📉 Model Evaluation

The balanced model achieved the following results on the 800-record test dataset:

- Accuracy: 67.75%
- Churn Precision: 37%
- Churn Recall: 71%
- Churn F1-Score: 49%

These results show the model's ability to identify potential churn customers, while also highlighting opportunities for further improvement.

## 🌱 Learning Outcomes

Through this project, I gained practical experience in:

- Data cleaning and preprocessing.
- Exploratory data analysis.
- Machine Learning model training.
- Classification model evaluation.
- Handling imbalanced datasets.
- Model deployment using Streamlit.
- Building interactive data applications.

## 👩‍💻 Author

**Armeen**

Aspiring Data Analyst | Data Science & AI Learner

Interested in Python, Machine Learning, Data Analytics, and emerging technologies.

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!

**Thank you for visiting!**
