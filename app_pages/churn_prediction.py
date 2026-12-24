"""New-customer churn prediction page."""

import numpy as np
import streamlit as st

from utils.data import clean_category_values, load_customer_data, predict_customer
from utils.ui import format_inr, render_page_header


customers = load_customer_data()
render_page_header(
    "Churn intelligence / decision support",
    "Churn prediction",
    "Enter a customer profile and score churn risk with the saved balanced Logistic Regression model.",
    ":material/psychology:",
)

st.info(
    "All fields are passed through the saved preprocessor before inference. Unknown category values are handled safely by the model's one-hot encoder; blank numeric fields are imputed by the saved pipeline.",
    icon=":material/shield:",
)

city_options = clean_category_values(customers, "City")
state_options = clean_category_values(customers, "State")
gender_options = clean_category_values(customers, "Gender")
age_options = clean_category_values(customers, "AgeBand")
plan_options = clean_category_values(customers, "Plan")
contract_options = clean_category_values(customers, "ContractType")
payment_options = clean_category_values(customers, "PaymentMethod")
paperless_options = clean_category_values(customers, "PaperlessBilling")
streaming_options = clean_category_values(customers, "StreamingAddOn")

with st.form("churn_prediction_form", border=True):
    st.subheader("Customer profile")
    profile_columns = st.columns(4)
    with profile_columns[0]:
        city = st.selectbox("City", city_options, index=city_options.index("Bengaluru") if "Bengaluru" in city_options else 0)
        state = st.selectbox("State", state_options, index=state_options.index("Karnataka") if "Karnataka" in state_options else 0)
        gender = st.selectbox("Gender", gender_options, index=gender_options.index("Male") if "Male" in gender_options else 0)
        age_band = st.selectbox("Age band", age_options, index=age_options.index("25-34") if "25-34" in age_options else 0)
    with profile_columns[1]:
        plan = st.selectbox("Plan", plan_options, index=plan_options.index("Standard 100") if "Standard 100" in plan_options else 0)
        contract_type = st.selectbox("Contract type", contract_options, index=contract_options.index("Month-to-month") if "Month-to-month" in contract_options else 0)
        payment_method = st.selectbox("Payment method", payment_options, index=payment_options.index("UPI AutoPay") if "UPI AutoPay" in payment_options else 0)
        paperless_billing = st.selectbox("Paperless billing", paperless_options, index=paperless_options.index("Yes") if "Yes" in paperless_options else 0)
    with profile_columns[2]:
        monthly_charge = st.number_input("Monthly charge (INR)", min_value=0.0, max_value=100000.0, value=699.0, step=1.0)
        total_charges_missing = st.checkbox("Total charges unavailable", value=False)
        total_charges = st.number_input("Total charges (INR)", min_value=0.0, max_value=10000000.0, value=12000.0, step=10.0, disabled=total_charges_missing)
        tenure_months = st.number_input("Tenure (months)", min_value=0, max_value=240, value=12, step=1)
    with profile_columns[3]:
        support_tickets = st.number_input("Support tickets · last 90d", min_value=0, max_value=100, value=1, step=1)
        avg_data = st.number_input("Average monthly data (GB)", min_value=0.0, max_value=10000.0, value=180.0, step=0.1)
        streaming_add_on = st.selectbox("Streaming add-on", streaming_options, index=streaming_options.index("No") if "No" in streaming_options else 0)
        st.caption("Required model inputs are validated before scoring.")

    submitted = st.form_submit_button("Score churn risk", type="primary", icon=":material/bolt:", width="stretch")

if submitted:
    values = {
        "City": city,
        "State": state,
        "Gender": gender,
        "AgeBand": age_band,
        "Plan": plan,
        "ContractType": contract_type,
        "PaymentMethod": payment_method,
        "PaperlessBilling": paperless_billing,
        "MonthlyChargeINR": monthly_charge,
        "TotalChargesINR": np.nan if total_charges_missing else total_charges,
        "TenureMonths": tenure_months,
        "SupportTickets90d": support_tickets,
        "AvgMonthlyDataGB": avg_data,
        "StreamingAddOn": streaming_add_on,
    }

    try:
        result = predict_customer(values)
        st.session_state["latest_prediction"] = result
        st.session_state["latest_prediction_input"] = values
    except (ValueError, TypeError, KeyError) as error:
        st.error(f"The customer profile could not be scored: {error}", icon=":material/error:")

if "latest_prediction" in st.session_state:
    result = st.session_state["latest_prediction"]
    prediction = result["prediction"]
    probability = result["probability_yes"]
    st.divider()
    st.subheader("Latest model decision")
    result_columns = st.columns([1, 1, 1.4])
    with result_columns[0]:
        with st.container(border=True):
            st.caption("Prediction")
            if prediction == "Yes":
                st.metric("Churn risk", "YES", delta="Review recommended", delta_color="inverse")
            else:
                st.metric("Churn risk", "NO", delta="No immediate churn signal", delta_color="normal")
    with result_columns[1]:
        with st.container(border=True):
            st.caption("Probability of churn")
            st.metric("Churn probability", f"{probability:.1%}")
    with result_columns[2]:
        with st.container(border=True):
            st.caption("Interpretation")
            if probability >= 0.5:
                st.warning("The saved model assigns this profile a higher probability of churn. Consider a retention outreach review.", icon=":material/priority_high:")
            else:
                st.success("The saved model assigns this profile a lower probability of churn.", icon=":material/check_circle:")
            st.progress(probability, text=f"Yes probability · {probability:.1%}")

    input_values = st.session_state.get("latest_prediction_input", {})
    st.caption(
        f"Scored profile: {input_values.get('Plan', '—')} · {input_values.get('ContractType', '—')} · "
        f"{format_inr(float(input_values.get('MonthlyChargeINR', 0)))} monthly charge · "
        "Prediction is generated live from the saved model artifact."
    )
