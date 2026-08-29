import streamlit as st
import requests
import pandas as pd

# Define API URL (FastAPI backend)
API_URL = "http://127.0.0.1:8000/predict"
LOGS_URL = "http://127.0.0.1:8000/logs"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🔮", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Predict whether a customer is likely to churn using our trained Random Forest model.")

st.sidebar.header("Customer Input Features")

# Form inputs for prediction
def user_input_features():
    tenure = st.sidebar.number_input("Tenure (Months)", min_value=0, max_value=120, value=12)
    monthly_charges = st.sidebar.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0)
    total_charges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0)
    contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    
    data = {
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract": contract,
        "paperless_billing": paperless_billing
    }
    return data

input_data = user_input_features()

st.subheader("Selected Customer Parameters")
st.write(pd.DataFrame([input_data]))

if st.button("Predict Churn"):
    try:
        response = requests.post(API_URL, json=input_data)
        if response.status_code == 200:
            result = response.json()
            churn_prediction = result.get("churn_prediction")
            probability = result.get("churn_probability")
            
            if churn_prediction == 1:
                st.error(f"⚠️ High Risk of Churn! (Probability: {probability:.2%})")
            else:
                st.success(f"✅ Customer Retained! (Churn Probability: {probability:.2%})")
        else:
            st.error(f"Error from API: {response.status_code}")
    except Exception as e:
        st.error(f"Could not connect to FastAPI server. Make sure main.py is running! Error: {e}")

st.divider()
st.subheader("📜 Recent Database Logs")
if st.button("Refresh Logs"):
    try:
        logs_response = requests.get(LOGS_URL)
        if logs_response.status_code == 200:
            logs_data = logs_response.json()
            st.dataframe(pd.DataFrame(logs_data))
        else:
            st.error("Failed to fetch logs.")
    except Exception as e:
        st.warning("Start the FastAPI server to view database logs.")