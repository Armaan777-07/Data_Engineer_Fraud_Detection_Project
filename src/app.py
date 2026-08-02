import streamlit as st
import joblib
from utils import preprocess_input

# Load model
model = joblib.load("models/fraud_model.pkl")
columns = joblib.load("models/columns.pkl")

st.title("💳 Fraud Detection System")

st.write("Enter transaction details:")

# Inputs
time = st.number_input("Time", 0)
amount = st.number_input("Amount", 0.0)
account_age = st.number_input("Account Age (Days)", 0)
num_txn = st.number_input("Transactions in 24h", 0)

is_international = st.selectbox("International Transaction", [0, 1])
device_trusted = st.selectbox("Trusted Device", [0, 1])

transaction_type = st.selectbox("Transaction Type", ["Payment", "Transfer", "Withdrawal"])
location = st.selectbox("Location", ["Bangalore", "Mumbai", "Delhi", "Unknown"])

# Predict button
if st.button("Predict Fraud"):
    
    data = {
        "Time": time,
        "Amount": amount,
        "Account_Age_Days": account_age,
        "Num_Transactions_24h": num_txn,
        "Is_International": is_international,
        "Device_Trusted": device_trusted,
        "Transaction_Type": transaction_type,
        "Location": location
    }

    processed = preprocess_input(data, columns)
    prediction = model.predict(processed)[0]

    if prediction == 1:
        st.error("🚨 FRAUD DETECTED!")
    else:
        st.success("✅ LEGIT TRANSACTION")