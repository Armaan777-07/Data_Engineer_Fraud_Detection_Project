import joblib
from utils import preprocess_input

# Load model & columns
model = joblib.load("models/fraud_model.pkl")
columns = joblib.load("models/columns.pkl")

# Sample transaction input
sample_data = {
    "Time": 1600,
    "Amount": 9000,
    "Transaction_Type": "Transfer",
    "Location": "Unknown",
    "Account_Age_Days": 10,
    "Num_Transactions_24h": 20,
    "Is_International": 1,
    "Device_Trusted": 0
}

# Preprocess
processed_data = preprocess_input(sample_data, columns)

# Predict fraud
prediction = model.predict(processed_data)[0]

# Detect fraud type (RULE-BASED)
def detect_fraud_type(data):
    if data["Is_International"] == 1 and data["Device_Trusted"] == 0:
        return "🌍 International Fraud"

    elif data["Amount"] > 10000:
        return "⚡ High-Value Fraud"

    elif data["Num_Transactions_24h"] > 15:
        return "🤖 Suspicious Activity"

    elif data["Device_Trusted"] == 0:
        return "💳 Card Theft"

    else:
        return "⚠️ Unknown Fraud"

# Output
if prediction == 1:
    fraud_type = detect_fraud_type(sample_data)
    print(f"\n🚨 Fraud Detected! Type: {fraud_type}")
else:
    print("\n✅ Legit Transaction")