# app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# 1. Page Configuration
st.set_page_config(page_title="Credit Risk Analyzer", layout="centered")
st.title(" Credit Risk & Default Predictor")
st.write("Input applicant profiles below to evaluate loan default probability using our production Gradient Boosting model.")

# 2. Load the trained Scaler and Model safely
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/m4_gradient_boosting.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error("❌ Could not load model artifacts. Ensure 'models/m4_gradient_boosting.pkl' and 'models/scaler.pkl' exist.")
    st.stop()

# 3. Create User Inputs Layout
st.header("👤 Applicant Profile Details")

col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input("Applicant Age", min_value=18, max_value=100, value=28)
    person_income = st.number_input("Annual Income ($)", min_value=1000, max_value=1000000, value=55000, step=500)
    person_emp_length = st.number_input("Employment Length (Years)", min_value=0.0, max_value=60.0, value=4.0, step=0.5)
    cb_person_default_on_file = st.selectbox("Historical Default on Record?", ["No", "Yes"])

with col2:
    loan_amnt = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=100000, value=10000, step=500)
    loan_int_rate = st.number_input("Loan Interest Rate (%)", min_value=1.0, max_value=35.0, value=11.0, step=0.1)
    person_home_ownership = st.selectbox("Home Ownership Status", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    loan_intent = st.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    loan_grade = st.selectbox("Assigned Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])

# 4. Trigger Analysis on Button Click
if st.button("📊 Evaluate Default Risk", type="primary"):
    
    # Calculate our engineered feature dynamically
    debt_to_income = loan_amnt / person_income
    
    # Map binary input
    default_map = 1 if cb_person_default_on_file == "Yes" else 0
    
    # Base schema matching original features list exactly
    data_dict = {
        'person_age': person_age,
        'person_income': person_income,
        'person_emp_length': person_emp_length,
        'loan_amnt': loan_amnt,
        'loan_int_rate': loan_int_rate,
        'loan_percent_income': loan_amnt / person_income, # raw feature in set
        'cb_person_default_on_file': default_map,
        'cb_person_cred_hist_length': 4, # baseline context proxy default
        'Debt_to_Income_Ratio': debt_to_income
    }
    
    # Reconstruct One-Hot Columns explicitly
    home_opts = ['MORTGAGE', 'OTHER', 'OWN', 'RENT']
    for opt in home_opts:
        data_dict[f'person_home_ownership_{opt}'] = 1 if person_home_ownership == opt else 0
        
    intent_opts = ['DEBTCONSOLIDATION', 'EDUCATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'PERSONAL', 'VENTURE']
    for opt in intent_opts:
        data_dict[f'loan_intent_{opt}'] = 1 if loan_intent == opt else 0
        
    grade_opts = ['B', 'C', 'D', 'E', 'F', 'G']
    for opt in grade_opts:
        data_dict[f'loan_grade_{opt}'] = 1 if loan_grade == opt else 0

    # Convert dictionary to DataFrame
    input_df = pd.DataFrame([data_dict])
    
    # Ensure the columns are in the exact structural order the scaler expects
    scaler_feature_names = scaler.feature_names_in_
    input_df = input_df[scaler_feature_names]
    
    # Apply Feature Scaling
    input_scaled = scaler.transform(input_df)
    
    # Predict Probability and Class
    risk_probability = model.predict_proba(input_scaled)[0][1]
    risk_prediction = model.predict(input_scaled)[0]
    
    # Display Results beautifully
    st.markdown("---")
    st.subheader("🎯 Risk Assessment Summary")
    
    # Style text dynamically based on classification outcome
    if risk_prediction == 1:
        st.error(f"🚨 **LOAN REJECTED:** High Default Risk Profile (Probability: {risk_probability:.2%})")
    else:
        st.success(f"✅ **LOAN APPROVED:** Safe Borrower Profile (Probability: {risk_probability:.2%})")