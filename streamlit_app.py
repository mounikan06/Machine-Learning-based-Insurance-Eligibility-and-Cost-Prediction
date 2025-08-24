import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained models and scalers from the single file
try:
    loaded_models = joblib.load('all_models_and_scalers.pkl')
    scaler_clf = loaded_models['scaler_clf']
    scaler_reg = loaded_models['scaler_reg'] # Need scaler_reg for regression prediction
    classifier = loaded_models['best_classifier']
    regressor = loaded_models['best_regressor']
except FileNotFoundError:
    st.error("Models not found. Please run 'app.py' first to train and save the models.")
    st.stop()

st.title("Insurance Eligibility and Cost Predictor")

st.write("Enter the details below to predict insurance eligibility and cost.")

# Input fields for user details
age = st.slider("Age", 18, 100, 30)
sex_option = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", 15.0, 50.0, 25.0)
no_of_dependents = st.slider("Number of Dependents", 0, 5, 0)
smoker_option = st.selectbox("Smoker", ["yes", "no"])
region_option = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])
annual_income = st.number_input("Annual Income", 0, 200000, 50000)
credit_score = st.number_input("Credit Score", 300, 850, 700)
existing_loans = st.selectbox("Existing Loans / EMIs", [0, 1])
insured_years = st.slider("Number of Insured Years", 1, 10, 3)
past_claims = st.slider("Past Claims (0-6)", 0, 6, 0)
employment_type_option = st.selectbox("Employment Type", ["Salaried", "Self-employed", "Unemployed"])
type_of_insurance_option = st.selectbox("Type of Insurance", ["Basic", "Comprehensive", "Critical Illness"])
coverage_requested_option = st.selectbox("Coverage Requested", ["Low", "High"])

# Create a dictionary for the input data
input_data_dict = {
    'age': age,
    'sex': sex_option,
    'bmi': bmi,
    'no_of_dependents': no_of_dependents,
    'smoker': smoker_option,
    'region': region_option,
    'annual_income': annual_income,
    'credit_score': credit_score,
    'existing_loans': existing_loans,
    'insured_years': insured_years,
    'past_claims': past_claims,
    'employment_type': employment_type_option,
    'type_of_insurance': type_of_insurance_option,
    'coverage_requested': coverage_requested_option
}

# Convert to DataFrame
input_df = pd.DataFrame([input_data_dict])

# --- Replicate Preprocessing Steps ---

# Encoding sex
input_df['sex'].replace({'male':0,'female':1}, inplace=True)

# Marital Status (replicate logic from preprocess_data.py)
def get_marital_status(row):
    if row['sex'] == 0 and row['age'] >= 30: # male and age >= 30
        return 'married'
    elif row['sex'] == 1 and row['age'] >= 26: # female and age >= 26
        return 'married'
    else:
        return 'single'
input_df['marital_status'] = input_df.apply(get_marital_status, axis=1)
input_df['marital_status'].replace({'married':0,'single':1}, inplace=True)

# Pre-existing Conditions (replicate logic from preprocess_data.py)
def get_pre_existing_condition(row):
    if row['bmi'] >= 35:
        return 'hypertension'
    elif row['smoker'] == 'yes': # Use encoded smoker value
        return 'respiratory'
    else:
        return 'none'
input_df['pre-existing_conditions'] = input_df.apply(get_pre_existing_condition, axis=1)
input_df['pre-existing_conditions'].replace({'hypertension':0,'respiratory':1,'none':2}, inplace=True)

# Employment Type encoding
input_df['employment_type'].replace({'Salaried':0, 'Self-employed':1, 'Unemployed':2}, inplace=True)

# Type of Insurance encoding
input_df['type_of_insurance'].replace({'Basic':0, 'Comprehensive':1, 'Critical Illness':2}, inplace=True)

# Coverage Requested encoding
input_df['coverage_requested'].replace({'Low':0, 'High':1}, inplace=True)

# Region encoding
input_df['region'].replace({'southeast':0,'southwest':1,'northeast':2,'northwest':3}, inplace=True)

# Smoker encoding (already done above, but ensure consistency if needed)
# input_df['smoker'].replace({'yes':0,'no':1}, inplace=True)

# Ensure all columns are in the correct order and type for the model
# This list must match the features_for_clf from app.py
feature_columns_for_app = ['age', 'sex', 'bmi', 'no_of_dependents', 'smoker', 'region', 'marital_status', 'pre-existing_conditions', 'annual_income', 'employment_type', 'credit_score', 'existing_loans', 'type_of_insurance', 'insured_years', 'coverage_requested', 'past_claims']

# Reorder columns to match training data
input_df = input_df[feature_columns_for_app]

# Numerical features for scaling (matching app.py)
numerical_features_clf = ['age', 'bmi', 'credit_score', 'past_claims', 'insured_years']
numerical_features_reg = ['age', 'bmi', 'annual_income', 'credit_score', 'past_claims', 'insured_years']

if st.button("Predict"):
    # --- Prepare input for Classification (Eligible) ---
    # Select features relevant for classification
    # feature_columns_for_app is defined above and excludes annual_income
    input_df_clf_processed = input_df.copy() # Create a copy to avoid SettingWithCopyWarning
    input_df_clf_processed.loc[:, numerical_features_clf] = scaler_clf.transform(input_df_clf_processed[numerical_features_clf])

    # Predict eligibility
    eligible_prediction = classifier.predict(input_df_clf_processed)[0]
    eligible_proba = classifier.predict_proba(input_df_clf_processed)[0][1]

    st.subheader("Eligibility Prediction:")
    if eligible_prediction == 1:
        st.success(f"Eligible (Probability: {eligible_proba:.2f})")
        # If eligible, predict charges
        st.subheader("Insurance Cost Prediction:")

        # --- Prepare input for Regression (Charges) ---
        # Recreate input_df for regression to ensure all features are present and correctly ordered/scaled
        # This is necessary because features_for_reg includes annual_income, which was excluded from input_df for clf
        # Re-apply all preprocessing steps to the raw input data for regression
        input_data_reg_dict = {
            'age': age,
            'sex': sex_option,
            'bmi': bmi,
            'no_of_dependents': no_of_dependents,
            'smoker': smoker_option,
            'region': region_option,
            'annual_income': annual_income,
            'credit_score': credit_score,
            'existing_loans': existing_loans,
            'insured_years': insured_years,
            'past_claims': past_claims,
            'employment_type': employment_type_option,
            'type_of_insurance': type_of_insurance_option,
            'coverage_requested': coverage_requested_option
        }
        input_df_reg_raw = pd.DataFrame([input_data_reg_dict])

        # Apply encoding steps as in preprocess_data.py and app.py
        input_df_reg_raw['sex'].replace({'male':0,'female':1}, inplace=True)
        input_df_reg_raw['marital_status'] = input_df_reg_raw.apply(get_marital_status, axis=1)
        input_df_reg_raw['marital_status'].replace({'married':0,'single':1}, inplace=True)
        input_df_reg_raw['pre-existing_conditions'] = input_df_reg_raw.apply(get_pre_existing_condition, axis=1)
        input_df_reg_raw['pre-existing_conditions'].replace({'hypertension':0,'respiratory':1,'none':2}, inplace=True)
        input_df_reg_raw['employment_type'].replace({'Salaried':0, 'Self-employed':1, 'Unemployed':2}, inplace=True)
        input_df_reg_raw['type_of_insurance'].replace({'Basic':0, 'Comprehensive':1, 'Critical Illness':2}, inplace=True)
        input_df_reg_raw['coverage_requested'].replace({'Low':0, 'High':1}, inplace=True)
        input_df_reg_raw['region'].replace({'southeast':0,'southwest':1,'northeast':2,'northwest':3}, inplace=True)
        input_df_reg_raw['smoker'].replace({'yes':0,'no':1}, inplace=True) # Ensure smoker is encoded for get_pre_existing_condition

        # Define features for regression (matching app.py's features_for_reg)
        # This list must be consistent with app.py's features_for_reg
        feature_columns_for_reg_app = [
            'age', 'sex', 'bmi', 'no_of_dependents', 'smoker', 'region',
            'marital_status', 'pre-existing_conditions', 'annual_income',
            'employment_type', 'credit_score', 'existing_loans',
            'type_of_insurance', 'insured_years', 'coverage_requested', 'past_claims'
        ]
        input_df_reg = input_df_reg_raw[feature_columns_for_reg_app]

        # Scale numerical features for regression prediction
        input_df_reg.loc[:, numerical_features_reg] = scaler_reg.transform(input_df_reg[numerical_features_reg])

        insurance_cost_prediction = regressor.predict(input_df_reg)[0]
        st.write(f"Predicted Insurance Cost: USD {insurance_cost_prediction:.2f}")
    else:
        st.error(f"Not Eligible (Probability: {eligible_proba:.2f})")
