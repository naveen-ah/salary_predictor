import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/salary_model.pkl")

st.title("💰 Data Science Salary Predictor")

st.write("Enter job details to predict salary")

# ---------------------
# User Inputs
# ---------------------

remote_ratio = st.slider("Remote Ratio", 0, 100, 100)

experience = st.selectbox(
    "Experience Level",
    ["MI", "SE"]
)

job_category = st.selectbox(
    "Job Category",
    ["Data Scientist", "Data Engineer", "Other"]
)

company_size = st.selectbox(
    "Company Size",
    ["M", "L"]
)

employment_type = st.selectbox(
    "Employment Type",
    ["FT", "PT"]
)

# ---------------------
# Feature Encoding
# ---------------------

data = {
    "remote_ratio":[remote_ratio],
    "is_remote":[1 if remote_ratio == 100 else 0],
    "same_country":[1],
    "employment_type_FT":[1 if employment_type=="FT" else 0],
    "employment_type_PT":[1 if employment_type=="PT" else 0],
    "company_size_M":[1 if company_size=="M" else 0],
    "company_size_L":[1 if company_size=="L" else 0],
    "job_category_Data Engineer":[1 if job_category=="Data Engineer" else 0],
    "job_category_Data Scientist":[1 if job_category=="Data Scientist" else 0],
    "experience_level_MI":[1 if experience=="MI" else 0],
    "experience_level_SE":[1 if experience=="SE" else 0],
}

df = pd.DataFrame(data)

# ---------------------
# Prediction
# ---------------------

if st.button("Predict Salary"):

    prediction = model.predict(df)[0]

    st.success(f"Predicted Salary: ${int(prediction):,}")