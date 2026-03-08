import joblib
import pandas as pd

# Load model
model = joblib.load("models/salary_model.pkl")

# Example input
sample = pd.DataFrame({
    "remote_ratio":[100],
    "is_remote":[1],
    "same_country":[1],
    "employment_type_FT":[1],
    "employment_type_PT":[0],
    "company_size_M":[1],
    "company_size_L":[0],
    "job_category_Data Engineer":[0],
    "job_category_Data Scientist":[1],
    "experience_level_MI":[0],
    "experience_level_SE":[1]
})

prediction = model.predict(sample)

print("Predicted Salary (USD):", prediction[0])