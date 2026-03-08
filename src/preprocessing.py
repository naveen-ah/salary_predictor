import pandas as pd


def preprocess_data(df):

    df = df.copy()

    # Select useful columns
    df = df[
        [
            "experience_level",
            "employment_type",
            "job_title",
            "salary_in_usd",
            "remote_ratio",
            "company_size",
            "employee_residence",
            "company_location"
        ]
    ]

    return df