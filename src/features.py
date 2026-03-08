import pandas as pd


def feature_engineering(df):

    df = df.copy()

    # Remote job indicator
    df["is_remote"] = df["remote_ratio"].apply(lambda x: 1 if x == 100 else 0)

    # Same country feature
    df["same_country"] = (
        df["employee_residence"] == df["company_location"]
    ).astype(int)

    # Simplify job titles
    def categorize_job(title):

        if "Data Scientist" in title:
            return "Data Scientist"

        elif "Data Engineer" in title:
            return "Data Engineer"

        else:
            return "Other"

    df["job_category"] = df["job_title"].apply(categorize_job)

    # Drop unused columns
    df.drop(
        [
            "job_title",
            "employee_residence",
            "company_location"
        ],
        axis=1,
        inplace=True
    )

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=[
            "employment_type",
            "company_size",
            "job_category",
            "experience_level"
        ],
        drop_first=True
    )

    return df