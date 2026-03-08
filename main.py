import pandas as pd
from sklearn.model_selection import train_test_split

from src.eda import salary_by_job, salary_by_experience
from src.preprocessing import preprocess_data
from src.features import feature_engineering
from src.train import train_model
from src.evaluate import evaluate_model


def main():

    print("Loading dataset...\n")

    # Load dataset
    raw_df = pd.read_csv("data/salaries.csv")

    print("Dataset shape:", raw_df.shape)
    print("\nColumns:")
    print(raw_df.columns)

    print("\nFirst 5 rows:")
    print(raw_df.head())

    # ---------------------
    # EDA
    # ---------------------

    print("\nRunning EDA...")
    salary_by_job(raw_df)
    salary_by_experience(raw_df)

    # ---------------------
    # Preprocessing
    # ---------------------

    print("\nRunning preprocessing...")
    df = preprocess_data(raw_df)

    # ---------------------
    # Feature Engineering
    # ---------------------

    print("\nRunning feature engineering...")
    df = feature_engineering(df)

    # ---------------------
    # Prepare data
    # ---------------------

    X = df.drop("salary_in_usd", axis=1)
    y = df["salary_in_usd"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nTraining samples:", X_train.shape)
    print("Testing samples:", X_test.shape)

    # ---------------------
    # Train Model
    # ---------------------

    model = train_model(X_train, y_train)

    # ---------------------
    # Evaluate Model
    # ---------------------

    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()