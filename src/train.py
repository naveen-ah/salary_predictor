from sklearn.ensemble import RandomForestRegressor
import joblib
import os


def train_model(X_train, y_train):

    print("\nTraining Random Forest model...")

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Model training completed.")

    # Create models folder if not exists
    os.makedirs("models", exist_ok=True)

    # Save model
    joblib.dump(model, "models/salary_model.pkl")

    print("Model saved to models/salary_model.pkl")

    return model