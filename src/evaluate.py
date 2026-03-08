from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np


import matplotlib.pyplot as plt


def plot_feature_importance(model, X):

    importance = model.feature_importances_
    features = X.columns

    plt.figure(figsize=(10,6))

    plt.barh(features, importance)

    plt.title("Feature Importance")

    plt.show()


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\nModel Evaluation Results")

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    plot_feature_importance(model, X_test)