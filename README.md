# 💰 Data Science Salary Prediction

A Machine Learning project that predicts **data science job salaries** based on job characteristics such as experience level, employment type, company size, remote work ratio, and job category.

This project demonstrates a complete **end-to-end ML workflow**, including data analysis, feature engineering, model training, evaluation, and a web application for salary prediction.

---

# 🚀 Features

* Exploratory Data Analysis (EDA)
* Data preprocessing and feature engineering
* Machine Learning model training
* Model evaluation with metrics
* Feature importance visualization
* Web interface for predictions using Streamlit

---

# 📊 Dataset

The dataset contains information about **data science job salaries worldwide**, including:

* Work year
* Experience level
* Employment type
* Job title
* Salary (USD)
* Remote ratio
* Company size
* Employee residence
* Company location

---

# 🧠 Machine Learning Workflow

1. Data loading and exploration
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature engineering
5. Model training using Random Forest Regressor
6. Model evaluation using MAE, RMSE, and R² score
7. Saving the trained model
8. Deploying a prediction interface with Streamlit

---

# 📁 Project Structure

salary_prediction/

data/
    salaries.csv

models/
    salary_model.pkl

src/
    eda.py
    preprocessing.py
    features.py
    train.py
    evaluate.py

main.py
predict.py
app.py
requirements.txt

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/salary_prediction.git
cd salary_prediction
```

Create and activate environment:

```bash
conda create -n salary_prediction python=3.11
conda activate salary_prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Train the model:

```bash
python main.py
```

Run the prediction web app:

```bash
streamlit run app.py
```

The app will open in your browser.

---

# 📈 Model Evaluation Metrics

The model performance is evaluated using:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

---

# 💻 Web Application

The Streamlit interface allows users to:

* Select job characteristics
* Predict salary instantly
* View results in a user-friendly interface

---

# 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Streamlit
* Joblib

---

# 📌 Future Improvements

* Hyperparameter tuning
* Additional models (XGBoost, Gradient Boosting)
* Improved feature engineering
* Model deployment to cloud platforms

---

# 👩‍💻 Author

Developed as part of a Machine Learning portfolio project.
