# ChurnSense — Customer Churn Prediction using ANN

ChurnSense is an interactive customer churn prediction application built with **TensorFlow/Keras** and **Streamlit**. It uses a trained Artificial Neural Network (ANN) to estimate the probability that a bank customer will leave.

## Live Demo

Add your deployed Streamlit app URL here after deployment.

## Features

- Enter customer account and financial details through an interactive form.
- Encode geography and gender inputs into the model's expected features.
- Apply the same fitted `StandardScaler` used during model training.
- Generate a churn probability using the saved ANN model.
- Display a simple prediction result and the prepared model input features.

## Tech Stack

- Python
- TensorFlow / Keras
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit

## Project Structure

```text
Customer-Churn-Prediction/
├── app.py
├── churn_model.keras
├── scaler.pkl
├── feature_columns.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

You can also include your training notebook and dataset if you want the repository to document the experimentation process. Do not commit private or sensitive data.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

### 2. (Recommended) Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

## Model and Preprocessing

The application loads three artifacts created during model development:

- `churn_model.keras` — trained Keras ANN.
- `scaler.pkl` — fitted feature scaler.
- `feature_columns.pkl` — feature names and their training order.

The app uses the saved feature order and fitted scaler to prepare new customer input. It does not retrain the model when the application starts.

**Important:** Keep these three files in the same directory as `app.py`. The app's inputs must match the features used to train the saved model.

## Notes

- The app uses a default classification threshold of 0.50.
- The displayed probability is a model estimate, not a guarantee that a customer will leave.
- This project is for educational and demonstration purposes.

## Author

Add your name and GitHub profile link here.
