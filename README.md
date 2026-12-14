# Customer Churn Prediction Using Artificial Neural Network (ANN)

<p align="center">
  <strong>An end-to-end Deep Learning project to predict whether a bank customer is likely to leave the bank.</strong>
</p>

<p align="center">
  <a href="https://customer-churn-using-ann.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Try%20the%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo">
  </a>
  <a href="https://github.com/sankalpagtm/Customer-Churn-Prediction-ANN">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repository">
  </a>
</p>

---

## Overview

Customer churn refers to the situation in which customers stop using a company's products or services. Predicting customer churn helps businesses identify customers who may leave and take proactive steps to retain them.

This project uses an **Artificial Neural Network (ANN)** built with TensorFlow and Keras to predict whether a bank customer is likely to leave the bank based on their account information and activity.

The trained model is integrated into a Streamlit web application, allowing users to enter customer details and receive a churn prediction with its probability.

## Live Demo

**Try the deployed application here:**

### [Customer Churn Prediction – Streamlit App](https://customer-churn-using-ann.streamlit.app/)

Enter customer information and get an instant prediction.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Data preprocessing and feature scaling |
| TensorFlow & Keras | Artificial Neural Network |
| Joblib | Saving and loading preprocessing objects |
| Streamlit | Web application and deployment |

## Project Workflow

1. Data loading and exploration
2. Data cleaning and preprocessing
3. Categorical feature encoding
4. Train-test splitting
5. Feature scaling using StandardScaler
6. ANN model development using Keras
7. Model training and evaluation
8. Saving the trained model and preprocessing objects
9. Building an interactive Streamlit application
10. Deployment using Streamlit Community Cloud

## Dataset & Preprocessing

The project uses the `Churn_Modelling.csv` dataset.

### Preprocessing steps

- Removed unnecessary columns: `RowNumber`, `CustomerId`, and `Surname`.
- Removed `Age` and `Tenure` from the feature set used for training.
- Converted categorical variables (`Geography` and `Gender`) into numerical features using one-hot encoding.
- Separated the independent features (X) and target variable (y).
- Split the dataset into training and testing sets using an 80:20 ratio.
- Applied `StandardScaler` to scale the input features.

### Features used by the model

The model takes **11 input features**:

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Balance | Account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated customer salary |
| Geography_France | Whether the customer is from France |
| Geography_Germany | Whether the customer is from Germany |
| Geography_Spain | Whether the customer is from Spain |
| Gender_Female | Whether the customer is female |
| Gender_Male | Whether the customer is male |

**Target variable:** `Exited`

- `0` – Customer stays
- `1` – Customer leaves

## Artificial Neural Network Architecture

The prediction model was developed using TensorFlow/Keras.

The network consists of:

- **Input:** 11 features
- **Hidden Layer 1:** 11 neurons with ReLU activation
- **Hidden Layer 2:** 11 neurons with ReLU activation
- **Output Layer:** 1 neuron with Sigmoid activation

The sigmoid activation function produces a probability between 0 and 1, which is used to predict the likelihood of customer churn.

## Model Performance

The model achieved approximately **82.5% accuracy** on the test dataset.

The prediction application uses a 0.5 probability threshold:

- Probability ≥ 0.5 → Likely to leave
- Probability < 0.5 → Likely to stay

## Streamlit Application

The trained ANN is integrated into an interactive Streamlit dashboard.

Users can:

- Enter customer account information.
- Select geographical location and gender.
- Specify the number of products and account activity.
- Submit customer details for prediction.
- View the predicted churn probability and result.

## Project Structure

```text
Customer-Churn-Prediction-ANN/
│
├── app.py
├── customerchurn.ipynb
├── Churn_Modelling.csv
│
├── churn_model.keras
├── scaler.pkl
├── feature_columns.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

Follow these steps to run the project on your local machine.

### 1. Clone the repository

```bash
git clone https://github.com/sankalpagtm/Customer-Churn-Prediction-ANN.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Prediction-ANN
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Saved Model Files

The project includes three important saved artifacts:

| File | Purpose |
|---|---|
| `churn_model.keras` | Trained Artificial Neural Network |
| `scaler.pkl` | Fitted StandardScaler used during training |
| `feature_columns.pkl` | Original feature names and order used by the model |

These files ensure that new customer data is preprocessed consistently with the training data before making predictions.

## Future Improvements

- Experiment with different ANN architectures and hyperparameters.
- Improve model performance through hyperparameter tuning.
- Add more evaluation metrics such as precision, recall, F1-score, and ROC-AUC.
- Explore feature importance and model explainability.
- Improve the dashboard with additional visualizations.

## Application Screenshots

### Customer Input Interface

![Customer Input Interface](screenshots/ss1.png)

### Prediction Result

![Churn Prediction Result](screenshots/ss2.png)

## Author

**Sankalpa Gautam**

Computer Engineering Student | Aspiring AI/ML Engineer

- GitHub: [@sankalpagtm](https://github.com/sankalpagtm)
- Project Repository: [Customer Churn Prediction Using ANN](https://github.com/sankalpagtm/Customer-Churn-Prediction-ANN)
- Live Application: [Try the Streamlit App](https://customer-churn-using-ann.streamlit.app/)

---

<p align="center">
  If you find this project interesting, consider giving the repository a ⭐.
</p>