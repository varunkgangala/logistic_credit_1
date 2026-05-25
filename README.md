````markdown
# Credit Card Default Prediction

A Machine Learning project that predicts whether a customer will default on their next credit card payment using Logistic Regression.

## Dataset

- Credit Card Default Dataset
- Target Variable: `default_payment_next_month`
  - `0` → No Default
  - `1` → Default

## Features

- Data Preprocessing
- Missing Value Handling
- Categorical Encoding
- Feature Scaling
- Exploratory Data Analysis (EDA)
- Logistic Regression Model
- Model Evaluation
- Customer Default Prediction
- Streamlit Web Application

## Project Structure

```text
Credit_Card_Default_Prediction/
│
├── data/
│   └── credit_card_default.csv
│
├── models/
│   └── logistic_regression.pkl
│
├── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
git clone <repository-url>

cd Credit_Card_Default_Prediction

pip install -r requirements.txt
```

## Run the Project

### Train Model

```bash
python src/train_model.py
```

### Exploratory Data Analysis

```bash
python src/eda.py
```

### Evaluate Model

```bash
python src/evaluate_model.py
```

### Make Predictions

```bash
python src/predict.py
```

### Launch Streamlit App

```bash
streamlit run app.py
```

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- ROC Curve

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn
- Streamlit

## Author

Varun Kumar
````
