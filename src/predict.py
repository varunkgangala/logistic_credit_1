import joblib

from data_preprocessing import (
    load_data,
    clean_data
)

model=joblib.load(
    "models/logistic_regression.pkl"
)

df=load_data(
    "data/credit_card_default.csv"
)

df=clean_data(df)

sample=df.drop(
    "default_payment_next_month",
    axis=1
).iloc[[0]]

prediction=model.predict(sample)[0]

probability=model.predict_proba(sample)[0][1]

print("Prediction:",prediction)

print(
    "Default Probability:",
    probability
)