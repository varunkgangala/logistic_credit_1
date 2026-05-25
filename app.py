import streamlit as st
import pandas as pd
import joblib

from src.data_preprocessing import (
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

st.title(
    "Credit Card Default Prediction"
)

row=st.slider(
    "Select Customer Row",
    0,
    len(df)-1,
    0
)

sample=df.drop(
    "default_payment_next_month",
    axis=1
).iloc[[row]]

if st.button("Predict"):

    prediction=model.predict(sample)[0]

    probability=model.predict_proba(sample)[0][1]

    st.write(
        "Prediction:",
        prediction
    )

    st.write(
        "Default Probability:",
        round(probability,4)
    )