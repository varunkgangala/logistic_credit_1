import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):

    if "Unnamed: 0" in df.columns:
        df=df.drop("Unnamed: 0",axis=1)

    if "ID" in df.columns:
        df=df.drop("ID",axis=1)

    df=df.drop_duplicates()

    return df


def prepare_data(df):

    X=df.drop("default_payment_next_month",axis=1)

    y=df["default_payment_next_month"]

    categorical_cols=X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_cols=X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    numeric_pipeline=Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline=Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor=ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            numerical_cols
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_cols
        )
    ])

    return X_train,X_test,y_train,y_test,preprocessor