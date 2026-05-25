import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("data/credit_card_default.csv")

if "Unnamed: 0" in df.columns:
    df=df.drop("Unnamed: 0",axis=1)

plt.figure(figsize=(6,4))
sns.countplot(
    x="default_payment_next_month",
    data=df
)
plt.title("Target Distribution")
plt.show()

for col in df.select_dtypes(include=["int64","float64"]).columns[:6]:

    plt.figure(figsize=(6,4))

    sns.histplot(
        df[col],
        kde=True
    )

    plt.title(col)

    plt.show()

plt.figure(figsize=(12,8))

sns.heatmap(
    df.select_dtypes(
        include=["int64","float64"]
    ).corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()