import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from data_preprocessing import (
    load_data,
    clean_data,
    prepare_data
)

df=load_data(
    "data/credit_card_default.csv"
)

df=clean_data(df)

X_train,X_test,y_train,y_test,_=prepare_data(df)

model=joblib.load(
    "models/logistic_regression.pkl"
)

y_pred=model.predict(X_test)

y_prob=model.predict_proba(X_test)[:,1]

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1 Score:",f1_score(y_test,y_pred))
print("ROC AUC:",roc_auc_score(y_test,y_prob))

print(classification_report(y_test,y_pred))

cm=confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("Confusion Matrix")

plt.show()

fpr,tpr,_=roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(6,4))

plt.plot(fpr,tpr)

plt.plot([0,1],[0,1],"--")

plt.title("ROC Curve")

plt.show()