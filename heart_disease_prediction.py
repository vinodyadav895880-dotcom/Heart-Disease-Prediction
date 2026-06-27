import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE

# Load Dataset
df = pd.read_csv("data/heart.csv")

print("Dataset Loaded Successfully")
print(df.head())

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SMOTE
smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(
    X_train,
    y_train
)

models = {

    "Logistic Regression":
        LogisticRegression(),

    "Random Forest":
        RandomForestClassifier(),

    "SVM":
        SVC(probability=True)
}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    prob = model.predict_proba(X_test)[:,1]

    print("\n====================")
    print(name)

    print("Accuracy:",
          accuracy_score(y_test, pred))

    print("Precision:",
          precision_score(y_test, pred))

    print("Recall:",
          recall_score(y_test, pred))

    print("F1 Score:",
          f1_score(y_test, pred))

    print("ROC AUC:",
          roc_auc_score(y_test, prob))