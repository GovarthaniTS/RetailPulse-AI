import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from preprocessing import preprocess
from rfm_model import build_rfm


# ==========================
# LOAD DATA
# ==========================

df = preprocess("../data/raw/online_retail.xlsx")

# ==========================
# CREATE RFM
# ==========================

rfm = build_rfm(df)

# Additional Feature
rfm["AvgOrderValue"] = (
    rfm["Monetary"] / rfm["Frequency"]
)

# ==========================
# CREATE CHURN LABEL
# ==========================

rfm["Churn"] = (
    (rfm["Recency"] > 120)
    &
    (rfm["Frequency"] < 20)
).astype(int)

print(rfm.head())

# ==========================
# FEATURES & TARGET
# ==========================

X = rfm[
    [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue"
    ]
]

y = rfm["Churn"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# RANDOM FOREST MODEL
# ==========================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# EVALUATION
# ==========================

predictions = model.predict(X_test)

print("\nModel Evaluation")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

print(
    "Precision:",
    precision_score(y_test, predictions)
)

print(
    "Recall:",
    recall_score(y_test, predictions)
)

print(
    "F1 Score:",
    f1_score(y_test, predictions)
)

print(
    "\nClassification Report:\n",
    classification_report(
        y_test,
        predictions
    )
)

# ==========================
# CHURN RISK SCORE
# ==========================

rfm["ChurnRisk"] = model.predict_proba(X)[:, 1]

print(
    rfm[
        [
            "Recency",
            "Frequency",
            "Monetary",
            "ChurnRisk"
        ]
    ]
    .sort_values(
        "ChurnRisk",
        ascending=False
    )
    .head(10)
)

# ==========================
# SAVE RESULTS
# ==========================

rfm.to_csv(
    "../models/churn_results.csv"
)

print("\nChurn results saved!")