import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load RFM data
rfm = pd.read_csv("../models/rfm.csv")

# Normalize features
scaler = MinMaxScaler()

rfm["Recency_Norm"] = 1 - scaler.fit_transform(
    rfm[["Recency"]]
)

rfm["Frequency_Norm"] = scaler.fit_transform(
    rfm[["Frequency"]]
)

rfm["Monetary_Norm"] = scaler.fit_transform(
    rfm[["Monetary"]]
)

# Health Score (0-100)
rfm["HealthScore"] = (
    (
        rfm["Recency_Norm"] * 40
        + rfm["Frequency_Norm"] * 30
        + rfm["Monetary_Norm"] * 30
    )
).round(2)

# Customer Health Category
def health_category(score):
    if score >= 80:
        return "Excellent"
    elif score >= 60:
        return "Good"
    elif score >= 40:
        return "Average"
    else:
        return "Poor"

rfm["HealthCategory"] = rfm["HealthScore"].apply(
    health_category
)

# Save results
rfm.to_csv(
    "../models/health_results.csv",
    index=False
)

print("Customer Health Score calculated successfully!\n")

print(
    rfm[
        [
            "CustomerID",
            "HealthScore",
            "HealthCategory"
        ]
    ].head()
)

print("\nSaved:")
print("../models/health_results.csv")