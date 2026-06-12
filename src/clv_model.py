import pandas as pd

# Load RFM data
rfm = pd.read_csv("../models/rfm.csv")

# Avoid division by zero
rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"]

# Customer Lifetime Value (Simple Formula)
rfm["CLV"] = (
    rfm["Frequency"] *
    rfm["AvgOrderValue"]
).round(2)

# Customer Value Category
def clv_category(clv):
    if clv >= 5000:
        return "Premium"
    elif clv >= 2000:
        return "High Value"
    elif clv >= 500:
        return "Medium Value"
    else:
        return "Low Value"

rfm["CLV_Category"] = rfm["CLV"].apply(clv_category)

# Save results
rfm[
    [
        "CustomerID",
        "CLV",
        "CLV_Category"
    ]
].to_csv(
    "../models/clv_results.csv",
    index=False
)

print("CLV calculation completed!\n")

print(
    rfm[
        [
            "CustomerID",
            "CLV",
            "CLV_Category"
        ]
    ]
    .sort_values("CLV", ascending=False)
    .head(10)
)

print("\nSaved:")
print("../models/clv_results.csv")