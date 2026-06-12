import pandas as pd

# Load files
forecast = pd.read_csv("../models/forecast_results.csv")
churn = pd.read_csv("../models/churn_results.csv")
health = pd.read_csv("../models/health_results.csv")
clv = pd.read_csv("../models/clv_results.csv")

# -------------------------
# Revenue At Risk
# -------------------------

high_risk = churn[churn["ChurnRisk"] > 0.8]

revenue_at_risk = high_risk["Monetary"].sum()

# -------------------------
# Business Health Score
# -------------------------

avg_health = health["HealthScore"].mean()

# -------------------------
# Forecast Growth
# -------------------------

first_forecast = forecast["yhat"].iloc[0]
last_forecast = forecast["yhat"].iloc[-1]

growth = (
    (last_forecast - first_forecast)
    / first_forecast
) * 100

# -------------------------
# Inventory Recommendation
# -------------------------

if growth > 10:
    inventory_action = "Increase Inventory"
elif growth > 0:
    inventory_action = "Maintain Inventory"
else:
    inventory_action = "Reduce Inventory"

# -------------------------
# AI Insights
# -------------------------

print("\n========== RETAILPULSE AI ==========\n")

print(f"Business Health Score: {avg_health:.2f}/100")

print(f"\nRevenue At Risk: ₹{revenue_at_risk:,.2f}")

print(f"\nForecast Growth: {growth:.2f}%")

print(f"\nInventory Recommendation: {inventory_action}")

print("\nAI Recommendation:")

if revenue_at_risk > 500000:
    print("- Launch customer retention campaigns")

if avg_health < 50:
    print("- Improve customer engagement")

if growth > 0:
    print("- Prepare additional inventory")

print("\n====================================")