import pandas as pd
from prophet import Prophet
from preprocessing import preprocess

# Load cleaned data
df = preprocess("../data/raw/online_retail.xlsx")

# Create daily sales dataset
daily_sales = (
    df.groupby(df["InvoiceDate"].dt.date)["TotalSales"]
      .sum()
      .reset_index()
)

daily_sales.columns = ["ds", "y"]

print("Daily sales sample:")
print(daily_sales.head())

# Train Prophet model
model = Prophet()

model.fit(daily_sales)

# Forecast next 30 days
future = model.make_future_dataframe(periods=30)

forecast = model.predict(future)

# Show forecast
print("\nForecast sample:")
print(forecast[["ds", "yhat"]].tail())

# Save forecast
forecast[["ds", "yhat"]].to_csv(
    "../models/forecast_results.csv",
    index=False
)

print("\nForecast saved successfully!")