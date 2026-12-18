
import pandas as pd
import numpy as np
import os

# Create demo data folder
os.makedirs("demo_data", exist_ok=True)

rng = np.random.default_rng(42)

# Generate sample sales records
rows = []
products = ["Laptop", "Keyboard", "Mouse", "Monitor", "Headphones",
            "USB Cable", "Webcam", "Printer"]
countries = ["United Kingdom", "Germany", "France", "India", "Spain"]

for month in range(24):
    month_start = pd.Timestamp("2022-01-01") + pd.DateOffset(months=month)

    for i in range(80):
        quantity = int(rng.integers(1, 9))
        price = round(float(rng.uniform(5, 200)), 2)
        product = str(rng.choice(products))
        invoice_date = month_start + pd.Timedelta(days=int(rng.integers(0, 27)))

        rows.append({
            "InvoiceNo": f"INV{month:02d}{i:04d}",
            "StockCode": f"ST{int(rng.integers(100, 999))}",
            "Description": product,
            "Quantity": quantity,
            "InvoiceDate": invoice_date,
            "UnitPrice": price,
            "CustomerID": int(rng.integers(10000, 99999)),
            "Country": str(rng.choice(countries)),
            "Revenue": quantity * price
        })

data = pd.DataFrame(rows)
data.to_csv("demo_data/cleaned_sales.csv", index=False)

# Calculate monthly revenue
data["Month"] = data["InvoiceDate"].dt.to_period("M").astype(str)
monthly = data.groupby("Month")["Revenue"].sum()

# Train a simple trend model on first 21 months
X_train = np.arange(21)
y_train = monthly.values[:21]

slope, intercept = np.polyfit(X_train, y_train, 1)

# Evaluate on last 3 months
X_test = np.arange(21, 24)
actual = monthly.values[21:]
predicted = slope * X_test + intercept

evaluation = pd.DataFrame({
    "Month": monthly.index[21:],
    "Actual_Revenue": actual,
    "Predicted_Revenue": predicted
})
evaluation.to_csv("demo_data/model_evaluation.csv", index=False)

# Forecast next 3 months
X_future = np.arange(24, 27)
future_predictions = slope * X_future + intercept

future_months = pd.period_range(
    start="2024-01", periods=3, freq="M"
).astype(str)

forecast = pd.DataFrame({
    "Month": future_months,
    "Predicted_Revenue": future_predictions
})
forecast.to_csv("demo_data/sales_forecast.csv", index=False)

print("Demo dataset created successfully!")
print("Total sample records:", len(data))
print("Files saved inside demo_data folder.")
