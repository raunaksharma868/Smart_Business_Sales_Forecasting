
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load cleaned sales data
data = pd.read_csv("dataset/cleaned_sales.csv")

# Step 2: Convert InvoiceDate into date format
data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

# Step 3: Calculate monthly revenue
data["Month"] = data["InvoiceDate"].dt.to_period("M")

monthly_sales = data.groupby("Month")["Revenue"].sum()

# Step 4: Prepare data for Linear Regression
X = np.arange(len(monthly_sales))
y = monthly_sales.values

# Step 5: Train Linear Regression model using NumPy
slope, intercept = np.polyfit(X, y, 1)

print("Machine Learning Model Trained Successfully!")

# Step 6: Predict next 3 months
future_months = pd.period_range(
    start=monthly_sales.index[-1] + 1,
    periods=3,
    freq="M"
)

future_X = np.arange(len(monthly_sales), len(monthly_sales) + 3)

predictions = slope * future_X + intercept

# Step 7: Create forecast report
forecast = pd.DataFrame({
    "Month": future_months.astype(str),
    "Predicted_Revenue": predictions.round(2)
})

print("\n===== FUTURE SALES PREDICTION =====")
print(forecast)

# Step 8: Save prediction report
forecast.to_csv("dataset/sales_forecast.csv", index=False)

# Step 9: Create forecast chart
plt.figure(figsize=(12, 6))

plt.plot(
    monthly_sales.index.to_timestamp(),
    monthly_sales.values,
    marker="o",
    label="Actual Sales"
)

plt.plot(
    future_months.to_timestamp(),
    predictions,
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Future Sales Forecast")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("reports/sales_forecast.png")
plt.show()

print("\nSales Forecasting Completed Successfully!")
