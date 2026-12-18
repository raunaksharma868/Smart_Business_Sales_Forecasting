
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load cleaned sales data
data = pd.read_csv("dataset/cleaned_sales.csv")

# Step 2: Convert date into proper format
data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

# Step 3: Calculate monthly sales
data["Month"] = data["InvoiceDate"].dt.to_period("M")

monthly_sales = data.groupby("Month")["Revenue"].sum()

# Step 4: Prepare data
X = np.arange(len(monthly_sales))
y = monthly_sales.values

# Use last 3 months for testing
train_size = len(monthly_sales) - 3

if train_size < 2:
    raise ValueError("Not enough monthly data for evaluation.")

X_train = X[:train_size]
y_train = y[:train_size]

X_test = X[train_size:]
y_test = y[train_size:]

# Step 5: Train model on training data
slope, intercept = np.polyfit(X_train, y_train, 1)

# Step 6: Predict test data
predictions = slope * X_test + intercept

# Step 7: Calculate performance metrics
mae = np.mean(np.abs(y_test - predictions))

rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

mape = np.mean(
    np.abs((y_test - predictions) / y_test)
) * 100

# Step 8: Display results
print("===== MODEL PERFORMANCE =====")

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("MAPE:", round(mape, 2), "%")

# Step 9: Create comparison report
comparison = pd.DataFrame({
    "Month": monthly_sales.index[train_size:].astype(str),
    "Actual_Revenue": y_test.round(2),
    "Predicted_Revenue": predictions.round(2)
})

print("\n===== ACTUAL VS PREDICTED SALES =====")
print(comparison)

# Save evaluation report
comparison.to_csv(
    "dataset/model_evaluation.csv",
    index=False
)

# Step 10: Create comparison chart
plt.figure(figsize=(10, 6))

plt.plot(
    comparison["Month"],
    comparison["Actual_Revenue"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    comparison["Month"],
    comparison["Predicted_Revenue"],
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Sales")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("reports/model_performance.png")
plt.show()

print("\nModel Evaluation Completed Successfully!")
