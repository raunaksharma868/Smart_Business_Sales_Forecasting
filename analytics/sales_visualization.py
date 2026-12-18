
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create reports folder if it does not exist
os.makedirs("reports", exist_ok=True)

# Load cleaned sales data
data = pd.read_csv("dataset/cleaned_sales.csv")

# Convert InvoiceDate into date format
data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

# -------------------------------
# 1. MONTHLY SALES CHART
# -------------------------------

data["Month"] = data["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = data.groupby("Month")["Revenue"].sum()

plt.figure(figsize=(12, 6))
monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.savefig("reports/monthly_sales.png")
plt.show()


# -------------------------------
# 2. TOP 10 PRODUCTS CHART
# -------------------------------

best_products = (
    data.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
best_products.sort_values().plot(kind="barh")

plt.title("Top 10 Best Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")

plt.tight_layout()
plt.savefig("reports/top_products.png")
plt.show()


# -------------------------------
# 3. TOP 10 COUNTRIES CHART
# -------------------------------

country_sales = (
    data.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 6))
country_sales.sort_values().plot(kind="barh")

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Revenue (£)")
plt.ylabel("Country")

plt.tight_layout()
plt.savefig("reports/country_sales.png")
plt.show()

print("All Sales Charts Created Successfully!")

