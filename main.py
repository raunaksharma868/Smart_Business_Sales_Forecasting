
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

# Page settings
st.set_page_config(
    page_title="Business Sales Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Smart Business Sales Dashboard")
st.write("Sales Analytics and Future Sales Forecasting")

# Load dataset
data = pd.read_csv("demo_data/cleaned_sales.csv")

data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

# Sidebar
st.sidebar.header("Dashboard Filters")

countries = ["All Countries"] + sorted(
    data["Country"].dropna().unique().tolist()
)

selected_country = st.sidebar.selectbox(
    "Select Country",
    countries
)

# Date range filters
st.sidebar.subheader("Date Range Filter")

start_date = st.sidebar.date_input(
    "Start Date",
    data["InvoiceDate"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    data["InvoiceDate"].max().date()
)


# Filter data

# Filter data by country
if selected_country != "All Countries":
    filtered_data = data[data["Country"] == selected_country].copy()
else:
    filtered_data = data.copy()

# Filter data by date
filtered_data = filtered_data[
    (filtered_data["InvoiceDate"].dt.date >= start_date) &
    (filtered_data["InvoiceDate"].dt.date <= end_date)
].copy()


# Calculate business metrics
total_revenue = filtered_data["Revenue"].sum()
total_orders = filtered_data["InvoiceNo"].nunique()
total_products = filtered_data["Quantity"].sum()

average_order_value = (
    total_revenue / total_orders if total_orders > 0 else 0
)

# Display KPI cards
st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Revenue", f"£{total_revenue:,.2f}")
col2.metric("Total Orders", f"{total_orders:,}")
col3.metric("Products Sold", f"{total_products:,}")
col4.metric("Average Order Value", f"£{average_order_value:,.2f}")

# Monthly sales chart
st.subheader("Monthly Sales Trend")

filtered_data["Month"] = (
    filtered_data["InvoiceDate"].dt.to_period("M").astype(str)
)

monthly_sales = filtered_data.groupby("Month")["Revenue"].sum()

fig1, ax1 = plt.subplots(figsize=(12, 5))
monthly_sales.plot(kind="line", marker="o", ax=ax1)

ax1.set_xlabel("Month")
ax1.set_ylabel("Revenue (£)")
ax1.set_title("Monthly Revenue")
ax1.grid(True)

plt.xticks(rotation=45)
st.pyplot(fig1)
plt.close(fig1)

# Top products
st.subheader("Top 10 Best Selling Products")

best_products = (
    filtered_data.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

fig2, ax2 = plt.subplots(figsize=(10, 5))
best_products.sort_values().plot(kind="barh", ax=ax2)

ax2.set_xlabel("Quantity Sold")
ax2.set_ylabel("Product")
st.pyplot(fig2)
plt.close(fig2)

# Country-wise revenue
st.subheader("Top 10 Countries by Revenue")

country_sales = (
    filtered_data.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

fig3, ax3 = plt.subplots(figsize=(10, 5))
country_sales.sort_values().plot(kind="barh", ax=ax3)

ax3.set_xlabel("Revenue (£)")
ax3.set_ylabel("Country")
st.pyplot(fig3)
plt.close(fig3)

# Future sales forecast
st.subheader("Future Sales Forecast")

if os.path.exists("demo_data/sales_forecast.csv"):

    forecast = pd.read_csv("demo_data/sales_forecast.csv")

    st.dataframe(forecast, use_container_width=True)

    fig4, ax4 = plt.subplots(figsize=(10, 5))

    ax4.plot(
        forecast["Month"],
        forecast["Predicted_Revenue"],
        marker="o",
        linestyle="--",
        label="Predicted Sales"
    )

    ax4.set_xlabel("Future Month")
    ax4.set_ylabel("Predicted Revenue (£)")
    ax4.legend()
    ax4.grid(True)

    st.pyplot(fig4)
    plt.close(fig4)

else:
    st.warning("Sales forecast file not found.")

# Model evaluation
st.subheader("Model Performance")

if os.path.exists("demo_data/model_evaluation.csv"):

    evaluation = pd.read_csv("demo_data/model_evaluation.csv")

    actual = evaluation["Actual_Revenue"]
    predicted = evaluation["Predicted_Revenue"]

    mae = (actual - predicted).abs().mean()
    rmse = ((actual - predicted) ** 2).mean() ** 0.5

    mape = (
        ((actual - predicted).abs() / actual.replace(0, float("nan")))
        .mean() * 100
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("MAE", f"£{mae:,.2f}")
    m2.metric("RMSE", f"£{rmse:,.2f}")
    m3.metric("MAPE", f"{mape:.2f}%")

else:
    st.warning("Model evaluation file not found.")


# Download Sales Report
st.subheader("Download Sales Report")

csv_data = filtered_data.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Sales Report",
    data=csv_data,
    file_name="sales_report.csv",
    mime="text/csv"
)


# Show raw data
with st.expander("View Sales Dataset"):
    st.dataframe(filtered_data.head(100), use_container_width=True)

st.success("Dashboard Loaded Successfully!")






