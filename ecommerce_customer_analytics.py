"""
E-commerce Customer Behavior & Sales Analytics
Python + Pandas starter project

This project analyzes transaction-level e-commerce data. It expects a CSV file
named ecommerce_transactions.csv in the project folder. Update the column
mapping below if your dataset uses different headers.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = Path("ecommerce_transactions.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Change the right-hand values to match your dataset's exact column headers.
COLUMNS = {
    "order_id": "Order_ID",
    "order_date": "Order_Date",
    "customer_id": "Customer_ID",
    "product": "Product",
    "category": "Category",
    "quantity": "Quantity",
    "unit_price": "Unit_Price",
}

def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path.resolve()}. Add your transaction CSV "
            "to this folder or update DATA_FILE."
        )
    df = pd.read_csv(path)
    missing = [name for name in COLUMNS.values() if name not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            "Update COLUMNS to match your CSV headers."
        )
    return df.rename(columns={actual: standard for standard, actual in COLUMNS.items()})

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    for col in ["quantity", "unit_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[
        "order_id", "order_date", "customer_id", "quantity", "unit_price"
    ])
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)]
    df["sales"] = df["quantity"] * df["unit_price"]
    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    return df

def build_analysis(df: pd.DataFrame) -> None:
    # Overall business KPIs
    total_sales = df["sales"].sum()
    total_orders = df["order_id"].nunique()
    total_customers = df["customer_id"].nunique()
    aov = total_sales / total_orders if total_orders else 0

    kpis = pd.DataFrame({
        "Metric": ["Total Sales", "Total Orders", "Unique Customers", "Average Order Value"],
        "Value": [total_sales, total_orders, total_customers, aov],
    })
    kpis.to_csv(OUTPUT_DIR / "business_kpis.csv", index=False)

    # Monthly sales trend
    monthly = df.groupby("month", as_index=False)["sales"].sum()
    monthly.to_csv(OUTPUT_DIR / "monthly_sales.csv", index=False)

    # Category and product performance
    category = df.groupby("category", dropna=False).agg(
        sales=("sales", "sum"),
        units_sold=("quantity", "sum"),
        orders=("order_id", "nunique"),
    ).sort_values("sales", ascending=False).reset_index()
    category.to_csv(OUTPUT_DIR / "category_performance.csv", index=False)

    product = df.groupby("product", dropna=False).agg(
        sales=("sales", "sum"),
        units_sold=("quantity", "sum"),
    ).sort_values("sales", ascending=False).reset_index()
    product.to_csv(OUTPUT_DIR / "product_performance.csv", index=False)

    # Customer purchase frequency and monetary value
    customer = df.groupby("customer_id").agg(
        orders=("order_id", "nunique"),
        total_spend=("sales", "sum"),
        units_purchased=("quantity", "sum"),
        first_purchase=("order_date", "min"),
        last_purchase=("order_date", "max"),
    ).reset_index()
    customer["repeat_customer"] = customer["orders"] > 1
    customer.to_csv(OUTPUT_DIR / "customer_behavior.csv", index=False)

    repeat_summary = pd.DataFrame({
        "Metric": ["Customers", "Repeat Customers", "Repeat Customer Rate (%)"],
        "Value": [
            len(customer),
            int(customer["repeat_customer"].sum()),
            round(customer["repeat_customer"].mean() * 100, 2) if len(customer) else 0,
        ],
    })
    repeat_summary.to_csv(OUTPUT_DIR / "repeat_customer_summary.csv", index=False)

    # Visualizations
    if not monthly.empty:
        plt.figure(figsize=(10, 5))
        plt.plot(monthly["month"], monthly["sales"], marker="o")
        plt.title("Monthly Sales Trend")
        plt.xlabel("Month")
        plt.ylabel("Sales")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "monthly_sales_trend.png", dpi=150)
        plt.close()

    if not category.empty:
        chart = category.sort_values("sales", ascending=True)
        plt.figure(figsize=(9, 5))
        plt.barh(chart["category"].astype(str), chart["sales"])
        plt.title("Sales by Product Category")
        plt.xlabel("Sales")
        plt.ylabel("Category")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "sales_by_category.png", dpi=150)
        plt.close()

    print("\nAnalysis completed.")
    print(kpis.to_string(index=False))
    print(f"\nReports and charts saved in: {OUTPUT_DIR.resolve()}")
    print("Note: results describe the supplied dataset; they do not prove causation.")

def main():
    raw = load_data(DATA_FILE)
    print("Raw data shape:", raw.shape)
    print("\nMissing values:\n", raw.isna().sum())
    print("\nDuplicate rows:", raw.duplicated().sum())

    cleaned = clean_data(raw)
    cleaned.to_csv(OUTPUT_DIR / "cleaned_transactions.csv", index=False)
    build_analysis(cleaned)

if __name__ == "__main__":
    main()
