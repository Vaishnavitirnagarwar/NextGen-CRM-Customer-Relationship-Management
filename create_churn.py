import os
import pandas as pd

print("🔥 Script started")

# ------------------------------------------------
# Project paths (NO hardcoding)
# ------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Online Retail.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("📂 Loading file from:")
print(DATA_PATH)

# ------------------------------------------------
# Load data
# ------------------------------------------------
df = pd.read_excel(DATA_PATH)

# ------------------------------------------------
# Clean data
# ------------------------------------------------
df = df.dropna(subset=["CustomerID"])
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# ------------------------------------------------
# Last purchase per customer
# ------------------------------------------------
last_purchase = df.groupby("CustomerID")["InvoiceDate"].max().reset_index()
last_purchase.columns = ["CustomerID", "LastPurchaseDate"]

# ------------------------------------------------
# Churn rule (90 days inactivity)
# ------------------------------------------------
reference_date = last_purchase["LastPurchaseDate"].max()
churn_threshold = reference_date - pd.Timedelta(days=90)

last_purchase["Churn"] = last_purchase["LastPurchaseDate"].apply(
    lambda x: 1 if x < churn_threshold else 0
)

# ------------------------------------------------
# Save output
# ------------------------------------------------
output_path = os.path.join(OUTPUT_DIR, "customer_churn.xlsx")
last_purchase.to_excel(output_path, index=False)

print("✅ SUCCESS")
print("📁 Output saved at:", output_path)
print("🔥 Script ended")