# Unsupervised Customer Churn Clustering - Online Retail Dataset

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 0. PROJECT PATH SETUP
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Online Retail.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 1. Load Excel dataset
df = pd.read_excel(DATA_PATH)

print("✅ Dataset loaded successfully")
print(df.head())


# 2. Data cleaning
df = df.dropna(subset=["CustomerID"])
df = df[df["Quantity"] > 0]

df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]


# 3. Customer-level aggregation

customer_data = df.groupby("CustomerID").agg({
    "InvoiceNo": "nunique",
    "Quantity": "sum",
    "TotalPrice": "sum"
}).reset_index()

customer_data.columns = [
    "CustomerID",
    "PurchaseFrequency",
    "TotalQuantity",
    "TotalSpend"
]

print("\n📊 Customer-level data:")
print(customer_data.head())

 
# 4. Feature scaling

scaler = StandardScaler()
scaled_data = scaler.fit_transform(
    customer_data[["PurchaseFrequency", "TotalQuantity", "TotalSpend"]]
)


# 5. K-Means clustering

kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

customer_data["Cluster"] = clusters

 
# 6. Evaluation#

score = silhouette_score(scaled_data, clusters)
print("\n⭐ Silhouette Score:", score)


# 7. Visualization (SAVED TO FILE)

plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=customer_data["PurchaseFrequency"],
    y=customer_data["TotalSpend"],
    hue=customer_data["Cluster"],
    palette="tab10"
)

plt.title("Customer Clustering (Online Retail)")
plt.xlabel("Purchase Frequency")
plt.ylabel("Total Spend")

plot_path = os.path.join(OUTPUT_DIR, "customer_clusters.png")
plt.savefig(plot_path)
plt.close()

print(f"📈 Cluster plot saved at: {plot_path}")


# 8. Cluster summary (SAVED)

summary = customer_data.groupby("Cluster").mean()
summary_path = os.path.join(OUTPUT_DIR, "cluster_summary.csv")
summary.to_csv(summary_path)

print("\n📁 Cluster summary saved at:", summary_path)


# 9. Save clustered customer data

clustered_data_path = os.path.join(OUTPUT_DIR, "clustered_customers.csv")
customer_data.to_csv(clustered_data_path, index=False)

print("📁 Clustered customer data saved")

print("\n✅ SCRIPT COMPLETED SUCCESSFULLY")