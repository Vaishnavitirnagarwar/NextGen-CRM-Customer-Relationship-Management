import pandas as pd

clusters = pd.read_csv("output/clustered_customers.csv")
churn = pd.read_excel("output/customer_churn.xlsx")

final_data = clusters.merge(churn, on="CustomerID", how="left")

print(final_data.groupby("Cluster")["Churn"].mean())