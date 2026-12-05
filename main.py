import numpy as np
import pandas as pd

# 1. Load dataset
df_raw = pd.read_csv("online_retail.csv", encoding="ISO-8859-1")

print("Raw shape:", df_raw.shape)
print("\nData types:\n", df_raw.dtypes)
print("\nMissing values:\n", df_raw.isna().sum())
print("Negative Quantity count:", (df_raw["Quantity"] < 0).sum())

# 2. Clean data
df = df_raw.copy()
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df.dropna(subset=["CustomerID"])
df["CustomerID"] = df["CustomerID"].astype(str)
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
df = df.drop_duplicates()
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

print("\nCleaned shape:", df.shape)
print("Unique customers after cleaning:", df["CustomerID"].nunique())
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalPrice", "sum")
).reset_index()

print("\nRFM shape:", rfm.shape)
print(rfm.head())  
 # 3. Assign R, F, M scores (1 to 5 scale)
rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"], q=5, labels=[1, 2, 3, 4, 5]).astype(int)

rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

# 4. Segment customers
def segment_customer(row):
    if row["R_Score"] >= 4 and row["F_Score"] >= 4 and row["M_Score"] >= 4:
        return "Champions"
    elif row["R_Score"] >= 3 and row["F_Score"] >= 3:
        return "Loyal Customers"
    elif row["R_Score"] >= 4 and row["F_Score"] <= 2:
        return "Recent Customers"
    elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
        return "At Risk"
    else:
        return "Others"

rfm["Segment"] = rfm.apply(segment_customer, axis=1)

print("\nSegment counts:")
print(rfm["Segment"].value_counts())
print("\nSample segmented RFM:")
print(rfm[["CustomerID", "Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "Segment"]].head(10))
#5. Save final RFM table & print segment summary
rfm.to_csv("rfm_segments.csv", index=False)

summary = rfm.groupby("Segment").agg(
    Customers=("CustomerID", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
).round(2)

print("\nSegment Summary:")
print(summary)
print("\nSaved 'rfm_segments.csv' successfully!")
# 6. Plot and save customer segment distribution
import matplotlib.pyplot as plt

segment_counts = rfm["Segment"].value_counts()

plt.figure(figsize=(8, 5))
bars = plt.bar(segment_counts.index, segment_counts.values)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, yval + 20, int(yval), ha="center", va="bottom", fontsize=9)

plt.title("Customer Segments Distribution (Online Retail RFM)")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("rfm_segments_chart.png", dpi=300)
plt.show()