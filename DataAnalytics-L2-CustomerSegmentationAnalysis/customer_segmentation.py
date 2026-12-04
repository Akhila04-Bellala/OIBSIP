import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_excel("Online retail.xlsx")

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows without CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove cancelled invoices
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid quantities and prices
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Create TotalPrice column
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# Display cleaned data information
print("Cleaned Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nFirst 5 rows:")
print(df.head())
# RFM Analysis

# Set reference date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate RFM values
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
})

# Rename columns
rfm.columns = ["Recency", "Frequency", "Monetary"]

# Display RFM results
print("\nRFM Analysis:")
print(rfm.head())

print("\nRFM Summary:")
print(rfm.describe())

print("\nTotal Customers:", len(rfm))
from sklearn.preprocessing import StandardScaler

# Standardise RFM data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# Convert to DataFrame
rfm_scaled = pd.DataFrame(
    rfm_scaled,
    columns=["Recency", "Frequency", "Monetary"],
    index=rfm.index
)

print("\nStandardised RFM Data:")
print(rfm_scaled.head())

print("\nStandardised Data Summary:")
print(rfm_scaled.describe())
from sklearn.cluster import KMeans

# Elbow Method
inertia = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    inertia.append(kmeans.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.savefig("elbow_method.png")
plt.show()
# Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Assign clusters to customers
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# Display customer segments
print("\nCustomer Segments:")
print(rfm.head(10))

# Count customers in each cluster
print("\nCustomers per Cluster:")
print(rfm["Cluster"].value_counts().sort_index())

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nCustomers per Cluster:")
print(rfm["Cluster"].value_counts().sort_index())

# K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# Customer count per cluster
print("\nCustomers per Cluster:")
print(rfm["Cluster"].value_counts().sort_index())

# Cluster profiling
profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()

print("\nCustomer Cluster Profiles:")
print(profile.round(2))

# Bar chart: Customers per cluster
plt.figure(figsize=(7, 5))
sns.countplot(x="Cluster", data=rfm, hue="Cluster", palette="viridis", legend=False)
plt.title("Number of Customers per Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")
plt.savefig("customer_cluster_count.png")
plt.show()

# Scatter plot 1
plt.figure(figsize=(7, 5))
sns.scatterplot(data=rfm, x="Recency", y="Monetary", hue="Cluster", palette="viridis")
plt.title("Customer Segments: Recency vs Monetary")
plt.savefig("recency_monetary.png")
plt.show()

# Scatter plot 2
plt.figure(figsize=(7, 5))
sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Cluster", palette="viridis")
plt.title("Customer Segments: Frequency vs Monetary")
plt.savefig("frequency_monetary.png")
plt.show()

# Save results
rfm.to_csv("customer_segments.csv")
profile.to_csv("cluster_profiles.csv")

print("\nAll analysis completed successfully!")