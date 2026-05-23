
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

print("\nLoading dataset...\n")

df = pd.read_csv("data/Mall_Customers.csv")

print("Dataset Loaded Successfully!\n")

print("First 5 Rows of Dataset:\n")

print(df.head())

print("\nDataset Information:\n")

print(df.info())

print("\nMissing Values:\n")

print(df.isnull().sum())

duplicates = df.duplicated().sum()

print(f"\nDuplicate Rows: {duplicates}")

df.drop_duplicates(inplace=True)

print("Duplicates Removed!\n")

print("\nStatistical Summary:\n")

print(df.describe())

plt.figure(figsize=(8, 5))

sns.histplot(df['Age'], bins=20)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Count")

plt.show()

plt.figure(figsize=(6, 5))

sns.countplot(x='Gender', data=df)

plt.title("Gender Distribution")

plt.xlabel("Gender")

plt.ylabel("Count")

plt.show()

plt.figure(figsize=(8, 5))

sns.histplot(df['Annual Income (k$)'], bins=20)

plt.title("Annual Income Distribution")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Count")

plt.show()

plt.figure(figsize=(8, 5))

sns.histplot(df['Spending Score (1-100)'], bins=20)

plt.title("Spending Score Distribution")

plt.xlabel("Spending Score")

plt.ylabel("Count")

plt.show()

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=df
)

plt.title("Annual Income vs Spending Score")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score")

plt.show()

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

print("\nSelected Features:\n")

print(X.head())

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed!\n")

wcss = []

print("Finding Optimal Number of Clusters...\n")

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

print("WCSS Values:\n")

print(wcss)

plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method")

plt.xlabel("Number of Clusters")

plt.ylabel("WCSS")

plt.show()

print("\nApplying K-Means Clustering...\n")

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X_scaled)

print("Clustering Completed!\n")

print("\nDataset with Cluster Labels:\n")

print(df.head())

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=df,
    s=100
)

plt.title("Customer Segmentation")

plt.xlabel("Annual Income (k$)")

plt.ylabel("Spending Score")

plt.legend(title='Cluster')

plt.show()

print("\nCluster Analysis:\n")

cluster_analysis = df.groupby('Cluster').mean(numeric_only=True)

print(cluster_analysis)

output_path = "data/segmented_customers.csv"

df.to_csv(output_path, index=False)

print(f"\nSegmented dataset saved successfully at:\n{output_path}")

print("\n====================================")
print(" CUSTOMER SEGMENTATION COMPLETED ")
print("====================================\n")