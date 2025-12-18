# ------------------------------
# Customer Segmentation using K-Means Clustering
# ------------------------------

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ------------------------------
# Step 1: Load the dataset
# ------------------------------
df = pd.read_csv("Mall_Customers.csv")   # Dataset of mall customers
print(df.head())  # Show first 5 rows

# ------------------------------
# Step 2: Select features
# ------------------------------
# We only take 'Annual Income' and 'Spending Score' for clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# ------------------------------
# Step 3: Standardize features
# ------------------------------
# Standardization ensures both features are on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# Step 4: Elbow method to find optimal number of clusters
# ------------------------------
wcss = []  # Within-Cluster Sum of Squares
for i in range(1, 11):  # Test cluster sizes from 1 to 10
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)  # Store WCSS value

# Plot Elbow Curve
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid()
plt.show()

# ------------------------------
# Step 5: Apply KMeans with chosen k (example: k=5)
# ------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)  # Assign cluster to each customer

# ------------------------------
# Step 6: Add YOUR data point
# ------------------------------
my_income = 50   # Replace with your actual Annual Income (in k$)
my_score = 70    # Replace with your actual Spending Score (1-100)

# Standardize your point with same scaler
my_point_scaled = scaler.transform([[my_income, my_score]])

# Predict which cluster you belong to
my_cluster = kmeans.predict(my_point_scaled)[0]
print(f"✅ You belong to Cluster: {my_cluster}")

# ------------------------------
# Step 7: Visualize clusters
# ------------------------------
plt.figure(figsize=(8, 6))

# Scatter plot of all customers, colored by cluster
sns.scatterplot(data=df,
                x="Annual Income (k$)",
                y="Spending Score (1-100)",
                hue="Cluster",
                palette="Set2",
                s=100)

# Mark your position with a red star
plt.scatter(my_income, my_score,
            color="red",
            marker="*",
            s=300,
            label="You")

plt.title("Customer Segmentation Clusters (with Your Position)")
plt.legend()
plt.show()
