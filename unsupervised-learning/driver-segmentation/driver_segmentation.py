# -*- coding: utf-8 -*-
"""
Created on Tue Mar 18 14:34:05 2025

@author: Venkatesh Krishnamoorthy
"""

# Importing necessary libraries
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
file_path = 'driver-data.csv'
df = pd.read_csv(file_path)

# Display the first few rows to understand the data
print(df.head())

# Check for missing values and data types
print(df.info())

# Select relevant features for clustering
X = df[['mean_dist_day', 'mean_over_speed_perc']]

# Elbow Method to find the optimal number of clusters
inertia = []
k_range = range(1, 6)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

# Plot the Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method to Determine Optimal Number of Clusters')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.show()

# Fit KMeans with 3 clusters (based on Elbow Method)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

# Plot the clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=df['mean_dist_day'], 
    y=df['mean_over_speed_perc'], 
    hue=df['cluster'], 
    palette='viridis', 
    s=50
)
plt.scatter(
    kmeans.cluster_centers_[:, 0], 
    kmeans.cluster_centers_[:, 1], 
    c='red', 
    s=200, 
    marker='X', 
    label='Centroids'
)
plt.title('Driver Clusters')
plt.xlabel('Mean Distance Driven per Day')
plt.ylabel('Mean Over Speed Percentage')
plt.legend()
plt.show()

# Save the clustered data to a CSV file
df.to_csv('clustered_driver_data.csv', index=False)
print("Clustered data saved to 'clustered_driver_data.csv'")
