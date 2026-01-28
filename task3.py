# Segment Customers Based on Purchasing Behavior
# Steps:
# 1. Load data
# 2. Preprocess (standardize)
# 3. PCA for visualization
# 4. KMeans clustering (k=3-5)
# 5. Visualize clusters
# 6. Cluster interpretation

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load the dataset from CSV file
file_path = 'c:/Users/lenovo/Desktop/wholesale_customers_sample.csv'
df = pd.read_csv(file_path)

# 1. Feature distributions
plt.figure(figsize=(12, 8))
df.hist(bins=20, figsize=(12, 8))
plt.suptitle('Feature Distributions')
plt.tight_layout()
plt.show()

# 2. Boxplots for outlier detection
plt.figure(figsize=(12, 6))
sns.boxplot(data=df)
plt.title('Boxplots of Features')
plt.show()

# 3. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 4. PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], edgecolor='k', linestyle=':')
plt.title('PCA Projection (2D)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# 5. Elbow method for optimal k
inertia = []
K = range(1, 7)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
plt.figure()
plt.plot(K, inertia, 'bo:', linestyle=':', linewidth=2, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

# 6. Silhouette scores
sil_scores = []
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))
plt.figure()
plt.plot(range(2, 7), sil_scores, 'ro:', linestyle=':', linewidth=2, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores')
plt.show()

# 7. KMeans clustering and cluster visualization
optimal_k = 3  # Choose based on elbow/silhouette
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
labels = kmeans.fit_predict(X_scaled)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='Set1', style=labels, markers=True, edgecolor='k', legend='full')
plt.title('Clusters Visualized in PCA Space')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='Cluster')
plt.show()
