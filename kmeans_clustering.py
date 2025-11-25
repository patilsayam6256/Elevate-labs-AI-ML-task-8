"""
K-Means Clustering - Mall Customer Segmentation
Author: Data Science Lab
Date: 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
import seaborn as sns

# ==================== 1. LOAD AND EXPLORE DATA ====================
def load_and_explore_data(filepath):
    """Load and explore the dataset"""
    df = pd.read_csv(filepath)
    print("Dataset Shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nBasic Statistics:")
    print(df.describe())
    return df

# ==================== 2. DATA PREPARATION ====================
def prepare_data(df):
    """Prepare data for clustering"""
    features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features].copy()

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler, X, features

# ==================== 3. ELBOW METHOD ====================
def find_optimal_k(X_scaled, k_range=range(2, 11)):
    """Find optimal K using Elbow Method and Silhouette Score"""
    inertias = []
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

    print("Elbow Method Results:")
    print("K\tInertia\t\tSilhouette Score")
    print("-" * 45)
    for k, inertia, sil_score in zip(k_range, inertias, silhouette_scores):
        print(f"{k}\t{inertia:.2f}\t\t{sil_score:.4f}")

    return inertias, silhouette_scores

# ==================== 4. APPLY K-MEANS ====================
def apply_kmeans(X_scaled, optimal_k=5):
    """Apply K-Means clustering with optimal K"""
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    return kmeans, cluster_labels

# ==================== 5. EVALUATE CLUSTERING ====================
def evaluate_clustering(X_scaled, cluster_labels, scaler, X_original, features):
    """Evaluate clustering quality"""
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)
    sample_silhouette_values = silhouette_samples(X_scaled, cluster_labels)

    print(f"\nSilhouette Score: {silhouette_avg:.4f}")
    print(f"Silhouette Range: [{sample_silhouette_values.min():.4f}, {sample_silhouette_values.max():.4f}]")

    return silhouette_avg, sample_silhouette_values

# ==================== 6. VISUALIZE WITH PCA ====================
def visualize_clusters_pca(X_scaled, cluster_labels):
    """Visualize clusters using PCA"""
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    print(f"\nPCA Explained Variance: {pca.explained_variance_ratio_.sum():.4f}")

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', s=50, alpha=0.6)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('K-Means Clustering Results (PCA 2D View)')
    plt.colorbar(scatter, label='Cluster')
    plt.tight_layout()
    plt.savefig('kmeans_clusters_pca.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==================== 7. CLUSTER ANALYSIS ====================
def analyze_clusters(df, cluster_labels, features):
    """Analyze cluster characteristics"""
    df_clustered = df.copy()
    df_clustered['Cluster'] = cluster_labels

    print("\nCluster Distribution:")
    print(df_clustered['Cluster'].value_counts().sort_index())

    print("\nCluster Characteristics:")
    cluster_summary = df_clustered.groupby('Cluster')[features].agg(['mean', 'std', 'min', 'max'])
    print(cluster_summary)

    return df_clustered

# ==================== 8. MAIN EXECUTION ====================
if __name__ == "__main__":
    # Load data
    df = load_and_explore_data('Mall_Customers.csv')

    # Prepare data
    X_scaled, scaler, X_original, features = prepare_data(df)

    # Find optimal K
    inertias, silhouette_scores = find_optimal_k(X_scaled)

    # Apply K-Means with optimal K
    kmeans, cluster_labels = apply_kmeans(X_scaled, optimal_k=5)

    # Evaluate clustering
    silhouette_avg, sample_silhouette_values = evaluate_clustering(
        X_scaled, cluster_labels, scaler, X_original, features
    )

    # Analyze clusters
    df_clustered = analyze_clusters(df, cluster_labels, features)

    # Visualize clusters
    visualize_clusters_pca(X_scaled, cluster_labels)

    # Save results
    df_clustered.to_csv('clustered_customers.csv', index=False)
    print("\n✓ Clustering completed! Results saved to 'clustered_customers.csv'")
