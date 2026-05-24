"""
=============================================================
DATA MINING - CLUSTERING
Dataset: Data_restaurant.xlsx
Goal: Group customers into segments by purchasing behaviour
      using K-Means and Agglomerative (Hierarchical) Clustering.
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. LOAD & AGGREGATE DATA
# ------------------------------------------------------------------
df = pd.read_excel("Data_restaurant.xlsx")
df["Hour"] = (df["Time"] * 24).round(0).astype(int) % 24

print("=" * 55)
print("CLUSTERING - Restaurant Customer Segmentation")
print("=" * 55)
print(f"\nRaw shape: {df.shape}")

# Build a customer-level feature table
customer_df = df.groupby("Customer_ID").agg(
    Total_Spend   = ("Total",      "sum"),
    Num_Orders    = ("Order_ID",   "count"),
    Avg_Qty       = ("Qty",        "mean"),
    Avg_UnitPrice = ("Unit_Price", "mean"),
    Avg_Hour      = ("Hour",       "mean"),
).reset_index()

print(f"\nCustomer-level features shape: {customer_df.shape}")
print(customer_df.head())

# ------------------------------------------------------------------
# 2. SCALE FEATURES
# ------------------------------------------------------------------
feature_cols = ["Total_Spend", "Num_Orders", "Avg_Qty", "Avg_UnitPrice", "Avg_Hour"]
X = customer_df[feature_cols]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------------------
# 3. K-MEANS — FIND OPTIMAL k WITH ELBOW + SILHOUETTE
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("K-MEANS — Elbow & Silhouette Analysis")
print("-" * 40)

inertias, sil_scores = [], []
k_range = range(2, min(10, len(customer_df)))

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f"  k={k}  Inertia={km.inertia_:.1f}  Silhouette={sil_scores[-1]:.4f}")

# Plot elbow
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(k_range), inertias, "bo-", markersize=7)
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (Within-cluster SS)")

axes[1].plot(list(k_range), sil_scores, "rs-", markersize=7)
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.savefig("clustering_elbow_silhouette.png", dpi=150)
plt.close()
print("Saved: clustering_elbow_silhouette.png")

# Choose best k
best_k = list(k_range)[np.argmax(sil_scores)]
print(f"\nBest k by Silhouette: {best_k}")

# ------------------------------------------------------------------
# 4. FIT FINAL K-MEANS
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print(f"K-MEANS (k={best_k})")
print("-" * 40)

km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
customer_df["KMeans_Cluster"] = km_final.fit_predict(X_scaled)

print("\nCluster sizes:")
print(customer_df["KMeans_Cluster"].value_counts().sort_index())

print("\nCluster profiles (mean of features):")
profile = customer_df.groupby("KMeans_Cluster")[feature_cols].mean().round(2)
print(profile)

# PCA 2D scatter
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_scaled)
customer_df["PCA1"] = X_2d[:, 0]
customer_df["PCA2"] = X_2d[:, 1]

colors = plt.cm.tab10.colors
plt.figure(figsize=(7, 5))
for c in range(best_k):
    mask = customer_df["KMeans_Cluster"] == c
    plt.scatter(
        customer_df.loc[mask, "PCA1"],
        customer_df.loc[mask, "PCA2"],
        label=f"Cluster {c}",
        alpha=0.8, s=80, color=colors[c]
    )
# Centroids in PCA space
centroids_2d = pca.transform(km_final.cluster_centers_)
plt.scatter(centroids_2d[:, 0], centroids_2d[:, 1],
            marker="X", s=200, c="black", zorder=5, label="Centroids")
plt.title("K-Means Clustering (PCA 2D view)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend()
plt.tight_layout()
plt.savefig("clustering_kmeans_pca.png", dpi=150)
plt.close()
print("Saved: clustering_kmeans_pca.png")

# ------------------------------------------------------------------
# 5. AGGLOMERATIVE (HIERARCHICAL) CLUSTERING
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("AGGLOMERATIVE (HIERARCHICAL) CLUSTERING")
print("-" * 40)

# Dendrogram
plt.figure(figsize=(10, 5))
dend = sch.dendrogram(
    sch.linkage(X_scaled, method="ward"),
    truncate_mode="lastp", p=20
)
plt.title("Hierarchical Clustering Dendrogram (Ward linkage)")
plt.xlabel("Customer (index or cluster size)")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("clustering_dendrogram.png", dpi=150)
plt.close()
print("Saved: clustering_dendrogram.png")

agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
customer_df["Agg_Cluster"] = agg.fit_predict(X_scaled)

print(f"\nAgglomerative Cluster sizes (k={best_k}):")
print(customer_df["Agg_Cluster"].value_counts().sort_index())

sil_agg = silhouette_score(X_scaled, customer_df["Agg_Cluster"])
sil_km  = silhouette_score(X_scaled, customer_df["KMeans_Cluster"])

# Side-by-side PCA scatter
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, col, title in zip(
    axes,
    ["KMeans_Cluster", "Agg_Cluster"],
    [f"K-Means (k={best_k})", f"Agglomerative (k={best_k})"]
):
    for c in range(best_k):
        mask = customer_df[col] == c
        ax.scatter(
            customer_df.loc[mask, "PCA1"],
            customer_df.loc[mask, "PCA2"],
            label=f"Cluster {c}", alpha=0.8, s=70, color=colors[c]
        )
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
plt.tight_layout()
plt.savefig("clustering_comparison.png", dpi=150)
plt.close()
print("Saved: clustering_comparison.png")

# ------------------------------------------------------------------
# 6. SUMMARY
# ------------------------------------------------------------------
print("\n" + "=" * 55)
print("CLUSTERING SUMMARY")
print("=" * 55)
print(f"K-Means Silhouette Score        : {sil_km:.4f}")
print(f"Agglomerative Silhouette Score  : {sil_agg:.4f}")
print(
    "\nInterpretation:\n"
    "  Silhouette close to +1 → well-separated clusters\n"
    "  Each cluster represents a distinct customer segment\n"
    "  (e.g. budget buyers, deal seekers, premium spenders)."
)

# Save labeled customer table
customer_df.drop(columns=["PCA1", "PCA2"]).to_csv("clustering_results.csv", index=False)
print("\nFull labeled table saved: clustering_results.csv")
