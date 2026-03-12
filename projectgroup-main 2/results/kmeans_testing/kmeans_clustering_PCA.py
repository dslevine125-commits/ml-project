import os
import warnings
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

# This is PCA -> KMeans -> 2D/3D visualization
warnings.filterwarnings("ignore")
print("running")


def main():
    parser = argparse.ArgumentParser(
        description="PCA + KMeans clustering with optional CLI arguments."
    )
    parser.add_argument(
        "-pca",
        "--pca-components",
        type=int,
        default=None,
        help="Number of PCA components (>= 2). If omitted, prompts interactively.",
    )
    parser.add_argument(
        "-k",
        "--clusters",
        type=int,
        default=None,
        help="Number of KMeans clusters. Use 0 to auto-select via silhouette. "
             "If omitted, prompts interactively.",
    )
    args = parser.parse_args()

    n_components = args.pca_components
    user_k = args.clusters

    if n_components is None or n_components < 2 or user_k is None:
        print("Interactive PCA + KMeans mode.\n")

    if n_components is None or n_components < 2:
        while True:
            try:
                n_components = int(input("Enter number of PCA components (>=2): "))
                if n_components < 2:
                    print("  Please enter an integer >= 2.")
                    continue
                break
            except ValueError:
                print("  Invalid input. Please enter an integer.")

    if user_k is None:
        while True:
            try:
                user_k = int(
                    input(
                        "Enter number of KMeans clusters k "
                        "(0 to auto-select by silhouette): "
                    )
                )
                break
            except ValueError:
                print("  Invalid input. Please enter an integer.")

    #  Data loading & pivot 
    df = pd.read_csv("edited.csv")
    df_success = df[df["status"] == "success"].copy()

    pivot_df = df_success.pivot_table(
        index="model",
        columns="task_display_name",
        values="score_headline_value",
        aggfunc="first",
    ).reset_index()

    target_col = "cybermetric_2000"
    feature_cols = [c for c in pivot_df.columns if c not in ["model", target_col]]

    # Drop rows with missing features or missing target
    pivot_df = pivot_df.dropna(subset=feature_cols + [target_col])

    print(f"Number of models: {len(pivot_df)}")
    print(f"\nColumns in pivot_df: {list(pivot_df.columns)}")

    X = pivot_df[feature_cols].values
    y = pivot_df[target_col].values
    models = pivot_df["model"].tolist()

    #  Scaling 
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)

    #  PCA 
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    explained = pca.explained_variance_ratio_
    cum_explained = explained.cumsum()

    print("\nPCA explained variance ratio per component:")
    for i, (var, cum) in enumerate(zip(explained, cum_explained), start=1):
        print(f"  PC{i}: {var:.4f} (cumulative: {cum:.4f})")

    # Useful for axis labels
    pc1_var = explained[0] * 100 if len(explained) > 0 else 0.0
    pc2_var = explained[1] * 100 if len(explained) > 1 else 0.0
    pc3_var = explained[2] * 100 if len(explained) > 2 else 0.0

    #  Choose k 
    min_k = 2
    max_k = min(8, len(pivot_df) - 1)

    if max_k < min_k:
        raise ValueError(
            f"Not enough models ({len(pivot_df)}) to do clustering with k >= {min_k}."
        )

    silhouette_scores = {}

    if user_k > 0:
        best_k = user_k
        print(f"\nUsing user-specified k = {best_k} for KMeans.")
    else:
        print("\nSearching for best k using silhouette score (on PCA space):")
        best_k = None
        best_silhouette = -1.0

        for k in range(min_k, max_k + 1):
            kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels_temp = kmeans_temp.fit_predict(X_pca)
            sil = silhouette_score(X_pca, labels_temp)
            silhouette_scores[k] = sil
            print(f"  k = {k}: silhouette = {sil:.4f}")
            if sil > best_silhouette:
                best_silhouette = sil
                best_k = k

        print(
            f"\nBest k based on silhouette score: k = {best_k} "
            f"(score = {best_silhouette:.4f})"
        )

    #  Final KMeans 
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca)

    centers_pca = kmeans.cluster_centers_
    centers_pca_2d = centers_pca[:, :2]

    #  Output directory 
    out_dir = f"pca{n_components}_k{best_k}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nAll outputs for this run will be saved under: {out_dir}/")

    #  Cluster DataFrame 
    cluster_df = pd.DataFrame(
        {
            "Model": models,
            "Cluster": cluster_labels,
            target_col: y,
        }
    )
    cluster_df = cluster_df.sort_values(["Cluster", "Model"]).reset_index(drop=True)

    # cluster assignments CSV
    output_csv = os.path.join(out_dir, f"kmeans_cluster_PCA{n_components}_k{best_k}.csv")
    cluster_df.to_csv(output_csv, index=False)
    print(f"\nCluster assignments saved to: {output_csv}")

    print("\nCluster sizes:")
    print(cluster_df["Cluster"].value_counts().sort_index())

    #  PCA cluster plot: 3D if n_components == 3, else 2D 
    pca_plot_file = os.path.join(out_dir, f"kmeans_clusters_PCA{n_components}_k{best_k}.png")

    if n_components == 3:
        # 3D cluster plot
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            X_pca[:, 2],
            c=cluster_labels,
            s=60,
            alpha=0.8,
        )

        centers_pca_3d = centers_pca[:, :3]
        ax.scatter(
            centers_pca_3d[:, 0],
            centers_pca_3d[:, 1],
            centers_pca_3d[:, 2],
            marker="X",
            s=200,
            edgecolor="black",
            linewidth=1.5,
            label="Centroids",
        )

        ax.set_title(
            f"KMeans on 3D PCA-Reduced Features "
            f"(k = {best_k}, n_components = {n_components})",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel(f"PC1 ({pc1_var:.1f}% var)", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"PC2 ({pc2_var:.1f}% var)", fontsize=12, fontweight="bold")
        ax.set_zlabel(f"PC3 ({pc3_var:.1f}% var)", fontsize=12, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(pca_plot_file, dpi=700, bbox_inches="tight")
        plt.close()
        print(f"3D PCA cluster visualization saved to: {pca_plot_file}")
    else:
        # 2D cluster plot (PC1 vs PC2) – unchanged for PCA == 2
        pca_df = pd.DataFrame(
            {
                "PC1": X_pca[:, 0],
                "PC2": X_pca[:, 1],
                "Cluster": cluster_labels,
                "Model": models,
                target_col: y,
            }
        )

        plt.figure(figsize=(10, 8))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Cluster",
            s=60,
            alpha=0.8,
        )

        plt.scatter(
            centers_pca_2d[:, 0],
            centers_pca_2d[:, 1],
            marker="X",
            s=200,
            edgecolor="black",
            linewidth=1.5,
            label="Centroids",
        )

        plt.title(
            f"KMeans on PCA-Reduced Features "
            f"(k = {best_k}, n_components = {n_components})",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel(
            f"Principal Component 1 ({pc1_var:.1f}% var)",
            fontsize=12,
            fontweight="bold",
        )
        plt.ylabel(
            f"Principal Component 2 ({pc2_var:.1f}% var)",
            fontsize=12,
            fontweight="bold",
        )
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(pca_plot_file, dpi=700, bbox_inches="tight")
        plt.close()
        print(f"PCA cluster visualization saved to: {pca_plot_file}")

    #  Target distribution by cluster 
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=cluster_df, x="Cluster", y=target_col)
    sns.stripplot(
        data=cluster_df,
        x="Cluster",
        y=target_col,
        color="black",
        alpha=0.6,
        size=4,
        jitter=True,
    )

    plt.title(
        f"{target_col} Distribution by Cluster "
        f"(k = {best_k}, n_components = {n_components})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Cluster", fontsize=12, fontweight="bold")
    plt.ylabel(target_col, fontsize=12, fontweight="bold")
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    target_dist_file = os.path.join(out_dir, f"kmeans_target_dist_pca{n_components}_k{best_k}.png")
    plt.savefig(target_dist_file, dpi=700, bbox_inches="tight")
    plt.close()
    print(f"Target distribution visualization saved to: {target_dist_file}")

    #  Scree plot (PCA variance) 
    plt.figure(figsize=(8, 6))
    pcs = np.arange(1, len(explained) + 1)

    plt.bar(pcs, explained, alpha=0.7, label="Individual variance")
    plt.plot(pcs, cum_explained, marker="o", linestyle="-", label="Cumulative variance")

    plt.xticks(pcs)
    plt.xlabel("Principal Component", fontsize=12, fontweight="bold")
    plt.ylabel("Explained Variance Ratio", fontsize=12, fontweight="bold")
    plt.title(
        f"Explained Variance by Principal Components (n_components = {n_components})",
        fontsize=14,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    scree_file = os.path.join(out_dir, f"pca{best_k}_variance_scree.png")
    plt.savefig(scree_file, dpi=700, bbox_inches="tight")
    plt.close()
    print(f"PCA variance (scree) plot saved to: {scree_file}")

    #  Silhouette vs k plot (if auto-k used) 
    if silhouette_scores:
        plt.figure(figsize=(8, 6))
        ks = sorted(silhouette_scores.keys())
        sil_values = [silhouette_scores[k] for k in ks]
        plt.plot(ks, sil_values, marker="o")
        plt.xlabel("Number of clusters k", fontsize=12, fontweight="bold")
        plt.ylabel("Silhouette score", fontsize=12, fontweight="bold")
        plt.title(
            f"Silhouette Score vs k (PCA n_components = {n_components})",
            fontsize=14,
            fontweight="bold",
        )
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        sil_file = os.path.join(out_dir, "silhouette_scores.png")
        plt.savefig(sil_file, dpi=700, bbox_inches="tight")
        plt.close()
        print(f"Silhouette score plot saved to: {sil_file}")

    #  PCA colored by target: 3D if n_components == 3, else 2D 
    if n_components == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        sc = ax.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            X_pca[:, 2],
            c=y,
            s=60,
            alpha=0.8,
        )
        cbar = plt.colorbar(sc, ax=ax, pad=0.1)
        cbar.set_label(target_col)

        ax.set_title(
            f"PCA (PC1, PC2, PC3) colored by {target_col} "
            f"(k = {best_k}, n_components = {n_components})",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel(f"PC1 ({pc1_var:.1f}% var)", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"PC2 ({pc2_var:.1f}% var)", fontsize=12, fontweight="bold")
        ax.set_zlabel(f"PC3 ({pc3_var:.1f}% var)", fontsize=12, fontweight="bold")
        plt.tight_layout()

        target_pca_file = os.path.join(
            out_dir, f"pca{best_k}_PC_colored_by_{target_col}.png"
        )
        plt.savefig(target_pca_file, dpi=700, bbox_inches="tight")
        plt.close()
        print(f"3D PCA target-colored scatter saved to: {target_pca_file}")
    else:
        plt.figure(figsize=(10, 8))
        sc = plt.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            c=y,
            s=60,
            alpha=0.8,
        )
        plt.colorbar(sc, label=target_col)

        plt.title(
            f"PCA (PC1 vs PC2) colored by {target_col} "
            f"(k = {best_k}, n_components = {n_components})",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel(
            f"Principal Component 1 ({pc1_var:.1f}% var)",
            fontsize=12,
            fontweight="bold",
        )
        plt.ylabel(
            f"Principal Component 2 ({pc2_var:.1f}% var)",
            fontsize=12,
            fontweight="bold",
        )
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        target_pca_file = os.path.join(
            out_dir, f"pca_PC{n_components}_colored_by_{target_col}.png"
        )
        plt.savefig(target_pca_file, dpi=700, bbox_inches="tight")
        plt.close()
        print(f"PCA target-colored scatter saved to: {target_pca_file}")


if __name__ == "__main__":
    main()
