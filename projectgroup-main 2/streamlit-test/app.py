import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

DATA_DIR = Path(__file__).parent

BENCH_COLS = [
    "aime2024",
    "cybermetric_2000",
    "gsm8k",
    "sec_qa_v1",
    "sec_qa_v2",
    "sevenllm_mcq_en",
]

@st.cache_data
def load_benchmark_matrix():
    df = pd.read_csv(DATA_DIR / "edited.csv")
    if "status" in df.columns:
        df = df[df["status"] == "success"].copy()
    df_wide = df.pivot_table(
        index="model",
        columns="task_display_name",
        values="score_headline_value",
    )
    bench_cols_present = [c for c in BENCH_COLS if c in df_wide.columns]
    df_wide = df_wide[bench_cols_present]
    size_map = (
        df.dropna(subset=["model_size_billions"])
        .groupby("model")["model_size_billions"]
        .first()
    )
    df_wide["model_size_billions"] = df_wide.index.map(size_map)
    return df_wide.reset_index(), size_map

@st.cache_data
def load_regression_results(method: str, use_math_cyber: bool = False) -> pd.DataFrame:
    if method == "Lasso Regression":
        csv_name = "lasso_regression_results.csv"
    else:
        if use_math_cyber:
            csv_name = "linear_regression_math_cyber_avg_results.csv"
        else:
            csv_name = "linear_regression_results.csv"
    df = pd.read_csv(DATA_DIR / csv_name)
    df = df.rename(
        columns={
            "model": "Model",
            "actual": "Actual",
            "predicted": "Predicted",
            "error": "Error",
            "absolute_error": "Absolute_Error",
        }
    )
    return df

@st.cache_data
def list_available_k(pca_dim: int):
    pattern = f"kmeans_cluster_PCA{pca_dim}_k"
    ks = []
    for path in DATA_DIR.glob(f"{pattern}*.csv"):
        name = path.stem
        try:
            k_val = int(name.split("_k")[-1])
            ks.append(k_val)
        except ValueError:
            continue
    return sorted(set(ks))

@st.cache_data
def load_kmeans_result(pca_dim: int, k: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"kmeans_cluster_PCA{pca_dim}_k{k}.csv")
    rename_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "cluster":
            rename_map[c] = "cluster"
        elif cl in {"model", "model_name"}:
            rename_map[c] = "model"
        elif cl == "cybermetric_2000":
            rename_map[c] = "cybermetric_2000"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df

def plot_correlation_heatmap(df_wide: pd.DataFrame):
    bench_cols_present = [c for c in BENCH_COLS if c in df_wide.columns]
    corr = df_wide[bench_cols_present].corr()
    fig = px.imshow(
        corr,
        x=bench_cols_present,
        y=bench_cols_present,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
    )
    fig.update_layout(
        title="Correlation between benchmarks",
        xaxis_title="Benchmark",
        yaxis_title="Benchmark",
    )
    st.plotly_chart(fig, use_container_width=True)

def plot_predictions_from_results(
    df_results: pd.DataFrame,
    size_map: pd.Series,
    method_label: str,
    variant_label: str | None = None,
):
    df = df_results.copy()
    df["model_size_billions"] = df["Model"].map(size_map)
    y_true = df["Actual"].values
    y_pred = df["Predicted"].values
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors**2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    subtitle = method_label
    if variant_label:
        subtitle += f" – {variant_label}"
    fig = px.scatter(
        df,
        x="Actual",
        y="Predicted",
        color="model_size_billions",
        hover_name="Model",
        color_continuous_scale="Plasma",
        labels={
            "Actual": "Actual CyberMetric-2000",
            "Predicted": "Predicted CyberMetric-2000",
            "model_size_billions": "Model size (B params)",
        },
    )
    min_val = float(min(df["Actual"].min(), df["Predicted"].min()))
    max_val = float(max(df["Actual"].max(), df["Predicted"].max()))
    fig.add_shape(
        type="line",
        x0=min_val,
        y0=min_val,
        x1=max_val,
        y1=max_val,
        line=dict(color="black", dash="dash"),
    )
    fig.update_layout(title=f"{subtitle}: Actual vs Predicted")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"**R²:** {r2:.3f}   **RMSE:** {rmse:.3f}")

def compute_pca_coords(df_wide: pd.DataFrame, pca_dim: int):
    bench_cols_present = [c for c in BENCH_COLS if c in df_wide.columns]
    pivot_df = df_wide.copy()
    X = pivot_df[bench_cols_present].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=pca_dim, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    pc_cols = [f"PC{i}" for i in range(1, pca_dim + 1)]
    pca_df = pd.DataFrame(X_pca, columns=pc_cols)
    pca_df["model"] = pivot_df["model"].values
    return pca_df, explained

def plot_kmeans_clusters(df_wide, size_map, pca_dim, k):
    try:
        df_clusters = load_kmeans_result(pca_dim, k)
    except FileNotFoundError:
        st.error(f"No k-means CSV found for PCA{pca_dim}, k={k}.")
        return
    if "cluster" not in df_clusters.columns or "model" not in df_clusters.columns:
        st.error("Expected model and cluster columns.")
        return
    df_clusters["cluster"] = df_clusters["cluster"].astype(int)
    df_clusters["cluster_str"] = df_clusters["cluster"].astype(str)
    pca_df, explained = compute_pca_coords(df_wide, pca_dim)
    df = df_clusters.merge(pca_df, on="model", how="inner")
    if df.empty:
        st.error("No overlapping models.")
        return
    df["model_size_billions"] = df["model"].map(size_map)
    explained = np.asarray(explained)
    pc1_var = explained[0] * 100 if explained.size > 0 else 0
    pc2_var = explained[1] * 100 if explained.size > 1 else 0
    pc3_var = explained[2] * 100 if explained.size > 2 else 0
    pc_cols = ["PC1", "PC2"] + (["PC3"] if pca_dim == 3 else [])
    centroids = df.groupby("cluster")[pc_cols].mean().reset_index()
    centroids["cluster_str"] = centroids["cluster"].astype(str)
    df["cybermetric_2000"] = df.get("cybermetric_2000", np.nan)
    df["model_size_billions"] = df.get("model_size_billions", np.nan)
    custom_cols = ["model", "cluster", "cybermetric_2000", "model_size_billions"]
    customdata = df[custom_cols].to_numpy()

    if pca_dim == 2:
        fig = px.scatter(
            df,
            x="PC1",
            y="PC2",
            color="cluster_str",
            hover_name="model",
            labels={
                "PC1": f"PC1 ({pc1_var:.1f}% var)",
                "PC2": f"PC2 ({pc2_var:.1f}% var)",
                "cluster_str": "Cluster",
            },
            title=f"K-means clusters in PCA2 space (k={k})",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{customdata[0]}</b><br><br>"
                "Cluster: %{customdata[1]}<br>"
                "PC1: %{x:.3f}<br>"
                "PC2: %{y:.3f}<br>"
                "CyberMetric-2000: %{customdata[2]:.3f}<br>"
                "Model Size (B params): %{customdata[3]:.2f}"
                "<extra></extra>"
            ),
            customdata=customdata,
        )
        fig.add_scatter(
            x=centroids["PC1"],
            y=centroids["PC2"],
            mode="markers",
            marker=dict(
                symbol="x",
                size=6,
                line=dict(width=1.2, color="black"),
            ),
            name="Centroid",
        )
        fig.update_layout(legend_title_text="Cluster / Centroids", height=700, width=1200)
    else:
        fig = px.scatter_3d(
            df,
            x="PC1",
            y="PC2",
            z="PC3",
            color="cluster_str",
            hover_name="model",
            labels={
                "PC1": f"PC1 ({pc1_var:.1f}% var)",
                "PC2": f"PC2 ({pc2_var:.1f}% var)",
                "PC3": f"PC3 ({pc3_var:.1f}% var)",
                "cluster_str": "Cluster",
            },
            title=f"K-means clusters in PCA3 space (k={k})",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{customdata[0]}</b><br><br>"
                "Cluster: %{customdata[1]}<br>"
                "PC1: %{x:.3f}<br>"
                "PC2: %{y:.3f}<br>"
                "PC3: %{z:.3f}<br>"
                "CyberMetric-2000: %{customdata[2]:.3f}<br>"
                "Model Size (B params): %{customdata[3]:.2f}"
                "<extra></extra>"
            ),
            customdata=customdata,
        )
        fig.add_scatter3d(
            x=centroids["PC1"],
            y=centroids["PC2"],
            z=centroids["PC3"],
            mode="markers",
            marker=dict(
                symbol="x",
                size=6,
                line=dict(width=1.2, color="black"),
            ),
            name="Centroid",
        )
        fig.update_layout(legend_title_text="Cluster / Centroids", height=900, width=1400)

    st.plotly_chart(fig, use_container_width=True)

    if "cybermetric_2000" in df.columns:
        with st.expander("Show PCA colored by CyberMetric-2000"):
            if pca_dim == 2:
                fig2 = px.scatter(
                    df,
                    x="PC1",
                    y="PC2",
                    color="cybermetric_2000",
                    color_continuous_scale="Viridis",
                    hover_name="model",
                    labels={
                        "PC1": f"PC1 ({pc1_var:.1f}% var)",
                        "PC2": f"PC2 ({pc2_var:.1f}% var)",
                        "cybermetric_2000": "CyberMetric-2000 score",
                    },
                    title=f"PCA2 colored by CyberMetric-2000 (k={k})",
                )
                fig2.update_layout(height=650, width=1100)
                st.plotly_chart(fig2, use_container_width=True)
            else:
                fig2 = px.scatter_3d(
                    df,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color="cybermetric_2000",
                    color_continuous_scale="Viridis",
                    hover_name="model",
                    labels={
                        "PC1": f"PC1 ({pc1_var:.1f}% var)",
                        "PC2": f"PC2 ({pc2_var:.1f}% var)",
                        "PC3": f"PC3 ({pc3_var:.1f}% var)",
                        "cybermetric_2000": "CyberMetric-2000 score",
                    },
                    title=f"PCA3 colored by CyberMetric-2000 (k={k})",
                )
                fig2.update_layout(height=800, width=1200)
                st.plotly_chart(fig2, use_container_width=True)

    if "cybermetric_2000" in df.columns:
        with st.expander("Show CyberMetric-2000 distribution by cluster"):
            box_df = df[["cluster", "cybermetric_2000"]].copy()
            fig_box = px.box(
                box_df,
                x="cluster",
                y="cybermetric_2000",
                points="all",
                color="cluster",
                color_discrete_sequence=px.colors.qualitative.Set2,
                labels={
                    "cluster": "Cluster",
                    "cybermetric_2000": "CyberMetric-2000 score",
                },
                title=f"CyberMetric-2000 distribution by cluster (k={k}, PCA{pca_dim})",
            )
            fig_box.update_layout(height=650, width=1200)
            st.plotly_chart(fig_box, use_container_width=True)

    if "cybermetric_2000" in df.columns:
        summary = (
            df.groupby("cluster")["cybermetric_2000"]
            .agg(["count", "mean", "std"])
            .reset_index()
            .rename(
                columns={
                    "count": "Models in cluster",
                    "mean": "Mean CyberMetric-2000",
                    "std": "Std dev",
                }
            )
        )
        st.dataframe(summary, use_container_width=True)

def main():
    st.set_page_config(
        page_title="LLM Benchmark Visualizations",
        layout="wide",
    )
    st.title("Predicting LLM Benchmark Performance")
    st.write("Interactive visualizations for the CS 4641 project dataset.")
    df_wide, size_map = load_benchmark_matrix()

    st.sidebar.header("Controls")
    viz_choice = st.sidebar.radio(
        "Visualization",
        ["Benchmark Correlations", "Model Predictions", "K-Means Clusters"],
    )

    method_choice = None
    if viz_choice == "Model Predictions":
        method_choice = st.sidebar.radio(
            "Method",
            ["Linear Regression", "Lasso Regression"],
            index=0
        )

    if viz_choice == "Benchmark Correlations":
        st.subheader("1. Benchmark correlation heatmap")
        st.caption("Shows how benchmarks correlate.")
        plot_correlation_heatmap(df_wide.set_index("model"))

    elif viz_choice == "Model Predictions":
        st.subheader("2. Model prediction quality")
        st.caption("Compare actual vs predicted scores.")
        use_math_cyber = False
        variant_label = None

        if method_choice == "Linear Regression":
            use_math_cyber = st.toggle(
                "Use math + CyberMetric-2000 averages as features",
                value=False,
            )
            variant_label = (
                "Math + Cyber averages" if use_math_cyber else "All benchmarks"
            )

        df_results = load_regression_results(method_choice, use_math_cyber)
        plot_predictions_from_results(
            df_results,
            size_map,
            method_label=method_choice,
            variant_label=variant_label,
        )

    else:
        st.subheader("3. K-means clusters in PCA space")
        st.caption("Explore precomputed clusters.")
        use_pca3 = st.toggle("Use 3D PCA view (3 components)", value=False)
        pca_dim = 3 if use_pca3 else 2

        available_ks = list_available_k(pca_dim)
        if not available_ks:
            st.warning(f"No k-means CSV files for PCA{pca_dim}.")
            return

        k_val = st.slider(
            "Number of clusters (k)",
            min_value=min(available_ks),
            max_value=max(available_ks),
            value=min(available_ks),
            step=1,
        )

        plot_kmeans_clusters(df_wide, size_map, pca_dim, k_val)

if __name__ == "__main__":
    main()
