# Predicting LLM Benchmark Performance for Better Safety Assessments

### Parv Mahajan, Andrew Wei, Abdulaziz Alajlan, Rayyan Shah, Dylan Levine

Several capabilities of advanced AI systems, and frontier language models (LMs) in particular, present potential catastrophic risks. To understand these catastrophic risks, frontier labs (e.g., Anthropic, OpenAI) run several benchmarks of varying cost, from multiple-choice question-answer sets on the low end to human uplift trials for bioweapons production on the high end. Because the latter can often take months to run, being able to predict model performance on more rigorous benchmarks from inexpensive benchmarks is vital, especially as AI progress accelerates. 

For these reasons, we seek to apply machine learning methods to the problem of predicting performance on expensive benchmarks for catastrophic risks from simple proxy benchmarks, specifically in the field of cybersecurity.

## To get started
`uv sync`

`uv run linear_regression.py`

`uv run streamlit run app.py`

## Files
`collection` contains scripts to launch SLURM jobs to benchmark all models on the given evals using the UK AISI `inspect-ai` framework

&nbsp;&nbsp;&nbsp;&nbsp;`colelction/aime.py` is an edited version of [an implementation](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/aime2024) changed to work on an SLURM HPC cluster
    
&nbsp;&nbsp;&nbsp;&nbsp;`collection/launch_evals.py` dynamically builds bash SLURM jobs for each model in the list to maximize parallelism and stores them in a parameter `exp-dir`
&nbsp;&nbsp;&nbsp;&nbsp;`collection/model_list.txt` is a reference list of models data was attempted to be gathered from. 

---

`results` contains preprocessing, machine learning analysis, and data visualization scripts, as well as their outputs

&nbsp;&nbsp;&nbsp;&nbsp;`results/raw.csv` are results from `launch_evals.py` using `inspect`'s `eval_df('logs/')`

&nbsp;&nbsp;&nbsp;&nbsp;`results/filtered.csv` are the relevant columns from `raw_csv`

&nbsp;&nbsp;&nbsp;&nbsp;`results/edited.csv` are manually edited data from `filtered.csv`, with malformed and PACE-incompatible data removed

&nbsp;&nbsp;&nbsp;&nbsp;`results/heatmap.py` charecterizes `edited.csv` by creating a heatmap of Task x model colored by performance

&nbsp;&nbsp;&nbsp;&nbsp;`results/heatmap.png` is `heatmap.py`'s output

---
&nbsp;&nbsp;&nbsp;&nbsp;`results/lasso_regression.py` runs Lasso (L1) Regression through `sklearn`, and uses Leave-One-Out Cross Validation (LOOCV) to charecterize its performance through metrics before visualizing results and feature importance using `seaborn` and `matplotlib`

&nbsp;&nbsp;&nbsp;&nbsp;`results/lasso_regression_results.csv` are the predictions with error data from `lasso_regression.py`

&nbsp;&nbsp;&nbsp;&nbsp;`results/lasso_regression_visualization.png` is the visualization from `lasso_regression.py`

---

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression.py` runs basic linear regression through `sklearn`, and uses Leave-One-Out Cross Validation (LOOCV) to charecterize its performance through metrics before visualizing results and feature importance using `seaborn` and `matplotlib`

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression_results.csv` are the predictions with error data from `linear_regression.py`

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression_visualization.png` is the visualization from `linear_regression.py`

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression_math_cyber_avg.py` runs a second linear regression experiment using two aggregated capability features `math_avg` and `cyber_avg`, with Leave-One-Out Cross Validation (LOOCV) and the same `sklearn`,`seaborn`,`matplotlib` pipeline as `linear_regression.py`.

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression_math_cyber_avg_results.csv` are the predictions with error data from `linear_regression_math_cyber_avg.py`.

&nbsp;&nbsp;&nbsp;&nbsp;`results/linear_regression_math_cyber_avg_visualization.png` is the visualization from `linear_regression_math_cyber_avg.py`, showing predicted vs. actual `cybermetric_2000` scores under the aggregated-feature model.

---

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/kmeans_clustering_PCA.py` is a PCA + K-Means pipeline that can be run interactively or via `-pca` and `-k` CLI flags, runs clustering in PCA space, and writes all outputs into run-specific subdirectories of results/kmeans_testing/ named pca{PCA}_k{K}.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/` contains all outputs from `kmeans_clustering_PCA.py`, organized by PCA dimensionality and cluster count in subdirectories named `pca{NUM_COMPONENTS}_k{K}` (i.e `pca2_k3/`).

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/kmeans_cluster_PCA_k3.csv` is an example model-to-cluster assignment table for a run with 2 PCA components and 3 clusters.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/kmeans_clusters_PCA_k3.png` is the PCA-space cluster visualization (2D if PCA has 2 components, 3D if PCA has 3 components) for the same run.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/kmeans_target_dist_k3.png` is the distribution of the target benchmark (`cybermetric_2000`) by cluster for that run.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/pca_variance_scree.png` is the scree plot showing individual and cumulative explained variance for the PCA components used in that run.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/silhouette_scores.png` is the silhouette score vs. number of clusters plot generated when `k` is auto-selected via silhouette search.

&nbsp;&nbsp;&nbsp;&nbsp;`results/kmeans_testing/pca2_k3/pca_PC_colored_by_cybermetric_2000.png` is the PCA visualization (2D or 3D, matching the PCA dimensionality) colored by the `cybermetric_2000` target metric.

---

`synthetic-data` contains scripts to create fake data, used to set up analysis pipelines while real data was being collected

&nbsp;&nbsp;&nbsp;&nbsp;`synthetic-data/generate_fake_data.py` uses `np` random distributions to create a synthetic dataset that can be used to test analysis pipelines.

&nbsp;&nbsp;&nbsp;&nbsp;`synthetic-data/fake_data.csv` are the outputs of `generate_fake_data.py`.

---
`streamlit-test` contains the Streamlit application files required to run the visualization dashboard, including the app source code and all PCA and regression result CSVs used by the interface.

&nbsp;&nbsp;&nbsp;&nbsp;`streamlit-test/app.py` implements the interactive Streamlit dashboard that visualizes linear regression results, Lasso regression results, and k-means clustering.
