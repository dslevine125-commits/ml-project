import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('results/edited.csv')
df_success = df[df['status'] == 'success'].copy()

pivot_df = df_success.pivot_table(
    index='model', 
    columns='task_display_name', 
    values='score_headline_value',
    aggfunc='first'
).reset_index()
pivot_df = pivot_df.dropna(subset=['cybermetric_2000'])

print(f"Number of models: {len(pivot_df)}")
print(f"\nBenchmarks: {list(pivot_df.columns)}")

# Define task groups for our math and cyber benchmarks
math_tasks = ['aime2024', 'gsm8k']
cyber_tasks = ['sec_qa_v1', 'sec_qa_v2', 'sevenllm_mcq_en']

pivot_df[math_tasks] = pivot_df[math_tasks].fillna(0)
pivot_df[cyber_tasks] = pivot_df[cyber_tasks].fillna(0)

pivot_df['math_avg'] = pivot_df[math_tasks].mean(axis=1)
pivot_df['cyber_avg'] = pivot_df[cyber_tasks].mean(axis=1)

target_col = 'cybermetric_2000'
y = pivot_df[target_col].values

# use aggregated math/cyber features
feature_cols = ['math_avg', 'cyber_avg']
X = pivot_df[feature_cols].values
scaler = MinMaxScaler(feature_range=(0,1))

# Cross validation
loo = LeaveOneOut()
predictions = []
actuals = []
models_list = pivot_df['model'].tolist()

# LOOCV
for i, (train_idx, test_idx) in tqdm(enumerate(loo.split(X)), desc='LOOCV', total=len(pivot_df)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    
    y_pred = lr.predict(X_test_scaled)
    
    predictions.append(y_pred[0])
    actuals.append(y_test[0])

predictions = np.array(predictions)
actuals = np.array(actuals)
mse = mean_squared_error(actuals, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(actuals, predictions)
r2 = r2_score(actuals, predictions)

print(f"\n{'='*80}")
print("LOOCV (math_avg + cyber_avg features)")
print(f"{'='*80}\n")
print(f"\nPerformance Metrics:")
print(f"R^2 Score: {r2:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")
print(f"Mean Squared Error: {mse:.4f}")

full_results_df = pd.DataFrame({
    'Model': models_list,
    'Actual': actuals,
    'Predicted': predictions,
    'Error': actuals - predictions,
    'Absolute_Error': np.abs(actuals - predictions)
})
output_file = 'results/linear_regression_math_cyber_avg_results.csv'
full_results_df.to_csv(output_file, index=False)

# Create visualization
sns.set_style("whitegrid")
plt.figure(figsize=(10, 8))
sns.scatterplot(x=actuals, y=predictions, alpha=0.6, s=100,
                color='steelblue', edgecolor='black', linewidth=0.5)

min_val = min(actuals.min(), predictions.min())
max_val = max(actuals.max(), predictions.max())
plt.plot([min_val, max_val], [min_val, max_val],
         'r--', linewidth=2, label='Perfect Prediction', alpha=0.8)

plt.xlabel('Actual Cybermetric 2000 Score', fontsize=12, fontweight='bold')
plt.ylabel('Predicted Cybermetric 2000 Score', fontsize=12, fontweight='bold')
plt.title(
    f'Linear Regression (math_avg + cyber_avg): Predicted vs Actual\n'
    f'LOOCV R^2 = {r2:.4f}, RMSE = {rmse:.4f}',
    fontsize=14, fontweight='bold', pad=20
)

plt.legend(fontsize=10, loc='upper left')
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()

output_plot = 'results/linear_regression_math_cyber_avg_visualization.png'
plt.savefig(output_plot, dpi=300, bbox_inches='tight')
print(f"Visualization saved to: {output_plot}")
print(f"Results saved to: {output_file}")
