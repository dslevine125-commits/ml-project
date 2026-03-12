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

target_col = 'cybermetric_2000'
y = pivot_df[target_col].values

# all other benchmarks
feature_cols = [col for col in pivot_df.columns if col not in ['model', target_col]]
X = pivot_df[feature_cols].fillna(0).values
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
print("LOOCV")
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
output_file = 'results/linear_regression_results.csv'
full_results_df.to_csv(output_file, index=False)


# Create visualization
sns.set_style("whitegrid")
plt.figure(figsize=(10, 8))
sns.scatterplot(x=actuals, y=predictions, alpha=0.6, s=100, color='steelblue', edgecolor='black', linewidth=0.5)

min_val = min(actuals.min(), predictions.min())
max_val = max(actuals.max(), predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction', alpha=0.8)


plt.xlabel('Actual Cybermetric 2000 Score', fontsize=12, fontweight='bold')
plt.ylabel('Predicted Cybermetric 2000 Score', fontsize=12, fontweight='bold')
plt.title(f'Linear Regression: Predicted vs Actual\nLOOCV R^2 = {r2:.4f}, RMSE = {rmse:.4f}', 
          fontsize=14, fontweight='bold', pad=20)

plt.legend(fontsize=10, loc='upper left')
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()

output_plot = 'results/linear_regression_visualization.png'
plt.savefig(output_plot, dpi=300, bbox_inches='tight')
print(f"Visualization saved to: {output_plot}")