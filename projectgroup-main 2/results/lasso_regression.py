import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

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
feature_cols = [col for col in pivot_df.columns if col not in ['model', target_col]]
X = pivot_df[feature_cols].values
scaler = MinMaxScaler(feature_range=(0,1))

# LOOCV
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
    lasso = Lasso(alpha=0.01, max_iter=10000)
    lasso.fit(X_train_scaled, y_train)
    y_pred = lasso.predict(X_test_scaled)
    
    predictions.append(y_pred[0])
    actuals.append(y_test[0])

predictions = np.array(predictions)
actuals = np.array(actuals)

# metrics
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

# feature importance
X_all_scaled = scaler.fit_transform(X)
final_lasso = Lasso(alpha=0.01, max_iter=10000)
final_lasso.fit(X_all_scaled, y)

feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': final_lasso.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print(feature_importance.to_string(index=False))

full_results_df = pd.DataFrame({
    'Model': models_list,
    'Actual': actuals,
    'Predicted': predictions,
    'Error': actuals - predictions,
    'Absolute_Error': np.abs(actuals - predictions)
})
output_file = 'results/lasso_regression_results.csv'
full_results_df.to_csv(output_file, index=False)
print(f"Full results saved to: {output_file}")

# create visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# predicted vs actuals
sns.scatterplot(x=actuals, y=predictions, alpha=0.6, s=100, ax=ax1)

min_val = min(actuals.min(), predictions.min())
max_val = max(actuals.max(), predictions.max())
ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

ax1.set_xlabel('Actual cybermetric_2000 Score', fontsize=12, fontweight='bold')
ax1.set_ylabel('Predicted cybermetric_2000 Score', fontsize=12, fontweight='bold')
ax1.set_title(f'Predicted vs Actual Scores\nR² = {r2:.4f}, RMSE = {rmse:.4f}', 
              fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# feat importance
feature_importance_plot = feature_importance.copy()
feature_importance_plot['Coefficient'] = np.abs(feature_importance_plot['Coefficient'])
colors = ['green' if x > 0 else 'red' for x in feature_importance_plot['Coefficient']] # abs should clear 
sns.barplot(data=feature_importance_plot, y='Feature', x='Coefficient', 
            palette=colors, ax=ax2)
ax2.set_xlabel('Absolute Lasso Coefficient', fontsize=12, fontweight='bold')
ax2.set_ylabel('Feature (Benchmark)', fontsize=12, fontweight='bold')
ax2.set_title('Feature Importance', fontsize=14, fontweight='bold')
ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax2.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('results/lasso_regression_visualization.png', dpi=700, bbox_inches='tight')
