import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import re

df = pd.read_csv("results/edited.csv")
df['score_headline_value'] = pd.to_numeric(df['score_headline_value'], errors='coerce')
df.to_csv('edited.csv')

pivot_df = df.pivot_table(
    index='model',
    columns='task_display_name',
    values='score_headline_value',
    aggfunc='first'
)

# Create heatmap
plt.figure(figsize=(16, 12))
sns.heatmap(
    pivot_df,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn', # red yellow grn
    cbar_kws={'label': 'Score'},
    linewidths=0.5,
    linecolor='gray',
    mask=pivot_df.isna()
)

plt.title('Model Performance Heatmap by Task', fontsize=16, pad=20)
plt.xlabel('Task', fontsize=12)
plt.ylabel('Model', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('results/heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
