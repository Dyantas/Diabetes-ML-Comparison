#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 16 00:30:02 2025

@author: joaopereira
"""

import os
import pandas as pd
import numpy as np

# Load results
BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))
results_df = pd.read_csv(os.path.join(BASE_DATA_DIR, 'output/SVM Multiclass Results.csv'))

# 1. Filter out extremely slow models (optional)
time_threshold = 2400  # e.g., discard models taking >30 mins
filtered_df = results_df[results_df['execution_time'] <= time_threshold].copy()

# 2. Calculate macro-average metrics
filtered_df['macro_precision'] = (filtered_df['precision_1'] + filtered_df['precision_2']) / 2
filtered_df['macro_recall'] = (filtered_df['recall_1'] + filtered_df['recall_2']) / 2
filtered_df['macro_f1'] = (filtered_df['f1_score_1'] + filtered_df['f1_score_2']) / 2

# 3. Normalize metrics (0-1 scale)
metrics = ['macro_precision', 'macro_recall', 'macro_f1', 'accuracy']
time_metric = 'execution_time'

for metric in metrics:
    filtered_df[f'n_{metric}'] = (filtered_df[metric] - filtered_df[metric].min()) / \
                               (filtered_df[metric].max() - filtered_df[metric].min())

# Normalize time inversely (shorter times get higher scores)
filtered_df['n_time'] = 1 - ((filtered_df[time_metric] - filtered_df[time_metric].min()) / \
                           (filtered_df[time_metric].max() - filtered_df[time_metric].min()))

# 4. Weighted scoring with time efficiency consideration
weights = {
    'n_macro_precision': 0.2,
    'n_macro_recall': 0.2,
    'n_macro_f1': 0.4,  # Higher weight for F1 as it's often the most important metric
    'n_accuracy': 0.1,
    'n_time': 0.1  # 10% weight to time efficiency
}

# Calculate composite score
filtered_df['composite_score'] = sum(filtered_df[metric] * weight 
                                  for metric, weight in weights.items())

# 5. Time-adjusted macro F1 score (alternative approach)
filtered_df['time_adj_macro_f1'] = filtered_df['macro_f1'] * (1 / np.log1p(filtered_df['execution_time']))

# 6. Get top candidates
top_models = filtered_df.sort_values(['composite_score'], ascending=False)
top_time_adj = filtered_df.sort_values(['time_adj_macro_f1'], ascending=False)

# Display results
print("Top 5 Models by Composite Score:")
print(top_models[['ratio', 'train split', 'test split', 'macro_f1', 'execution_time', 'composite_score']].head(5))

print("\nTop 5 Models by Time-Adjusted Macro F1 Score:")
print(top_time_adj[['ratio', 'train split', 'test split', 'macro_f1', 'execution_time', 'time_adj_macro_f1']].head(5))

# 7. Find the "knee" point for best tradeoff (optional)
sorted_by_time = filtered_df.sort_values('execution_time')
improvement_threshold = 0.01  # 1% improvement threshold

best_tradeoff = None
for i in range(1, len(sorted_by_time)):
    time_increase = sorted_by_time.iloc[i]['execution_time'] - sorted_by_time.iloc[i-1]['execution_time']
    f1_increase = sorted_by_time.iloc[i]['macro_f1'] - sorted_by_time.iloc[i-1]['macro_f1']
    
    if f1_increase/time_increase < improvement_threshold:
        best_tradeoff = sorted_by_time.iloc[i-1]
        break

print("\nBest Tradeoff Model (before diminishing returns):")
print(best_tradeoff[['ratio', 'train split', 'test split', 'macro_f1', 'execution_time']])

