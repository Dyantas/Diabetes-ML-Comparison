#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 16:08:43 2025

@author: joaopereira
"""

import pandas as pd
import numpy as np
import os

def analyze_multiclass_results():
    # Load results
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))
    results_df = pd.read_csv(os.path.join(BASE_DATA_DIR, 'output/NB Multiclass Results.csv'))
    
    # 1. Filter out extremely slow models
    time_threshold = 600  # e.g., discard models taking >10 mins
    filtered_df = results_df[results_df['execution_time'] <= time_threshold].copy()
    
    # 2. Calculate macro-average metrics
    filtered_df['macro_precision'] = (filtered_df['precision_0'] + filtered_df['precision_1'] + filtered_df['precision_2']) / 3
    filtered_df['macro_recall'] = (filtered_df['recall_0'] + filtered_df['recall_1'] + filtered_df['recall_2']) / 3
    filtered_df['macro_f1'] = (filtered_df['f1_0'] + filtered_df['f1_1'] + filtered_df['f1_2']) / 3
    
    # 3. Normalize metrics (0-1 scale)
    metrics = ['macro_precision', 'macro_recall', 'macro_f1', 'accuracy']
    time_metric = 'execution_time'
    
    for metric in metrics:
        filtered_df[f'n_{metric}'] = (filtered_df[metric] - filtered_df[metric].min()) / \
                                   (filtered_df[metric].max() - filtered_df[metric].min())
    
    # Normalize time inversely
    filtered_df['n_time'] = 1 - ((filtered_df[time_metric] - filtered_df[time_metric].min()) / \
                           (filtered_df[time_metric].max() - filtered_df[time_metric].min()))
    
    # 4. Weighted scoring
    weights = {
        'n_macro_f1': 0.5,
        'n_accuracy': 0.2,
        'n_macro_precision': 0.15,
        'n_macro_recall': 0.15
    }
    
    # Calculate composite score
    filtered_df['composite_score'] = sum(filtered_df[metric] * weight 
                                      for metric, weight in weights.items())
    
    # 5. Time-adjusted macro F1 score
    filtered_df['time_adj_macro_f1'] = filtered_df['macro_f1'] * (1 / np.log1p(filtered_df['execution_time']))
    
    # 6. Get top candidates
    top_models = filtered_df.sort_values(['composite_score'], ascending=False)
    top_time_adj = filtered_df.sort_values(['time_adj_macro_f1'], ascending=False)
    
    # Create preprocessing config string
    top_models['preprocessing'] = top_models.apply(
        lambda x: f"Ratio={x['ratio']}, Train={x['train_split']}, Test={x['test_split']}", axis=1)
    
    # Display results
    print("Top 5 Models by Composite Score:")
    print(top_models[['preprocessing', 'macro_f1', 'accuracy', 'execution_time', 'composite_score']].head(5))
    
    print("\nTop 5 Models by Time-Adjusted Macro F1 Score:")
    print(top_time_adj[['preprocessing', 'macro_f1', 'execution_time', 'time_adj_macro_f1']].head(5))
    


if __name__ == '__main__':
    analyze_multiclass_results()