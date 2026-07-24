#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 16:06:47 2025

@author: joaopereira
"""

import pandas as pd
import numpy as np
import os

def analyze_binary_results():
    # Load results
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))
    results_df = pd.read_csv(os.path.join(BASE_DATA_DIR, 'output/NB Binary Results.csv'))
    
    # 1. Filter out extremely slow models (optional)
    time_threshold = 600  # e.g., discard models taking >10 mins
    filtered_df = results_df[results_df['execution_time'] <= time_threshold].copy()
    
    # 2. Calculate combined metrics
    filtered_df['weighted_f1'] = (filtered_df['f1_0'] + filtered_df['f1_1']) / 2
    
    # 3. Normalize metrics (0-1 scale)
    metrics = ['precision_0', 'recall_0', 'f1_0', 'precision_1', 'recall_1', 'f1_1', 'accuracy', 'weighted_f1']
    time_metric = 'execution_time'
    
    for metric in metrics:
        filtered_df[f'n_{metric}'] = (filtered_df[metric] - filtered_df[metric].min()) / \
                                   (filtered_df[metric].max() - filtered_df[metric].min())
    
    # Normalize time inversely (shorter times get higher scores)
    filtered_df['n_time'] = 1 - ((filtered_df[time_metric] - filtered_df[time_metric].min()) / \
                           (filtered_df[time_metric].max() - filtered_df[time_metric].min()))
    
    # 4. Weighted scoring
    weights = {
        'n_weighted_f1': 0.4,
        'n_accuracy': 0.3,
        'n_time': 0.2,
        'n_precision_1': 0.05,
        'n_recall_1': 0.05
    }
    
    # Calculate composite score
    filtered_df['composite_score'] = sum(filtered_df[metric] * weight 
                                      for metric, weight in weights.items())
    
    # 5. Get top candidates
    top_models = filtered_df.sort_values(['composite_score'], ascending=False)
    
    # 6. Create preprocessing config string
    top_models['preprocessing'] = top_models.apply(
        lambda x: f"Ratio={x['ratio']}, Train={x['train_split']}, Test={x['test_split']}", axis=1)
    
    # Display results
    print("Top 5 Models by Composite Score:")
    print(top_models[['preprocessing', 'weighted_f1', 'accuracy', 'execution_time', 'composite_score']].head(5))
    
    # Save analyzed results
    output_path = os.path.join(BASE_DATA_DIR, "output/NB_Binary_Analyzed_Results.csv")
    top_models.to_csv(output_path, index=False)
    print(f"\nAnalysis saved to: {output_path}")

if __name__ == '__main__':
    analyze_binary_results()