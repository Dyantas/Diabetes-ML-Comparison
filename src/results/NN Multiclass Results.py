#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 16 00:30:02 2025

@author: joaopereira
"""

import pandas as pd
import numpy as np
import ast
import os

def load_and_prepare():
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))
    nn_results = pd.read_csv(os.path.join(BASE_DATA_DIR, 'output/NN Multiclass Results.csv'))
    
    print("Available columns:", nn_results.columns.tolist())
    
    # Clean architecture data
    def clean_arch(arch):
        try:
            if isinstance(arch, str):
                if arch.startswith(('(','[')) and arch.endswith((')',']')):
                    return tuple(ast.literal_eval(arch))
                elif ',' in arch:
                    return tuple(map(int, arch.split(',')))
            return (int(arch),) if str(arch).strip('-').isdigit() else tuple()
        except:
            return tuple()
    
    nn_results['architecture'] = nn_results['hidden_layers'].apply(clean_arch)
    nn_results = nn_results[nn_results['architecture'].apply(len) > 0]
    
    # Add architecture metrics
    nn_results['depth'] = nn_results['architecture'].apply(len)
    nn_results['total_units'] = nn_results['architecture'].apply(sum)
    
    # Create preprocessing config string
    nn_results['preprocessing'] = nn_results.apply(
        lambda x: f"Ratio={x['ratio']}, Train={x['train_split']}, Test={x['test_split']}", axis=1)
    
    # Calculate macro-average metrics
    for metric in ['precision', 'recall', 'f1']:
        cols = [f'{metric}_{i}' for i in [0, 1, 2]]
        nn_results[f'macro_{metric}'] = nn_results[cols].mean(axis=1)
    
    return nn_results

def analyze_and_visualize(df):
    # Normalize metrics (0-1 scale)
    metrics = ['macro_precision', 'macro_recall', 'macro_f1', 'accuracy']
    for metric in metrics:
        df[f'n_{metric}'] = (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
    
    # Normalize time inversely (shorter times get higher scores)
    df['n_time'] = 1 - (np.log1p(df['execution_time']) / np.log1p(df['execution_time'].max()))
    
    # Weighted scoring
    weights = {
        'n_macro_f1': 0.4,
        'n_macro_precision': 0.2,
        'n_macro_recall': 0.2,
        'n_accuracy': 0.1,
        'n_time': 0.1
    }
    
    df['composite_score'] = sum(df[col] * weight for col, weight in weights.items())
    
    # Time-adjusted macro F1 score
    df['time_adj_macro_f1'] = df['macro_f1'] * (1 / np.log1p(df['execution_time']))
    
    return df

def print_detailed_report(df):
    # Get top models by composite score
    top_models = df.sort_values('composite_score', ascending=False).head(5)
    
    print("\n⭐ Top Performing Models (Composite Score):")
    for i, (_, row) in enumerate(top_models.iterrows(), 1):
        print(f"\n#{i}: Architecture: {row['architecture']}")
        print(f"   Preprocessing: {row['preprocessing']}")
        print(f"   Macro F1: {row['macro_f1']:.3f} | Accuracy: {row['accuracy']:.3f}")
        print(f"   Execution Time: {row['execution_time']:.1f}s")
        print(f"   Composite Score: {row['composite_score']:.3f}")
        
        # Print per-class metrics
        print("\n   Per-class metrics:")
        for class_id in [0, 1, 2]:
            print(f"   Class {class_id}:")
            print(f"     Precision: {row[f'precision_{class_id}']:.3f}")
            print(f"     Recall: {row[f'recall_{class_id}']:.3f}")
            print(f"     F1: {row[f'f1_{class_id}']:.3f}")
    
    # Get top models by time-adjusted F1
    top_time_adj = df.sort_values('time_adj_macro_f1', ascending=False).head(3)
    
    print("\n⚡ Top Time-Efficient Models (Time-Adjusted Macro F1):")
    for i, (_, row) in enumerate(top_time_adj.iterrows(), 1):
        print(f"\n#{i}: Architecture: {row['architecture']}")
        print(f"   Preprocessing: {row['preprocessing']}")
        print(f"   Time-Adjusted Macro F1: {row['time_adj_macro_f1']:.3f}")
        print(f"   Execution Time: {row['execution_time']:.1f}s")
    
    # Find best tradeoff point
    sorted_by_time = df.sort_values('execution_time')
    improvement_threshold = 0.01
    
    best_tradeoff = None
    for i in range(1, len(sorted_by_time)):
        time_increase = sorted_by_time.iloc[i]['execution_time'] - sorted_by_time.iloc[i-1]['execution_time']
        f1_increase = sorted_by_time.iloc[i]['macro_f1'] - sorted_by_time.iloc[i-1]['macro_f1']
        
        if f1_increase/time_increase < improvement_threshold:
            best_tradeoff = sorted_by_time.iloc[i-1]
            break
    
    if best_tradeoff is not None:
        print("\n🎯 Best Tradeoff Model (Before Diminishing Returns):")
        print(f"Architecture: {best_tradeoff['architecture']}")
        print(f"Preprocessing: {best_tradeoff['preprocessing']}")
        print(f"Macro F1: {best_tradeoff['macro_f1']:.3f}")
        print(f"Execution Time: {best_tradeoff['execution_time']:.1f}s")

def main():
    try:
        print("Loading and preparing data...")
        df = load_and_prepare()
        
        print("\nAnalyzing and scoring models...")
        scored_df = analyze_and_visualize(df)
        
        print("\nGenerating reports...")
        print_detailed_report(scored_df)
        
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Please verify:")
        print("1. CSV file exists and is not corrupted")
        print("2. File contains required columns")
        print("3. Architecture data is in correct format")

if __name__ == '__main__':
    main()