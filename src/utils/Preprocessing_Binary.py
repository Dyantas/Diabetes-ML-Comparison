#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 16 00:30:02 2025

@author: joaopereira
"""

import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler



def preprocess_data(
    input_path, 
    output_dir, 
    undersample_ratio=3,  # Ratio of majority:minority samples (e.g., 3:1)
    train_size=0.7,       # 70% train
    val_test_split=0.5,   # 50% val, 50% test
    random_state=42
):
    """
    Preprocess data by:
    1. Removing duplicates.
    2. Undersampling the majority class.
    3. Splitting into train/val/test sets.
    
    Args:
        input_path (str): Path to the input CSV file.
        output_dir (str): Directory to save output CSVs.
        undersample_ratio (int): Ratio of majority to minority samples.
        train_size (float): Proportion of data for training.
        val_test_split (float): Proportion of temp data for validation (rest for test).
        random_state (int): Seed for reproducibility.
    """
    # Load data
    df = pd.read_csv(input_path)
    
    # Remove duplicates
    df_no_duplicates = df.drop_duplicates()
    
    # Remove outliers from BMI column
    Q1 = df_no_duplicates['BMI'].quantile(0.25)
    Q3 = df_no_duplicates['BMI'].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Filter out outliers - keep only rows that are NOT outliers
    df_no_outliers = df_no_duplicates[
        (df_no_duplicates['BMI'] >= lower_bound) & 
        (df_no_duplicates['BMI'] <= upper_bound)
    ]
    scaler = MinMaxScaler()
    df_no_outliers.loc[:, 'BMI'] = scaler.fit_transform(df_no_outliers[['BMI']]).flatten()
    
    # Separate majority and minority classes
    df_majority = df_no_outliers[df_no_outliers['Diabetes_binary'] == 0]
    df_minority = df_no_outliers[df_no_outliers['Diabetes_binary'] == 1]
    
    # Downsample majority class
    df_majority_downsampled = resample(
        df_majority,
        replace=False,
        n_samples=undersample_ratio * len(df_minority),
        random_state=random_state
    )
    
    # Combine downsampled majority and minority
    df_downsampled = pd.concat([df_majority_downsampled, df_minority])
    
    # Split into train/val/test
    train_df, temp_df = train_test_split(
        df_downsampled,
        test_size=1 - train_size,
        random_state=random_state,
        stratify=df_downsampled['Diabetes_binary']
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_test_split,
        random_state=random_state,
        stratify=temp_df['Diabetes_binary']
    )
    
    # Save to CSV
    train_df.to_csv(f"{output_dir}/train_data.csv", index=False)
    val_df.to_csv(f"{output_dir}/val_data.csv", index=False)
    test_df.to_csv(f"{output_dir}/test_data.csv", index=False)
    
    print("Preprocessing complete. Files saved to:", output_dir)

# Example usage (if run directly)
if __name__ == "__main__":
    preprocess_data(
        input_path="../../Data/raw/diabetes_binary_health_indicators_BRFSS2015.csv",
        output_dir="../../Data/chosen preprocessing/Binary",
        undersample_ratio=1,
        train_size=0.7,
        val_test_split=0.3
    )