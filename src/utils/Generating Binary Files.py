#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 16 01:25:52 2025

@author: joaopereira
"""
from itertools import product
from Preprocessing_Binary import preprocess_data
import os

# Define parameter ranges
undersample_ratios = [1, 2, 3]
train_sizes = [0.7, 0.8]
val_test_splits = [0.3, 0.5]

# Generate all combinations
configurations = [
    {"undersample_ratio": r, "train_size": t, "val_test_split": v}
    for r, t, v in product(undersample_ratios, train_sizes, val_test_splits)
]

# Now run with all combinations
for i, config in enumerate(configurations):
    print(f"Experiment {i}: {config}")
    
    input_path = "../../Data/raw/diabetes_binary_health_indicators_BRFSS2015.csv"
    output_dir = f"../../Data/input/exp_{i}"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    preprocess_data(
        input_path=input_path,
        output_dir=output_dir,
        undersample_ratio=config["undersample_ratio"],
        train_size=config["train_size"],
        val_test_split=config["val_test_split"]
    )