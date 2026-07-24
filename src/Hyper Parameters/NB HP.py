#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 16:16:27 2025

@author: joaopereira
"""

from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV
import pandas as pd
import os


# Load data
directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data/chosen preprocessing/Multiclass"))  # Caminho absoluto
Train_data = os.path.join(directory, "train_data_multiclass.csv")

diabetes = pd.read_csv(Train_data)
X_train = diabetes.drop('Diabetes_012', axis=1)
y_train = diabetes['Diabetes_012']

# Define parameter grid for Naïve Bayes
param_grid = {
    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]  # Smoothing parameter
}

# Grid search
model = GridSearchCV(GaussianNB(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
model.fit(X_train, y_train)

# Best parameters
print("Best params:", model.best_params_)