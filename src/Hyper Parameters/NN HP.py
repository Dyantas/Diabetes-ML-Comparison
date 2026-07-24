#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 17:46:27 2025

@author: joaopereira
"""

import tensorflow as tf
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from sklearn.model_selection import GridSearchCV
import numpy as np
import pandas as pd
import os

def build_model(hidden_units=50, learning_rate=0.001, dropout_rate=0.0):
    """Build and compile the model with proper input specification"""
    model = Sequential([
        Input(shape=(X_train.shape[1],)),  # Explicit Input layer
        Dense(hidden_units, activation='relu'),  # Removed input_shape from here
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# Data preparation
directory= os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data/chosen preprocessing/Binary"))  # Caminho absoluto
directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data/chosen preprocessing/Multiclass"))  # Caminho absoluto
Train_data = os.path.join(directory, "train_data_multiclass.csv")

diabetes = pd.read_csv(Train_data)
X_train = diabetes.drop('Diabetes_012', axis=1)
y_train = diabetes['Diabetes_012']

# Model configuration
model = KerasClassifier(
    model=build_model,
    hidden_units=50,
    learning_rate=0.001,
    dropout_rate=0.0,
    epochs=50,
    batch_size=64,
    verbose=1
)

# Parameter grid
param_grid = {
    'model__hidden_units': [50, 100],
    'model__learning_rate': [0.001, 0.01],
    'batch_size': [64,128]
}

# Grid search
search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=2,
    scoring='accuracy',
    n_jobs=1
)

search.fit(X_train, y_train)
print("Best params:", search.best_params_)