#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 18:16:21 2025

@author: joaopereira
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, recall_score, f1_score
import os
import pandas as pd


directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data/chosen preprocessing/Binary"))  # Caminho absoluto
Train_data = os.path.join(directory, "train_data.csv")
Test_data = os.path.join(directory, "test_data.csv")
Validation_data = os.path.join(directory, "val_data.csv")


diabetes = pd.read_csv(Train_data)
X_train = diabetes.drop('Diabetes_binary', axis=1)
y_train = diabetes['Diabetes_binary']
diabetes = pd.read_csv(Test_data)
X_test = diabetes.drop('Diabetes_binary', axis=1)
y_test = diabetes['Diabetes_binary']
diabetes = pd.read_csv(Validation_data)
X_val = diabetes.drop('Diabetes_binary', axis=1)
y_val = diabetes['Diabetes_binary']

models = {
    "SVM": SVC(C=1, kernel='linear', gamma='scale', degree=2, random_state=42),
    "Neural Network": MLPClassifier(
        hidden_layer_sizes=(100,),
        batch_size=64,
        learning_rate_init=0.01,
        max_iter=1000,
        random_state=42
    ),
    "Naive Bayes": GaussianNB(var_smoothing=1e-09)
}


# Treinar e avaliar cada modelo
results = pd.DataFrame()
for name, model in models.items():
    # Treinar (usar dados padronizados, exceto para Naive Bayes)
    if name != "Naive Bayes":
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    else:
        model.fit(X_train, y_train)  # Naive Bayes sem padronização
        y_pred = model.predict(X_test)

    # Calcular métricas no teste
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    result_dict = {
        "Model": name,
        "Accuracy": accuracy,
        "Recall": recall,
        "F1-Score": f1
    }
    result_df = pd.DataFrame([result_dict])
    results = pd.concat([results, result_df], ignore_index=True)
    

# Exibir resultados
print("Comparação de modelos (métricas no conjunto de TESTE):")
print("{:<20} {:<10} {:<10} {:<10}".format("Model", "Accuracy", "Recall", "F1-Score"))
for _, row in results.iterrows():
    print("{:<20} {:<10.4f} {:<10.4f} {:<10.4f}".format(
        row["Model"], row["Accuracy"], row["Recall"], row["F1-Score"]
    ))

results.to_csv('../../Data/results/All Models Binary Results.csv', index=False)

import matplotlib.pyplot as plt
import seaborn as sns

# Melt the DataFrame for easier plotting
melted_results = results.melt(id_vars="Model", var_name="Metric", value_name="Score")

# Plot
plt.figure(figsize=(12, 6))
sns.barplot(data=melted_results, x="Model", y="Score", hue="Metric", palette="viridis")
plt.title("Model Performance Comparison (Test Set)")
plt.ylim(0, 1)  # Since metrics are between 0 and 1
plt.xticks(rotation=45)
plt.legend(loc="lower right")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('../../Data/results/model_comparison_barplot.png', dpi=300)
plt.show()

