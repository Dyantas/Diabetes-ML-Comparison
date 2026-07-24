#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 18:59:21 2025

@author: joaopereira
"""

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (f1_score, recall_score, 
                            confusion_matrix, cohen_kappa_score)
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


directory = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../Data/chosen preprocessing/Multiclass"))  # Caminho absoluto
Train_data = os.path.join(directory, "train_data_multiclass.csv")
Test_data = os.path.join(directory, "test_data_multiclass.csv")
Validation_data = os.path.join(directory, "val_data_multiclass.csv")


diabetes = pd.read_csv(Train_data)
X_train = diabetes.drop('Diabetes_012', axis=1)
y_train = diabetes['Diabetes_012']
diabetes = pd.read_csv(Test_data)
X_test = diabetes.drop('Diabetes_012', axis=1)
y_test = diabetes['Diabetes_012']
diabetes = pd.read_csv(Validation_data)
X_val = diabetes.drop('Diabetes_012', axis=1)
y_val = diabetes['Diabetes_012']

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


#train and evaluate each model
results = pd.DataFrame()
conf_matrices = {}

for name, model in models.items():
    # Train model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Calculate metrics
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_recall = recall_score(y_test, y_pred, average='weighted')
    kappa = cohen_kappa_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    # store results
    result_dict = {
        "Model": name,
        "Macro F1-Score": macro_f1,
        "Weighted Recall": weighted_recall,
        "Cohen's Kappa": kappa
    }
    result_df = pd.DataFrame([result_dict])
    results = pd.concat([results, result_df], ignore_index=True)
    
    # store confusion matrices
    conf_matrices[name] = conf_matrix
    

# show results
print("Comparação de modelos (métricas no conjunto de TESTE):")
print("{:<20} {:<15} {:<15} {:<15}".format("Model", "Macro F1-Score", "Weighted Recall", "Cohen's Kappa"))
for _, row in results.iterrows():
    print("{:<20} {:<15.4f} {:<15.4f} {:<15.4f}".format(
        row["Model"], row["Macro F1-Score"], row["Weighted Recall"], row["Cohen's Kappa"]
    ))

# save resultados
results.to_csv('../../Data/results/All Models Multiclass Results.csv', index=False)

# Plotting comparative metrics
plt.figure(figsize=(12, 6))
melted_results = results.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(data=melted_results, x="Model", y="Score", hue="Metric", palette="viridis")
plt.title("Model Performance Comparison (Test Set)")
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.legend(loc="lower right")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('../../Data/results/multiclass_model_comparison_barplot.png', dpi=300)
plt.show()

# Plotting confusion matrices
class_names = ['No Diabetes', 'Prediabetic', 'Diabetic']
for name, matrix in conf_matrices.items():
    plt.figure(figsize=(6, 6))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'../../Data/results/confusion_matrix_{name.lower().replace(" ", "_")}.png', dpi=300)
    plt.show()