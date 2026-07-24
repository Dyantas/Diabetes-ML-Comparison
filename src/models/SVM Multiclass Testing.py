#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 16 00:30:02 2025

@author: joaopereira
"""

import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import os
import time

def pipeline(Train_data,
             Test_data,
             b):
    
    start_time = time.time()
    
    diabetes = pd.read_csv(Train_data)
    X_train = diabetes.drop('Diabetes_012', axis=1)
    y_train = diabetes['Diabetes_012']
    diabetes = pd.read_csv(Test_data)
    X_test = diabetes.drop('Diabetes_012', axis=1)
    y_test = diabetes['Diabetes_012']

    linear_svc = SVC(kernel='linear', C=b)
    linear_svc.fit(X_train, y_train)
    
    y_pred = linear_svc.predict(X_test)
    print("Linear SVM (Hard Margin) Performance:")
    print(classification_report(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Prediabetes', 'Diabetes']))
    
    execution_time = time.time() - start_time
    print(f"Execution time: {execution_time:.2f} seconds")
    
    return classification_report(y_test, y_pred, output_dict=True), accuracy_score(y_test, y_pred), execution_time

def check_data_loading(path):
    try:
        start = time.time()
        df = pd.read_csv(path)
        print(f"Successfully loaded {path}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns}")
        print(f"Time taken: {time.time()-start:.2f}s\n")
        return True
    except Exception as e:
        print(f"Failed loading {path}")
        print(f"Error: {str(e)}\n")
        return False

if __name__ == '__main__':
    data = {
            "ratio",
            "train split"
            "test split"
            
        } 
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))  # Caminho absoluto

    dicio = {0:[1,0.7,0.3], 1:[1,0.7,0.5], 2:[1,0.8,0.3], 3:[1,0.8,0.5],
             4:[2,0.7,0.3], 5:[2,0.7,0.5], 6:[2,0.8,0.3], 7:[2,0.8,0.5],
             8:[3,0.7,0.3], 9:[3,0.7,0.5], 10:[3,0.8,0.3], 11:[3,0.8,0.5]}
    log_df = pd.DataFrame()
    cs = [0.1, 1, 10]
    ###
    for i in range(12):
        print(f"teste {i+1}")
        preprocessing_details = {'ratio': dicio.get(i)[0],
                               'train split': dicio.get(i)[1],
                               'test split': dicio.get(i)[2]}
        base_output_dir = f"../../Data/exp_{i}"
        exp_dir = os.path.join(BASE_DATA_DIR, f'input/exp_{i}')
        Train_data = os.path.join(exp_dir, "train_data_multiclass.csv")
        Test_data = os.path.join(exp_dir, "test_data_multiclass.csv")
        check_data_loading(Train_data)
        check_data_loading(Test_data)
        
        for j in range(len(cs)):
            report, accuracy, exec_time = pipeline(Train_data, Test_data, cs[j])
            metric = report
            metrics = {
                'precision_1': metric['1.0']['precision'],
                'recall_1': metric['1.0']['recall'],
                'f1_score_1': metric['1.0']['f1-score'],
                'precision_2': metric['2.0']['precision'],
                'recall_2': metric['2.0']['recall'],
                'f1_score_2': metric['2.0']['f1-score'],
                'accuracy': accuracy,
                'execution_time': exec_time
            }
            results_dict = {**metrics, **preprocessing_details}
            results_df = pd.DataFrame([results_dict])
            log_df = pd.concat([log_df, results_df], ignore_index=True)
    ###
    # Salvando resultados em local conhecido
        # Verificação final dos dados
    print(f"\nDados a serem salvos ({len(log_df)} linhas):")
    if not log_df.empty:
        print(log_df.head())
    else:
        print("Nenhum dado para salvar!")
    
    # Salvamento com caminho absoluto explícito
    output_path = os.path.join(BASE_DATA_DIR, "output/SVM Multiclass Results.csv")
    
    try:
        log_df.to_csv(output_path, index=False)
        print(f"\nArquivo salvo com sucesso em: {output_path}")
    except Exception as e:
        print(f"\nErro ao salvar arquivo: {str(e)}")
    
    