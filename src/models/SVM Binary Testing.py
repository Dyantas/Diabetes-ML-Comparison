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
    X_train = diabetes.drop('Diabetes_binary', axis=1)
    y_train = diabetes['Diabetes_binary']
    diabetes = pd.read_csv(Test_data)
    X_test = diabetes.drop('Diabetes_binary', axis=1)
    y_test = diabetes['Diabetes_binary']

    linear_svc = (kernel='linear', C=b)
    linear_svc.fit(X_train, y_train)
    
    y_pred = linear_svc.predict(X_test)
    print("Linear SVM (Hard Margin) Performance:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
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
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))  # Caminho absoluto

    data = {
            "ratio",
            "train split"
            "test split"
            
        } 
    dicio = {0:[1,0.7,0.3], 1:[1,0.7,0.5], 2:[1,0.8,0.3], 3:[1,0.8,0.5],
             4:[2,0.7,0.3], 5:[2,0.7,0.5], 6:[2,0.8,0.3], 7:[2,0.8,0.5],
             8:[3,0.7,0.3], 9:[3,0.7,0.5], 10:[3,0.8,0.3], 11:[3,0.8,0.5]}
    log_df = pd.DataFrame()
    cs = [0.1, 1, 10]
    
    for i in range(12):
        print(f"teste {i+1}")
        preprocessing_details = {'ratio': dicio.get(i)[0],
                               'train split': dicio.get(i)[1],
                               'test split': dicio.get(i)[2]}
        exp_dir = os.path.join(BASE_DATA_DIR, f'input/exp_{i}')
        Train_data = os.path.join(exp_dir, "train_data.csv")
        Test_data = os.path.join(exp_dir, "test_data.csv")
        check_data_loading(Train_data)
        check_data_loading(Test_data)
        
        for j in range(len(cs)):
            report, accuracy, exec_time = pipeline(Train_data, Test_data, cs[j])
            metric = report
            metrics = {
                'precision': metric['1.0']['precision'],
                'recall': metric['1.0']['recall'],
                'f1_score': metric['1.0']['f1-score'],
                'accuracy': accuracy,
                'execution_time': exec_time
            }
            results_dict = {**metrics, **preprocessing_details}
            results_df = pd.DataFrame([results_dict])
            log_df = pd.concat([log_df, results_df], ignore_index=True)
    
    log_df.to_csv(os.path.join(BASE_DATA_DIR,'output/SVM Binary Results.csv', index=False))