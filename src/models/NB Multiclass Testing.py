#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 17 15:45:12 2025

@author: joaopereira
"""

import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score
import os
import time

def pipeline(Train_data, Test_data):
    start_time = time.time()
    
    try:
        diabetes = pd.read_csv(Train_data)
        X_train = diabetes.drop('Diabetes_012', axis=1)
        y_train = diabetes['Diabetes_012']
        diabetes = pd.read_csv(Test_data)
        X_test = diabetes.drop('Diabetes_012', axis=1)
        y_test = diabetes['Diabetes_012']
    except FileNotFoundError as e:
        print(f"Arquivo não encontrado: {e}")
        return None, None, None

    nb = GaussianNB()
    nb.fit(X_train, y_train)
    
    y_pred = nb.predict(X_test)
    print(f"\nNaive Bayes Performance:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Prediabetes', 'Diabetes']))
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    
    execution_time = time.time() - start_time
    print(f"Execution time: {execution_time:.2f} seconds")
    
    report_dict = classification_report(y_test, y_pred, output_dict=True, target_names=['0', '1', '2'])
    
    return report_dict, accuracy_score(y_test, y_pred), execution_time

def check_data_loading(path):
    try:
        start = time.time()
        df = pd.read_csv(path)
        print(f"\nArquivo carregado com sucesso: {path}")
        print(f"Tamanho: {df.shape}")
        print(f"Colunas: {df.columns.tolist()}")
        print(f"Tempo de carregamento: {time.time()-start:.2f}s")
        return True
    except Exception as e:
        print(f"\nERRO ao carregar {path}")
        print(f"Tipo de erro: {type(e).__name__}")
        print(f"Mensagem: {str(e)}")
        return False

if __name__ == '__main__':
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))
    
    dicio = {
        0: [1, 0.7, 0.3], 1: [1, 0.7, 0.5],
        2: [1, 0.8, 0.3], 3: [1, 0.8, 0.5],
        4: [2, 0.7, 0.3], 5: [2, 0.7, 0.5],
        6: [2, 0.8, 0.3], 7: [2, 0.8, 0.5],
        8: [3, 0.7, 0.3], 9: [3, 0.7, 0.5],
        10: [3, 0.8, 0.3], 11: [3, 0.8, 0.5]
    }
    
    log_df = pd.DataFrame()
    
    for i in range(12):
        print(f"\n{'='*40}")
        print(f"Configuração de Teste {i+1}")
        print(f"Parâmetros de Pré-processamento: {dicio[i]}")
        
        preprocessing_details = {
            'ratio': dicio[i][0],
            'train_split': dicio[i][1],
            'test_split': dicio[i][2]
        }
        
        exp_dir = os.path.join(BASE_DATA_DIR, f'input/exp_{i}')
        Train_data = os.path.join(exp_dir, "train_data_multiclass.csv")
        Test_data = os.path.join(exp_dir, "test_data_multiclass.csv")
        
        print(f"\nVerificando caminhos:")
        print(f"Diretório do experimento: {exp_dir}")
        print(f"Caminho treino: {Train_data}")
        print(f"Caminho teste: {Test_data}")
        
        if not (check_data_loading(Train_data) and check_data_loading(Test_data)):
            continue
            
        try:
            report, accuracy, exec_time = pipeline(Train_data, Test_data)
            if report is not None:
                metrics = {
                    'precision_0': report['0']['precision'],
                    'recall_0': report['0']['recall'],
                    'f1_0': report['0']['f1-score'],
                    'precision_1': report['1']['precision'],
                    'recall_1': report['1']['recall'],
                    'f1_1': report['1']['f1-score'],
                    'precision_2': report['2']['precision'],
                    'recall_2': report['2']['recall'],
                    'f1_2': report['2']['f1-score'],
                    'accuracy': accuracy,
                    'execution_time': exec_time
                }
                results_dict = {**metrics, **preprocessing_details}
                log_df = pd.concat([log_df, pd.DataFrame([results_dict])], ignore_index=True)
        except Exception as e:
            print(f"\nErro na configuração {i}: {str(e)}")
            continue
    
    print(f"\nDados a serem salvos ({len(log_df)} linhas):")
    if not log_df.empty:
        print(log_df.head())
    
    output_path = os.path.join(BASE_DATA_DIR, "output/NB Multiclass Results.csv")
    
    try:
        log_df.to_csv(output_path, index=False)
        print(f"\nArquivo salvo com sucesso em: {output_path}")
    except Exception as e:
        print(f"\nErro ao salvar arquivo: {str(e)}")