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
    undersample_ratio=3,  # Ratio para as classes majoritárias em relação à minoritária
    train_size=0.7,       
    val_test_split=0.5,   
    random_state=42
):
    """
    Pré-processamento para dados multiclasse:
    1. Remove duplicados e outliers
    2. Balanceia as classes
    3. Divide em train/val/test
    """
    # Carregar dados
    df = pd.read_csv(input_path)
    
    # Pré-processamento
    df = df.drop_duplicates()
    
    # Filtrar outliers do BMI
    Q1 = df['BMI'].quantile(0.25)
    Q3 = df['BMI'].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df['BMI'] >= Q1 - 1.5*IQR) & (df['BMI'] <= Q3 + 1.5*IQR)]
    
    # Normalizar BMI
    scaler = MinMaxScaler()
    df.loc[:, 'BMI'] = scaler.fit_transform(df[['BMI']]).flatten()
    
    # Separar classes
    class_0 = df[df['Diabetes_012'] == 0]
    class_1 = df[df['Diabetes_012'] == 1]
    class_2 = df[df['Diabetes_012'] == 2]
    
    
    base_size = len(class_2)
    
    # Subamostrar classe majoritária (0)
    class_0_down = resample(class_0,
                           replace=False,
                           n_samples=undersample_ratio * base_size,
                           random_state=random_state)
    
    # Sobreamostrar classe minoritária (1) para ter o mesmo tamanho que classe 2
    class_1_up = resample(class_1,
                         replace=True,  # Com reposição pois estamos sobreamostrando
                         n_samples=round(0.5*base_size),
                         random_state=random_state)
    
    # Combinar dados balanceados
    balanced_df = pd.concat([class_0_down, class_1_up, class_2])
    # Dividir os dados
    train_df, temp_df = train_test_split(
        balanced_df,
        test_size=1 - train_size,
        random_state=random_state,
        stratify=balanced_df['Diabetes_012']
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_test_split,
        random_state=random_state,
        stratify=temp_df['Diabetes_012']
    )
    
    # Salvar com nomes diferentes
    train_df.to_csv(f"{output_dir}/train_data_multiclass.csv", index=False)
    val_df.to_csv(f"{output_dir}/val_data_multiclass.csv", index=False)
    test_df.to_csv(f"{output_dir}/test_data_multiclass.csv", index=False)
    
    print(f"Pré-processamento completo. Arquivos salvos em: {output_dir}")

# Exemplo de uso
if __name__ == "__main__":
    preprocess_data(
        input_path="../../Data/raw/diabetes_012_health_indicators_BRFSS2015.csv",
        output_dir="../../Data/chosen preprocessing/Multiclass",
        undersample_ratio=1,
        train_size=0.7,
        val_test_split=0.3
    )