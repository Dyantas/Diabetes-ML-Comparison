#!/usr/bin/env python3
# -- coding: utf-8 --

from itertools import product
from Preprocessing_Multiclass import preprocess_data
import os
import sys

def get_base_dir():
    """Retorna o diretório base do projeto"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, '../..')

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
    print(f"\n{'='*40}")
    print(f"Experiment {i}: {config}")
    
    base_dir = get_base_dir()
    input_path = os.path.join(base_dir, 'Data/raw/diabetes_012_health_indicators_BRFSS2015.csv')  # Caminho do arquivo de entrada
    output_dir = os.path.join(base_dir, f'Data/input/exp_{i}')
    
    # Verificar se o arquivo de entrada existe
    if not os.path.exists(input_path):
        print(f"ERRO: Arquivo de entrada não encontrado: {input_path}")
        sys.exit(1)
        
    # Criar diretório de saída
    os.makedirs(output_dir, exist_ok=True)

    try:
        preprocess_data(
            input_path=input_path,
            output_dir=output_dir,
            undersample_ratio=config["undersample_ratio"],
            train_size=config["train_size"],
            val_test_split=config["val_test_split"]
        )
    except Exception as e:
        print(f"Erro na configuração {i}: {str(e)}")
        continue