# Diabetes Risk Prediction — Machine Learning Model Comparison

Comparação de modelos de Machine Learning (Naive Bayes, SVM e Rede Neuronal) para
prever o risco de diabetes a partir de indicadores de saúde, em cenário binário
(diabético / não diabético) e multiclasse (sem diabetes / pré-diabetes / diabetes).

Projeto académico (grupo de 2 pessoas) para a disciplina de Aprendizagem
Computacional (AC), Universidade de Coimbra.

Dataset: [BRFSS 2015 Health Indicators](https://www.cdc.gov/brfss/annual_data/annual_2015.html)
(Behavioral Risk Factor Surveillance System, CDC), disponível também no
[Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset).

## Resultados

**Classificação binária** (diabético vs. não diabético):

| Modelo | Accuracy | Recall | F1-Score |
|---|---|---|---|
| SVM | 0.741 | 0.790 | 0.753 |
| Rede Neuronal | 0.739 | 0.771 | 0.747 |
| Naive Bayes | 0.715 | 0.741 | 0.722 |

**Classificação multiclasse** (sem diabetes / pré-diabetes / diabetes):

| Modelo | Macro F1-Score | Weighted Recall | Cohen's Kappa |
|---|---|---|---|
| Naive Bayes | 0.449 | 0.568 | 0.289 |
| Rede Neuronal | 0.442 | 0.592 | 0.321 |
| SVM | 0.440 | 0.593 | 0.322 |

No cenário multiclasse, dado o desequilíbrio entre classes (a classe "pré-diabetes"
é fortemente minoritária), o **Cohen's Kappa** e o **Macro F1-Score** foram
priorizados sobre a Accuracy simples para uma avaliação mais representativa do
desempenho real dos modelos.

## Metodologia

1. **Preprocessing**: remoção de duplicados, undersampling da classe maioritária
   (para mitigar o desequilíbrio de classes), normalização (MinMaxScaler),
   split treino/validação/teste (70/15/15)
2. **Seleção de preprocessing**: testadas 12 configurações diferentes de
   preprocessing (`Data/Input/exp_0` a `exp_11`, não incluídas neste repositório
   por serem apenas exploratórias — ver secção "Reproduzir" abaixo) até à escolha
   da versão final usada nos modelos
3. **Tuning de hiperparâmetros**: `GridSearchCV` para Naive Bayes, SVM e Rede
   Neuronal, com validação cruzada
4. **Avaliação**: accuracy, recall, F1-score, matrizes de confusão (binário e
   multiclasse), Cohen's Kappa e Macro F1 (multiclasse)

## Stack Técnica

Python, scikit-learn (GaussianNB, SVM, MLPClassifier, GridSearchCV), pandas,
matplotlib

## Estrutura

```
Projeto AC/
├── Data/
│   ├── raw/                      # Dataset original (BRFSS2015) — não incluído, ver link acima
│   ├── chosen preprocessing/     # Preprocessing final (Binary + Multiclass)
│   ├── output/                   # Resultados por modelo
│   └── results/                  # Resultados finais consolidados + matrizes de confusão + gráficos
├── src/
│   ├── utils/                    # Preprocessing e geração de ficheiros de treino/teste
│   ├── Hyper Parameters/         # Grid search de hiperparâmetros por modelo
│   └── models/                   # Treino e avaliação de cada modelo (binário e multiclasse)
└── Data/report/                  # Relatório completo do projeto
```

## Como reproduzir

1. Descarregar o dataset BRFSS2015 (link acima) e colocar em `Data/raw/`
2. Correr o preprocessing:
   ```bash
   python "src/utils/Preprocessing_Binary.py"
   python "src/utils/Preprocessing_Multiclass.py"
   ```
3. Correr o tuning de hiperparâmetros e treino de cada modelo em `src/Hyper Parameters/`
   e `src/models/`

## Visualizações

Matrizes de confusão para cada modelo (binário e multiclasse) e gráficos de
comparação de desempenho estão disponíveis em `Data/results/`.

## Relatório

O relatório completo do projeto está disponível em
[`Data/report/Relatório AC.pdf`](<Data/report/Relatório AC.pdf>).

## Nota sobre autoria

Projeto de grupo (2 pessoas) desenvolvido no âmbito académico. Publicado aqui
como parte do meu portfólio pessoal.
