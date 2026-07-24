import pandas as pd
import numpy as np
import ast
import os

# 1. Load and verify the data
def load_and_prepare():
    BASE_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../Data'))  # Caminho absoluto
    nn_results = pd.read_csv(os.path.join(BASE_DATA_DIR,'output/NN Binary Results.csv'))
    print("Available columns:", nn_results.columns.tolist())
    # Detect architecture column automatically
    arch_col = next((col for col in nn_results.columns 
                   if any(x in str(col).lower() for x in ['hidden', 'arch', 'structure'])), None)
    
    if not arch_col:
        arch_col = nn_results.columns[5]  # Fallback to 6th column if automatic detection fails
    
    # Clean architecture data
    def clean_arch(arch):
        try:
            if isinstance(arch, str):
                if arch.startswith(('(','[')) and arch.endswith((')',']')):
                    return tuple(ast.literal_eval(arch))
                elif ',' in arch:
                    return tuple(map(int, arch.split(',')))
            return (int(arch),) if str(arch).strip('-').isdigit() else tuple()
        except:
            return tuple()
    
    nn_results['architecture'] = nn_results[arch_col].apply(clean_arch)
    nn_results = nn_results[nn_results['architecture'].apply(len) > 0]
    
    # Add architecture metrics
    nn_results['depth'] = nn_results['architecture'].apply(len)
    nn_results['total_units'] = nn_results['architecture'].apply(sum)
    
    # Create preprocessing config string
    nn_results['preprocessing'] = nn_results.apply(
        lambda x: f"Ratio={x['ratio']}, Train={x['train_split']}, Test={x['test_split']}", axis=1)
    
    return nn_results

# Analysis and visualization
def analyze_and_visualize(df):
    # Calculate composite score
    metrics = ['precision', 'recall', 'f1_score', 'accuracy']
    for metric in metrics:
        df[f'n_{metric}'] = (df[metric] - df[metric].min()) / (df[metric].max() - df[metric].min())
    df['n_time'] = 1 - (np.log1p(df['execution_time']) / np.log1p(df['execution_time'].max()))
    
    weights = {'n_f1_score': 0.4, 'n_precision': 0.2, 'n_recall': 0.2, 'n_accuracy': 0.1, 'n_time': 0.1}
    df['composite_score'] = sum(df[col] * weight for col, weight in weights.items())
    

    

    
    return df

# Main analysis
try:
    # Load and prepare data
    df = load_and_prepare()
    print("Data loaded successfully. Sample:")
    print(df[['architecture', 'preprocessing', 'f1_score', 'execution_time']].head(3))
    
    # Analyze and visualize
    scored_df = analyze_and_visualize(df)
    
    # Get top models with preprocessing info
    top_models = scored_df.sort_values('composite_score', ascending=False).head(5)
    
    print("\n⭐ Top Performing Models with Preprocessing Configurations:")
    for i, (_, row) in enumerate(top_models.iterrows(), 1):
        print(f"\n#{i}: {row['architecture']}")
        print(f"   F1: {row['f1_score']:.3f} | Time: {row['execution_time']:.1f}s")
        print(f"   Preprocessing: {row['preprocessing']}")
        print(f"   Precision: {row['precision']:.3f} | Recall: {row['recall']:.3f}")
    

except Exception as e:
    print(f"\nError: {str(e)}")
    print("Please verify:")
    print("1. CSV file exists and is not corrupted")
    print("2. File contains required columns")
    print("3. Architecture data is in (50,50) or similar format")