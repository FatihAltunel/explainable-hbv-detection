# src/data_pipeline.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from config import RANDOM_STATE, TEST_SIZE

def load_and_merge_data(data_dir):
    print("--- Step 1: Loading and Merging NHANES Cohorts ---")
    demo = pd.read_csv(os.path.join(data_dir, 'DEMO_L.csv'))
    biopro = pd.read_csv(os.path.join(data_dir, 'BIOPRO_L.csv'))
    cbc = pd.read_csv(os.path.join(data_dir, 'CBC_L.csv'))
    hepbd = pd.read_csv(os.path.join(data_dir, 'HEPBD_L.csv'))
    alq = pd.read_csv(os.path.join(data_dir, 'ALQ_L.csv'))
    mcq = pd.read_csv(os.path.join(data_dir, 'MCQ_L.csv'))

    df = hepbd.copy()
    dataframes_to_merge = [demo, biopro, cbc, alq, mcq]

    for extra_df in dataframes_to_merge:
        df = pd.merge(df, extra_df, on='SEQN', how='left')
        
    print(f"Merged Dataset Dimensions: {df.shape}")
    return df

def clean_and_split_data(df):
    print("\n--- Step 2: Running Clinical Data Cleansing Pipeline ---")
    # Remove NaNs in target variable
    df_clean = df.dropna(subset=['LBDHBG']).copy()
    
    # Standard binary mapping
    df_clean['TARGET'] = df_clean['LBDHBG'].map({1.0: 1, 2.0: 0})
    df_clean = df_clean.drop(columns=['LBDHBG', 'LBXHBC', 'LBDHD'])
    
    # Remove noisy columns with more than 50% missing data
    threshold = len(df_clean) * 0.5
    df_clean = df_clean.dropna(thresh=threshold, axis=1)
    
    # Drop zero variance (uninformative) columns
    cols_to_drop = [col for col in df_clean.columns if df_clean[col].nunique() <= 1]
    df_clean = df_clean.drop(columns=cols_to_drop)

    X = df_clean.drop(columns=['TARGET', 'SEQN'])
    y = df_clean['TARGET']

    # Distribute highly imbalanced positive classes proportionally with stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Median imputation layer
    imputer = SimpleImputer(strategy='median')
    X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

    print(f"Cleaned Train Size: {X_train_imputed.shape} | Test Size: {X_test_imputed.shape}")
    print(f"Class Imbalance Ratio - Negatives: {sum(y==0)} | Positives: {sum(y==1)}")
    
    return X_train_imputed, X_test_imputed, y_train, y_test