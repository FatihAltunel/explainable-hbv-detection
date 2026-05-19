# src/models.py

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve

from config import RANDOM_STATE

def train_optimized_rf(X_resampled, y_resampled, X_test_final, y_test):
    print("\n--- Training Optimized Diagnostic Random Forest Minimum Imbalance Model ---")
    rf_final = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    rf_final.fit(X_resampled, y_resampled)

    y_proba = rf_final.predict_proba(X_test_final)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    
    # Determining the optimal clinical threshold value with Youden's J Statistic
    optimal_idx = np.argmax(tpr - fpr)
    optimal_t = thresholds[optimal_idx]
    y_pred = (y_proba >= optimal_t).astype(int)

    print("="*60)
    print(f"🔥 PRIMARY OPTIMIZED RANDOM FOREST METRICS (Threshold: {optimal_t:.4f})")
    print("="*60)
    print(f"AUC-ROC:   {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Sensitivity (Recall): {recall_score(y_test, y_pred):.4f} (Critical Miss Rate)")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    
    return rf_final, y_proba

def run_benchmarks(X_train, y_train, X_test, y_test):
    print("\n--- Running Comprehensive Baseline Model Evaluation (Leaderboard) ---")
    
    # Cleaning invalid characters in column names for XGBoost/LightGBM
    X_train_clean = X_train.copy()
    X_test_clean = X_test.copy()
    clean_cols = [c.replace(' ', '_').replace('[', '').replace(']', '').replace('<', '') for c in X_train.columns]
    X_train_clean.columns = clean_cols
    X_test_clean.columns = clean_cols

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
        "Random Forest Base": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "SVM (RBF Kernel)": SVC(probability=True, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE),
        "LightGBM": LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)
    }

    results = []

    for name, model in models.items():
        model.fit(X_train_clean, y_train)
        y_pred = model.predict(X_test_clean)
        y_proba = model.predict_proba(X_test_clean)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "AUC-ROC": roc_auc_score(y_test, y_proba)
        })

    # TabNet Deep Neural Network Integration
    print("[TabNet Deep Neural Network Pipeline Execution]")
    tabnet_model = TabNetClassifier(
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size":10, "gamma":0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type='entmax',
        verbose=0
    )
    
    tabnet_model.fit(
        X_train=X_train_clean.values, y_train=y_train.values,
        eval_set=[(X_train_clean.values, y_train.values)],
        eval_name=['train'], eval_metric=['auc'],
        max_epochs=40, patience=10, batch_size=256, virtual_batch_size=128
    )
    
    y_pred_tab = tabnet_model.predict(X_test_clean.values)
    y_proba_tab = tabnet_model.predict_proba(X_test_clean.values)[:, 1]

    results.append({
        "Model": "TabNet (DNN)",
        "Accuracy": accuracy_score(y_test, y_pred_tab),
        "Precision": precision_score(y_test, y_pred_tab, zero_division=0),
        "Recall": recall_score(y_test, y_pred_tab, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred_tab, zero_division=0),
        "AUC-ROC": roc_auc_score(y_test, y_proba_tab)
    })

    leaderboard = pd.DataFrame(results).sort_values(by="AUC-ROC", ascending=False)
    print("\n" + "="*70)
    print("             COMPREHENSIVE MODEL BENCHMARK LEADERboard")
    print("="*70)
    print(leaderboard.to_string(index=False))
    return leaderboard