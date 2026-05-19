# src/train.py

from imblearn.over_sampling import ADASYN
from data_pipeline import load_and_merge_data, clean_and_split_data
from optimization import BinaryDBO, BinaryWOA
from models import train_optimized_rf, run_benchmarks
from explainability import generate_shap_explainability
from config import DATA_DIR, DBO_AGENTS, DBO_ITER, RANDOM_STATE

def main():
    print("=========================================================================")
    # 1. Run Data Pipeline
    df_raw = load_and_merge_data(DATA_DIR)
    X_train_imp, X_test_imp, y_train, y_test = clean_and_split_data(df_raw)

    # 2. Metaheuristic Feature Selection (Best Configuration: DBO)
    print("\n--- Launching Metaheuristic Optimization Stage ---")
    dbo_optimizer = BinaryDBO(num_agents=DBO_AGENTS, max_iter=DBO_ITER, X=X_train_imp, y=y_train)
    best_features_mask = dbo_optimizer.optimize()
    selected_features = X_train_imp.columns[best_features_mask == 1]
    
    print(f"\nOptimization Completed! Dropped {X_train_imp.shape[1] - len(selected_features)} Uninformative Biomarkers.")
    print(f"Selected Clinical Markers: {selected_features.tolist()}")

    X_train_final = X_train_imp[selected_features]
    X_test_final = X_test_imp[selected_features]

    # 3. Minority Class Balancing (ADASYN Architecture Layer)
    print("\n--- Balancing Class Imbalance via Adaptive Synthetic Sampling (ADASYN) ---")
    adasyn = ADASYN(random_state=RANDOM_STATE, n_neighbors=5)
    X_resampled, y_resampled = adasyn.fit_resample(X_train_final, y_train)
    print(f"Resampled Training Distribution: Negatives: {sum(y_resampled==0)} | Positives: {sum(y_resampled==1)}")

    # 4. Training the Best Random Forest Model & J Statistic Threshold Selection
    rf_model, y_proba = train_optimized_rf(X_resampled, y_resampled, X_test_final, y_test)

    # 5. Running Baseline Models for Reporting
    _ = run_benchmarks(X_resampled, y_resampled, X_test_final, y_test)

    # 6. Decoding Black Box Code with SHAP Module
    generate_shap_explainability(rf_model, X_test_final)
    print("\n=========================================================================")

if __name__ == "__main__":
    main()