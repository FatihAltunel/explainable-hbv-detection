# src/explainability.py

import matplotlib.pyplot as plt
import shap
from config import NHANES_DIC

def generate_shap_explainability(model, X_test_final):
    print("\n--- Initializing TreeSHAP Explainable AI Subsystem ---")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_final)

    # Scikit-learn Random Forest output list check (Positive class SHAP isolation)
    if isinstance(shap_values, list):
        target_shap = shap_values[1]
    else:
        target_shap = shap_values

    # Match clinical names with Variable IDs
    feature_desc = [f"{c} ({NHANES_DIC.get(c, 'Clinical Parameter')})" for c in X_test_final.columns]

    plt.figure(figsize=(13, 8))
    shap.summary_plot(
        target_shap, 
        X_test_final, 
        feature_names=feature_desc, 
        plot_type='dot', 
        show=False
    )
    plt.title("SHAP TreeExplainer: Hepatitis B Clinical Diagnosis Decision Mechanism", fontsize=14)
    plt.tight_layout()
    
    # Save the figure to disk (for GitHub README or reporting)
    plt.savefig("shap_summary_plot.png", dpi=300)
    print("✅ TreeSHAP summary plot visualization generated and saved as 'shap_summary_plot.png'")
    plt.show()