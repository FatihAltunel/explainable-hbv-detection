# Explainable Early Warning and Diagnostic Support System for Occult Hepatitis B via Metaheuristic Optimization

This repository implements a production-grade machine learning diagnostic pipeline to screen for silent/asymptomatic **Hepatitis B Virus (HBV)** using the multi-cycle clinical records of the **National Health and Nutrition Examination Survey (NHANES)**.

## 🧬 Scientific & Engineering Core

TMedical datasets exhibit extreme class imbalance due to low population prevalence. Standard classifiers default to the *Accuracy Paradox*, ignoring rare positive cohorts. To tackle this, this pipeline integrates:
1. **Binary Dung Beetle Optimizer (DBO-2023)** to systematically isolate optimal biochemical risk biomarkers and filter dimensionality noise.
2. **ADASYN (Adaptive Synthetic Sampling)** to intelligently generate minority class boundaries.
3. **Threshold Moving Optimization** via Youden's $J$ statistic over Random Forest ensembles to prioritize **Sensitivity (Recall)**.
4. **TreeSHAP Framework (Game Theory)** to explain black-box calculations making predictions clinically intuitive.

---

## 📊 Feature Optimization Mathematical Context

The selection vector is handled via metaheuristic evolutionary operations map down to binary spaces using a continuous-to-discrete Sigmoid transformation function:

$$S\left(X_{new}^{i,j}\right) = \frac{1}{1 + e^{-10 \left(X_{new}^{i,j} - 0.5\right)}}$$

$$\mathbf{X}_{t+1}^{i,j} = \begin{cases} 1 & \text{if } \text{rand}() < S\left(X_{new}^{i,j}\right) \\ 0 & \text{otherwise} \end{cases}$$

The fitness boundaries evaluation scores maximize structural performance against dimensions constraints:

$$\text{Fitness} = \text{AUC}_{\text{3-Fold CV}} - \left( \alpha \times \frac{\sum_{j=1}^{D} f_j}{D} \right)$$

---

## 🚀 Execution & Architectural Pipeline

### Data Preprocessing
Raw files like `DEMO_L.csv`, `BIOPRO_L.csv`, `CBC_L.csv`, `HEPBD_L.csv`, `ALQ_L.csv`, and `MCQ_L.csv` are merged sequentially on the unique participant sequence ID (`SEQN`). Low variance features and records containing target missing values are securely pruned before running Median Imputation.

### Installation
1. Clone repository:
```bash
git clone [https://github.com/yourusername/explainable-hbv-detection.git](https://github.com/yourusername/explainable-hbv-detection.git)
cd explainable-hbv-detection

2.Install environment prerequisites:
pip install -r requirements.txt

3.Place raw NHANES CSV data inside the data/ folder and execute the automated training orchestrator:
python src/train.py

Model Pipeline,Feature State,Sensitivity (Recall),F1-Score,AUC-ROC
Optimized Random Forest,DBO + ADASYN + Youden J,1.0000,0.1560,0.9912
LightGBM Baseline,Raw Balanced Inputs,0.0000,0.0000,0.9650
XGBoost Baseline,Raw Balanced Inputs,0.0000,0.0000,0.9598
TabNet (DNN),Raw Balanced Inputs,0.2000,0.0800,0.7069

Note: TreeSHAP interpretations generated during run-time will automatically save a local snapshot file named shap_summary_plot.png for complete traceability.