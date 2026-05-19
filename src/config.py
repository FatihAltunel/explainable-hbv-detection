import os

# File Path
DATA_DIR = "data"
MODEL_SAVE_PATH = "models/rf_hbv_model.pth"

# Modeling Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLIT = 3

# Optimization Parameters
DBO_AGENTS = 10
DBO_ITER = 15
WOA_WHALES = 10
WOA_ITER = 15

# NHANES Variable Dictionary
NHANES_DIC = {
    'LBDSTBLC': 'Total Bilirubin (Liver Function)',
    'LBDSTBSI': 'Total Bilirubin (SI Unit)',
    'LBXSATSI': 'ALT - Alanine Aminotransferase (Liver Damage)',
    'LBXSASSI': 'AST - Aspartate Aminotransferase (Cell Damage)',
    'LBXSGTSI': 'GGT - Gamma Glutamyl Transferase (Bile Ducts/Alcohol)',
    'LBXSAL': 'Albumin Level (Protein Synthesis)',
    'LBXWBCSI': 'White Blood Cell (Leukocyte) Count',
    'LBXLYPCT': 'Lymphocyte Percentage (Immune Response)',
    'LBXNEPCT': 'Neutrophil Percentage (Infection Response)',
    'LBDBANO': 'Basophil Count (Allergy/Immune Status)',
    'LBDSPHSI': 'Phosphorus Level (Mineral Balance)',
    'LBXSC3SI': 'Bicarbonate (Acid-Base Balance)',
    'LBXSCLSI': 'Chloride Level (Electrolyte Balance)',
    'LBXSNASI': 'Sodium Level (Fluid Balance)',
    'RIDAGEYR': 'Participant Age',
    'RIAGENDR': 'Gender (1:Male, 2:Female)',
    'RIDRETH1': 'Ethnicity (Basic Categorization)',
    'RIDRETH3': 'Ethnicity (Hispanic, White, Black, Asian)',
    'DMDBORN4': 'Place of Birth (USA or Other Country)',
    'ALQ121': 'Alcohol Consumption Frequency in Last 12 Months',
    'ALQ151': 'Lifetime Use of More Than 4-5 Drinks',
    'MCQ160L': 'History of Liver Disease Diagnosis',
    'MCQ160D': 'History of Heart Failure Diagnosis',
    'MCQ160E': 'History of High Blood Pressure/Hypertension',
    'RIDEXMON': 'Season of Examination',
    'INDFMPIR': 'Income/Poverty Ratio',
    'WTPH2YR_x': 'Statistical Sample Weight (Representativeness)',
    'DMDEDUC2': 'Education Level (Adult)',
    'DMDMARTZ': 'Marital Status',
    'LBXSAPSI': 'Alkaline Phosphatase (Bone/Liver)',
    'LBXMCVSI': 'Mean Erythrocyte Volume (Cell Size)',
    'LBXPLTSI': 'Platelet Count (Coagulation Value)',
    'LBXHCT': 'Hematocrit Level (Blood Density)'
}