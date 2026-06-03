# train.py
import os
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
import pickle

def find_column(df, candidates):
    """Finds a column matching any candidate name case-insensitively."""
    for c in candidates:
        for col in df.columns:
            if col.strip().upper() == c.upper():
                return col
    for c in candidates:
        for col in df.columns:
            if c.upper() in col.strip().upper():
                return col
    return None

def read_cbioportal_file(filepath):
    """Reads a cBioPortal file by dynamically skipping comment rows starting with '#'."""
    if not os.path.exists(filepath):
        return None
    print(f"Reading {filepath}...")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    
    header_idx = None
    for i, line in enumerate(lines):
        if not line.startswith('#'):
            header_idx = i
            break
            
    if header_idx is None:
        raise ValueError(f"File {filepath} contains only comments.")
        
    df = pd.read_csv(filepath, sep="\t", skiprows=header_idx)
    df.columns = [col.strip() for col in df.columns]
    return df

def train_survival_model():
    # 1. Load Clinical Patient and Sample Files
    patient_df = read_cbioportal_file("data_clinical_patient.txt")
    sample_df = read_cbioportal_file("data_clinical_sample.txt")
    
    if patient_df is None:
        print("Error: Could not read 'data_clinical_patient.txt'. Place it in this folder.")
        return
        
    if sample_df is not None:
        print("Successfully read patient and sample clinical files. Merging...")
        pat_id_patient = find_column(patient_df, ['PATIENT_ID', 'PATIENT_IDENTIFIER'])
        pat_id_sample = find_column(sample_df, ['PATIENT_ID', 'PATIENT_IDENTIFIER'])
        
        if pat_id_patient and pat_id_sample:
            patient_df = patient_df.rename(columns={pat_id_patient: 'PATIENT_ID'})
            sample_df = sample_df.rename(columns={pat_id_sample: 'PATIENT_ID'})
            clinical = pd.merge(patient_df, sample_df, on='PATIENT_ID', how='outer')
        else:
            clinical = patient_df
    else:
        print("Note: 'data_clinical_sample.txt' not found. Parsing patient clinical file only.")
        clinical = patient_df

    print(f"Total raw clinical rows loaded: {len(clinical)}")

    # 2. Dynamic Column Matching
    patient_id_col = 'PATIENT_ID' if 'PATIENT_ID' in clinical.columns else find_column(clinical, ['PATIENT_ID', 'PATIENT_IDENTIFIER'])
    age_col = find_column(clinical, ['AGE', 'DIAGNOSIS_AGE', 'AGE_AT_DIAGNOSIS'])
    stage_col = find_column(clinical, ['AJCC_PATHOLOGIC_TUMOR_STAGE', 'TUMOR_STAGE', 'STAGE'])
    os_status_col = find_column(clinical, ['OS_STATUS', 'OVERALL_SURVIVAL_STATUS', 'VITAL_STATUS'])
    os_months_col = find_column(clinical, ['OS_MONTHS', 'OVERALL_SURVIVAL_MONTHS'])

    print(f"Column detection results:")
    print(f" - Patient ID Column: {patient_id_col}")
    print(f" - Age Column: {age_col}")
    print(f" - Stage Column: {stage_col}")
    print(f" - Survival Status Column: {os_status_col}")
    print(f" - Survival Months Column: {os_months_col}")

    if not all([patient_id_col, age_col, stage_col, os_status_col, os_months_col]):
        print("\nError: One or more critical columns could not be identified.")
        return

    # 3. Clinical Data Preprocessing
    clinical['PATIENT_ID'] = clinical[patient_id_col].astype(str).str.replace('.', '-', regex=False).str[:12]
    clinical = clinical.drop_duplicates(subset=['PATIENT_ID'], keep='first')

    # Parse Age
    clinical['AGE_CLEANED'] = pd.to_numeric(clinical[age_col], errors='coerce')
    
    # Parse OS Months
    clinical['OS_MONTHS_CLEANED'] = pd.to_numeric(clinical[os_months_col], errors='coerce')

    # Robust Stage Parser
    def map_stage(stage_val):
        if pd.isna(stage_val):
            return np.nan
        s = str(stage_val).strip().upper()
        if 'IV' in s or '4' in s:
            return 4
        if 'III' in s or '3' in s:
            return 3
        if 'II' in s or '2' in s:
            return 2
        if 'I' in s or '1' in s:
            return 1
        return np.nan

    clinical['TUMOR_STAGE_CLEANED'] = clinical[stage_col].apply(map_stage)

    # Robust Survival Event Parser
    def map_os_status(status):
        if pd.isna(status):
            return np.nan
        status_str = str(status).strip().upper()
        if 'DECEASED' in status_str or 'DEAD' in status_str:
            return 1
        if 'LIVING' in status_str or 'ALIVE' in status_str:
            return 0
        if status_str == '1' or status_str == '1.0':
            return 1
        if status_str == '0' or status_str == '0.0':
            return 0
        return np.nan

    clinical['EVENT_CLEANED'] = clinical[os_status_col].apply(map_os_status)

    # 4. Load Expression Data
    expression_file = "data_mrna_seq_v2_rsem_zscores_ref_diploid_samples.txt"
    if not os.path.exists(expression_file):
        # Fallback list search if name is slightly different
        alternatives = [f for f in os.listdir('.') if 'zscore' in f.lower() or 'expression' in f.lower()]
        if alternatives:
            expression_file = alternatives[0]
            print(f"Exact expression file missing, using matched alternative: {expression_file}")
        else:
            print("Error: Could not find any genomic expression/z-score text files.")
            return

    expression = read_cbioportal_file(expression_file)
    target_genes = ['ESR1', 'PGR', 'ERBB2', 'MKI67', 'AURKA']
    gene_col = find_column(expression, ['Hugo_Symbol', 'HUGO_SYMBOL', 'Gene', 'Gene_Symbol', 'Gene Symbol'])
    
    if not gene_col:
        print("Error: Could not identify the Gene Symbol column in genomic data.")
        return

    # Filter target genes and transpose matrix
    expression_filtered = expression[expression[gene_col].isin(target_genes)]
    expression_filtered = expression_filtered.set_index(gene_col).drop(columns=['Entrez_Gene_Id'], errors='ignore')
    expression_transposed = expression_filtered.T
    
    # Standardize sample indices to Patient IDs
    expression_transposed.index = expression_transposed.index.str.replace('.', '-', regex=False).str[:12]
    expression_transposed.index.name = 'PATIENT_ID'
    expression_transposed = expression_transposed[~expression_transposed.index.duplicated(keep='first')]

    print(f"Genomic profiles loaded: {len(expression_transposed)} patients")

    # 5. Patient Overlap Join
    merged_data = pd.merge(clinical, expression_transposed, on='PATIENT_ID', how='inner')
    print(f"Patients found in both clinical and genomic records: {len(merged_data)}")

    if len(merged_data) == 0:
        print("\nError: Mismatch in Patient IDs between clinical and genomic files.")
        print(f"Sample clinical ID: {list(clinical['PATIENT_ID'][:3])}")
        print(f"Sample genomic ID: {list(expression_transposed.index[:3])}")
        return

    # !!! FIX: Drop raw uncleaned columns before renaming cleaned ones to prevent duplicate column labels !!!
    cols_to_drop = [col for col in [age_col, stage_col, os_status_col, os_months_col] if col is not None]
    merged_data = merged_data.drop(columns=cols_to_drop, errors='ignore')

    # Prepare training dataframe for Cox Model
    train_df = merged_data.rename(columns={
        'AGE_CLEANED': 'AGE',
        'TUMOR_STAGE_CLEANED': 'TUMOR_STAGE',
        'OS_MONTHS_CLEANED': 'OS_MONTHS',
        'EVENT_CLEANED': 'EVENT'
    })
    
    model_features = ['AGE', 'TUMOR_STAGE', 'OS_MONTHS', 'EVENT'] + target_genes
    
    # Pre-train Diagnostics
    print("\nNon-null counts in merged overlap dataset prior to row dropping:")
    for col in model_features:
        non_null = train_df[col].notna().sum()
        # Checks if series or dataframe (to prevent printing duplicate-format errors)
        if hasattr(non_null, "__len__"):
            print(f" - {col}: {non_null.iloc[0]} non-null entries")
        else:
            print(f" - {col}: {non_null} non-null entries (out of {len(train_df)})")

    final_df = train_df[model_features].dropna()
    print(f"\nFinal cleaned observations ready for training: {len(final_df)}")

    if len(final_df) == 0:
        print("\nError: Observation count is zero. Review columns with low non-null counts.")
        return

    # 6. Fit Cox Proportional Hazards Model
    cph = CoxPHFitter()
    cph.fit(final_df, duration_col='OS_MONTHS', event_col='EVENT')
    cph.print_summary()
    
    with open('cox_model.pkl', 'wb') as f:
        pickle.dump(cph, f)
    print("\nModel successfully built and exported to 'cox_model.pkl'")

if __name__ == "__main__":
    train_survival_model()