"""
CardI-HACK - Load Models and Predict
Carga los modelos guardados y genera predicciones
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - LOAD MODELS AND PREDICT")
print("="*80)

# ============================================================================
# 1. LOAD MODELS AND PREPROCESSING OBJECTS
# ============================================================================

print("\nLoading models...")

# Load model info
with open('models/model_info.pkl', 'rb') as f:
    model_info = pickle.load(f)

n_folds = model_info['n_folds']
print(f"[OK] Model info loaded - {n_folds} folds, Avg QWK: {model_info['avg_qwk']:.4f}")

# Load scaler
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("[OK] Scaler loaded")

# Load feature columns
with open('models/feature_cols.pkl', 'rb') as f:
    feature_cols = pickle.load(f)
print(f"[OK] Feature columns loaded ({len(feature_cols)} features)")

# Load clinical features
with open('models/clinical_features.pkl', 'rb') as f:
    clinical_features = pickle.load(f)
print(f"[OK] Clinical features loaded ({len(clinical_features)} features)")

# Load all fold models
models_mace = []
models_severity = []

for fold in range(1, n_folds + 1):
    model_mace = lgb.Booster(model_file=f'models/mace_fold{fold}.txt')
    model_severity = lgb.Booster(model_file=f'models/severity_fold{fold}.txt')
    models_mace.append(model_mace)
    models_severity.append(model_severity)
    print(f"[OK] Loaded fold {fold} models")

# ============================================================================
# 2. LOAD AND PREPARE TEST DATA
# ============================================================================

print("\n" + "="*80)
print("LOADING TEST DATA")
print("="*80)

test = pd.read_csv('cardihack_final-1761642627060_test.csv')
print(f"[OK] Test data loaded: {test.shape}")

# Feature engineering
def engineer_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

test = engineer_features(test)
print("[OK] Feature engineering applied")

# Prepare features
test_feature_cols = [col for col in feature_cols if col in test.columns]
X_test = test[test_feature_cols].copy()
test_ids = test['trustii_id'].values

# Preprocessing
X_test = X_test.fillna(X_test.median())
X_test[clinical_features] = scaler.transform(X_test[clinical_features])
print("[OK] Preprocessing complete")

# ============================================================================
# 3. GENERATE PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("GENERATING PREDICTIONS")
print("="*80)

# Predict with all folds and average
mace_preds = np.zeros(len(X_test))
severity_preds = np.zeros(len(X_test))

print(f"\nMaking predictions with {n_folds} models...")
for fold, (model_mace, model_severity) in enumerate(zip(models_mace, models_severity), 1):
    # MACE predictions
    mace_proba = model_mace.predict(X_test)
    mace_preds += np.argmax(mace_proba, axis=1) / n_folds

    # SEVERITY predictions
    severity_proba = model_severity.predict(X_test)
    severity_preds += severity_proba / n_folds

    print(f"  Fold {fold}/{n_folds} complete")

# Round MACE predictions
mace_preds_final = np.round(mace_preds).astype(int)

print("\n[OK] Predictions complete")

# ============================================================================
# 4. CREATE SUBMISSION
# ============================================================================

print("\n" + "="*80)
print("CREATING SUBMISSION FILE")
print("="*80)

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_preds_final,
    'OUTCOME SEVERITY': severity_preds
})

print("\nPrediction summary:")
print(f"MACE distribution:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY range: [{submission['OUTCOME SEVERITY'].min():.4f}, {submission['OUTCOME SEVERITY'].max():.4f}]")
print(f"SEVERITY mean: {submission['OUTCOME SEVERITY'].mean():.4f}")

# Save
submission_file = 'cardihack_prediction_from_saved_models.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")
print(f"File shape: {submission.shape}")

print("\n" + "="*80)
print("PREDICTION COMPLETE")
print("="*80)
print(f"\nModel info:")
print(f"  QWK (CV): {model_info['avg_qwk']:.4f} (+/- {model_info['std_qwk']:.4f})")
print(f"  Features: {model_info['feature_count']}")
print(f"  Folds: {model_info['n_folds']}")
