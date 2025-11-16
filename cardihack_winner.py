"""
CardI-HACK Challenge - Winning Solution
Strategy: Focus 70% on MACE (QWK) and 30% on SEVERITY (Log Loss)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import cohen_kappa_score
from scipy.stats import mode
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD DATA
# ============================================================================
print("="*80)
print("CARDIHACK CHALLENGE - WINNING SOLUTION")
print("="*80)

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

print(f"\nTrain shape: {train.shape}")
print(f"Test shape: {test.shape}")

# ============================================================================
# 2. QUICK EDA - Understanding the targets (CRITICAL)
# ============================================================================
print("\n" + "="*80)
print("QUICK EDA - TARGET DISTRIBUTION")
print("="*80)

print("\nOUTCOME SEVERITY (Binary) - Worth 30% of score:")
print(train['OUTCOME SEVERITY'].value_counts().sort_index())
print(f"Class proportions: {train['OUTCOME SEVERITY'].value_counts(normalize=True).sort_index().to_dict()}")

print("\nOUTCOME MACE (Ordinal 0/1/2) - Worth 70% of score (PRIORITY!):")
print(train['OUTCOME MACE'].value_counts().sort_index())
print(f"Class proportions: {train['OUTCOME MACE'].value_counts(normalize=True).sort_index().to_dict()}")

print("\nMissing values in train:")
missing = train.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

# ============================================================================
# 3. FEATURE ENGINEERING - Simple but effective
# ============================================================================
print("\n" + "="*80)
print("FEATURE ENGINEERING")
print("="*80)

def engineer_features(df):
    """Create Polygenic Risk Score and clinical interactions"""
    df = df.copy()

    # PRS: Simple sum of priority SNPs (1-75)
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    print(f"[OK] Created PRS_simple from SNP1-SNP75")

    # Clinical interactions (2-3 key ones)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    print(f"[OK] Created 3 clinical interactions")

    return df

train = engineer_features(train)
test = engineer_features(test)

# ============================================================================
# 4. PREPROCESSING - Fast and effective
# ============================================================================
print("\n" + "="*80)
print("PREPROCESSING")
print("="*80)

# Identify feature columns
target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
feature_cols = [col for col in train.columns if col not in target_cols + [id_col]]

# Test has trustii_id
test_id_col = 'trustii_id'
test_feature_cols = [col for col in feature_cols if col in test.columns]

X_train = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

X_test = test[test_feature_cols].copy()
test_ids = test[test_id_col].values

# Simple imputation: median for all (fast and effective)
print("\n[OK] Imputing missing values with median...")
X_train = X_train.fillna(X_train.median())
X_test = X_test.fillna(X_train.median())  # Use train median

# Standardize only clinical features (not SNPs)
clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                     'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                     'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler = StandardScaler()
X_train[clinical_features] = scaler.fit_transform(X_train[clinical_features])
X_test[clinical_features] = scaler.transform(X_test[clinical_features])
print("[OK] Standardized clinical features")

print(f"\nFinal feature count: {X_train.shape[1]}")

# ============================================================================
# 5. CUSTOM METRIC - Quadratic Weighted Kappa for MACE
# ============================================================================

def quadratic_weighted_kappa(y_true, y_pred, weights=None):
    """Calculate QWK with optional class weights"""
    if weights is not None:
        # Apply weights (not directly supported by sklearn, but we'll use it in training)
        pass
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')

# ============================================================================
# 6. MODEL TRAINING - MACE (70% of score - PRIORITY!)
# ============================================================================
print("\n" + "="*80)
print("TRAINING MODEL FOR MACE (ORDINAL 0/1/2) - 70% OF SCORE")
print("="*80)

# Calculate sample weights: {0: 1, 1: 3, 2: 4}
mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

print(f"Sample weights distribution: {dict(zip(*np.unique(sample_weights_mace, return_counts=True)))}")

# LightGBM parameters for MACE (multiclass)
params_mace = {
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'max_depth': 5,
    'num_leaves': 31,
    'min_child_samples': 10,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

# Cross-validation with stratification on MACE
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds = np.zeros(len(X_train))
mace_test_preds = np.zeros(len(X_test))
qwk_scores = []

print(f"\nTraining with {n_folds}-Fold Cross-Validation...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_mace), 1):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_mace[train_idx], y_mace[val_idx]
    w_tr = sample_weights_mace[train_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params_mace,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )

    # Predict validation
    val_preds_proba = model.predict(X_val, num_iteration=model.best_iteration)
    val_preds = np.argmax(val_preds_proba, axis=1)
    mace_oof_preds[val_idx] = val_preds

    # Calculate QWK
    qwk = quadratic_weighted_kappa(y_val, val_preds)
    qwk_scores.append(qwk)
    print(f"Fold {fold} - QWK: {qwk:.4f}")

    # Predict test
    test_preds_proba = model.predict(X_test, num_iteration=model.best_iteration)
    mace_test_preds += np.argmax(test_preds_proba, axis=1) / n_folds

print(f"\n{'='*80}")
print(f"MACE MODEL - Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
print(f"{'='*80}")

# Final MACE predictions (round averaged predictions)
mace_test_preds_final = np.round(mace_test_preds).astype(int)

# ============================================================================
# 7. MODEL TRAINING - SEVERITY (30% of score)
# ============================================================================
print("\n" + "="*80)
print("TRAINING MODEL FOR SEVERITY (BINARY) - 30% OF SCORE")
print("="*80)

# Calculate sample weights: {0: 1.5, 1: 1.0} (penalize FP more)
severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

print(f"Sample weights distribution: {dict(zip(*np.unique(sample_weights_severity, return_counts=True)))}")

# LightGBM parameters for SEVERITY (binary)
params_severity = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'max_depth': 4,
    'num_leaves': 15,
    'min_child_samples': 10,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

severity_oof_preds = np.zeros(len(X_train))
severity_test_preds = np.zeros(len(X_test))

print(f"\nTraining with {n_folds}-Fold Cross-Validation...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_severity), 1):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_severity[train_idx], y_severity[val_idx]
    w_tr = sample_weights_severity[train_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params_severity,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )

    # Predict validation (probabilities)
    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    severity_oof_preds[val_idx] = val_preds

    print(f"Fold {fold} - Validation complete")

    # Predict test
    test_preds = model.predict(X_test, num_iteration=model.best_iteration)
    severity_test_preds += test_preds / n_folds

print(f"\n{'='*80}")
print(f"SEVERITY MODEL - Training complete")
print(f"Average predicted probability: {severity_test_preds.mean():.4f}")
print(f"{'='*80}")

# ============================================================================
# 8. GENERATE SUBMISSION
# ============================================================================
print("\n" + "="*80)
print("GENERATING SUBMISSION FILE")
print("="*80)

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds
})

# Sanity checks
print("\nSanity checks:")
print(f"[OK] MACE classes: {sorted(submission['OUTCOME MACE'].unique())}")
print(f"[OK] MACE distribution:\n{submission['OUTCOME MACE'].value_counts().sort_index()}")
print(f"[OK] SEVERITY range: [{submission['OUTCOME SEVERITY'].min():.4f}, {submission['OUTCOME SEVERITY'].max():.4f}]")
print(f"[OK] No NaNs: {submission.isnull().sum().sum() == 0}")

# Save
submission_file = 'cardihack_submission.csv'
submission.to_csv(submission_file, index=False)
print(f"\n[OK] Submission saved to: {submission_file}")

print("\n" + "="*80)
print("DONE! Submit and watch the leaderboard!")
print("="*80)
