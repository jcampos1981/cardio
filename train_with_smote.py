"""
CardI-HACK - Training with Random Oversampling
Aplica Random Oversampling para balancear clases minoritarias
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss, confusion_matrix
from imblearn.over_sampling import RandomOverSampler
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - TRAINING WITH RANDOM OVERSAMPLING")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

def engineer_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

train = engineer_features(train)
test = engineer_features(test)

target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
feature_cols = [col for col in train.columns if col not in target_cols + [id_col]]
test_feature_cols = [col for col in feature_cols if col in test.columns]

X_train_original = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

X_test = test[test_feature_cols].copy()
test_ids = test['trustii_id'].values

X_train_original = X_train_original.fillna(X_train_original.median())
X_test = X_test.fillna(X_train_original.median())

print(f"[OK] Data loaded: {X_train_original.shape}")

# ============================================================================
# 2. ANALYZE CLASS DISTRIBUTION
# ============================================================================

print("\n" + "="*80)
print("ORIGINAL CLASS DISTRIBUTION")
print("="*80)

print("\nMAC:")
mace_counts = np.bincount(y_mace)
for i, count in enumerate(mace_counts):
    print(f"  Class {i}: {count} ({count/len(y_mace)*100:.1f}%)")

print("\nSEVERITY:")
severity_counts = np.bincount(y_severity)
for i, count in enumerate(severity_counts):
    print(f"  Class {i}: {count} ({count/len(y_severity)*100:.1f}%)")

# ============================================================================
# 3. MODEL PARAMETERS
# ============================================================================

params_mace = {
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.08341106432362087,
    'max_depth': 3,
    'num_leaves': 98,
    'min_child_samples': 43,
    'subsample': 0.6849356442713105,
    'colsample_bytree': 0.6727299868828402,
    'reg_alpha': 0.18340450985343382,
    'reg_lambda': 0.3042422429595377,
    'min_split_gain': 0.5247564316322378,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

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

# Original weights (para evaluación)
mace_weights = {0: 1, 1: 3, 2: 4}
severity_weights = {0: 1.5, 1: 1.0}

# ============================================================================
# 4. TRAIN WITH SMOTE
# ============================================================================

print("\n" + "="*80)
print("TRAINING WITH SMOTE")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train_original), dtype=int)
severity_oof_preds_raw = np.zeros(len(X_train_original))
severity_oof_preds_calibrated = np.zeros(len(X_train_original))

mace_test_preds = np.zeros(len(X_test))
severity_test_preds_raw = np.zeros(len(X_test))

calibrators = []
qwk_scores = []

print("\nTraining 5-Fold CV with Random Oversampling...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_original, y_mace), 1):
    print(f"\n{'='*60}")
    print(f"Fold {fold}/5")
    print(f"{'='*60}")

    X_tr, X_val = X_train_original.iloc[train_idx].copy(), X_train_original.iloc[val_idx].copy()
    y_tr_mace, y_val_mace = y_mace[train_idx], y_mace[val_idx]
    y_tr_sev, y_val_sev = y_severity[train_idx], y_severity[val_idx]

    # ========================================================================
    # RANDOM OVERSAMPLING FOR MACE
    # ========================================================================

    print("\nApplying Random Oversampling for MACE...")
    print(f"  Original distribution: {np.bincount(y_tr_mace)}")

    # Strategy: oversample minority classes to 40-50% of majority
    sampling_strategy_mace = {
        0: int(np.sum(y_tr_mace == 0)),  # Keep class 0 as is
        1: int(np.sum(y_tr_mace == 0) * 0.4),  # Boost class 1 to 40% of class 0
        2: int(np.sum(y_tr_mace == 0) * 0.5)   # Boost class 2 to 50% of class 0
    }

    ros_mace = RandomOverSampler(sampling_strategy=sampling_strategy_mace, random_state=42)
    X_tr_mace_resampled, y_tr_mace_resampled = ros_mace.fit_resample(X_tr, y_tr_mace)

    print(f"  After oversampling: {np.bincount(y_tr_mace_resampled)}")
    print(f"  Added {len(X_tr_mace_resampled) - len(X_tr)} duplicated samples")

    # Scale features
    clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                         'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                         'lvef_age', 'bmi_bsa', 'PRS_simple']

    scaler_mace = StandardScaler()
    X_tr_mace_resampled[clinical_features] = scaler_mace.fit_transform(X_tr_mace_resampled[clinical_features])
    X_val_scaled = X_val.copy()
    X_val_scaled[clinical_features] = scaler_mace.transform(X_val[clinical_features])

    # Train MACE model with SMOTE data
    sample_weights_mace = np.array([mace_weights[y] for y in y_tr_mace_resampled])

    train_data = lgb.Dataset(X_tr_mace_resampled, label=y_tr_mace_resampled, weight=sample_weights_mace)
    val_data = lgb.Dataset(X_val_scaled, label=y_val_mace, reference=train_data)

    model_mace = lgb.train(
        params_mace,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_proba = model_mace.predict(X_val_scaled, num_iteration=model_mace.best_iteration)
    val_preds_class = np.argmax(val_preds_proba, axis=1)
    mace_oof_preds_class[val_idx] = val_preds_class

    qwk = cohen_kappa_score(y_val_mace, val_preds_class, weights='quadratic')
    qwk_scores.append(qwk)
    print(f"\n  MACE QWK: {qwk:.4f}")

    # Predict on test
    X_test_scaled = X_test.copy()
    X_test_scaled[clinical_features] = scaler_mace.transform(X_test[clinical_features])
    test_preds_proba = model_mace.predict(X_test_scaled, num_iteration=model_mace.best_iteration)
    mace_test_preds += np.argmax(test_preds_proba, axis=1) / n_folds

    # ========================================================================
    # RANDOM OVERSAMPLING FOR SEVERITY
    # ========================================================================

    print("\nApplying Random Oversampling for SEVERITY...")
    print(f"  Original distribution: {np.bincount(y_tr_sev)}")

    # Strategy: oversample class 1 to 60% of class 0
    sampling_strategy_sev = {
        0: int(np.sum(y_tr_sev == 0)),
        1: int(np.sum(y_tr_sev == 0) * 0.6)
    }

    ros_sev = RandomOverSampler(sampling_strategy=sampling_strategy_sev, random_state=42)
    X_tr_sev_resampled, y_tr_sev_resampled = ros_sev.fit_resample(X_tr, y_tr_sev)

    print(f"  After oversampling: {np.bincount(y_tr_sev_resampled)}")
    print(f"  Added {len(X_tr_sev_resampled) - len(X_tr)} duplicated samples")

    # Scale features
    scaler_sev = StandardScaler()
    X_tr_sev_resampled[clinical_features] = scaler_sev.fit_transform(X_tr_sev_resampled[clinical_features])
    X_val_scaled_sev = X_val.copy()
    X_val_scaled_sev[clinical_features] = scaler_sev.transform(X_val[clinical_features])

    # Train SEVERITY model with SMOTE data
    sample_weights_severity = np.array([severity_weights[y] for y in y_tr_sev_resampled])

    train_data_sev = lgb.Dataset(X_tr_sev_resampled, label=y_tr_sev_resampled, weight=sample_weights_severity)
    val_data_sev = lgb.Dataset(X_val_scaled_sev, label=y_val_sev, reference=train_data_sev)

    model_severity = lgb.train(
        params_severity,
        train_data_sev,
        num_boost_round=500,
        valid_sets=[val_data_sev],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_sev_raw = model_severity.predict(X_val_scaled_sev, num_iteration=model_severity.best_iteration)
    severity_oof_preds_raw[val_idx] = val_preds_sev_raw

    # Calibrate
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_preds_sev_raw, y_val_sev)
    calibrators.append(calibrator)

    val_preds_sev_calibrated = calibrator.transform(val_preds_sev_raw)
    severity_oof_preds_calibrated[val_idx] = val_preds_sev_calibrated

    # Predict on test
    X_test_scaled_sev = X_test.copy()
    X_test_scaled_sev[clinical_features] = scaler_sev.transform(X_test[clinical_features])
    test_preds_sev_raw = model_severity.predict(X_test_scaled_sev, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

mace_test_preds_final = np.round(mace_test_preds).astype(int)

print(f"\n{'='*80}")
print(f"Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
print(f"{'='*80}")

# Apply calibration to test
severity_test_preds_calibrated = np.zeros(len(X_test))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

# ============================================================================
# 5. CALCULATE METRICS
# ============================================================================

print("\n" + "="*80)
print("FINAL METRICS")
print("="*80)

qwk_final = cohen_kappa_score(y_mace, mace_oof_preds_class, weights='quadratic')

severity_oof_cal_clipped = np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
sample_weights_logloss = np.array([severity_weights[y] for y in y_severity])

weighted_logloss = log_loss(y_severity, severity_oof_cal_clipped, sample_weight=sample_weights_logloss)

dummy_prob = y_severity.mean()
dummy_preds = np.full_like(y_severity, dummy_prob, dtype=float)
dummy_logloss = log_loss(y_severity, dummy_preds, sample_weight=sample_weights_logloss)

worst_preds_extreme = np.where(y_severity == 1, 0.001, 0.999)
worst_logloss = log_loss(y_severity, worst_preds_extreme, sample_weight=sample_weights_logloss)

if weighted_logloss <= dummy_logloss:
    rescaled_logloss = 1 - (weighted_logloss / dummy_logloss)
else:
    rescaled_logloss = (weighted_logloss - dummy_logloss) / (worst_logloss - dummy_logloss)

alpha = 0.7
score_final = alpha * qwk_final + (1 - alpha) * rescaled_logloss

print(f"\nQWK (MACE): {qwk_final:.4f}")
print(f"Weighted Log Loss (SEVERITY): {weighted_logloss:.4f}")
print(f"Rescaled Log Loss: {rescaled_logloss:.4f}")
print(f"\nFINAL SCORE: {score_final:.4f}")

# ============================================================================
# 6. CONFUSION MATRICES
# ============================================================================

print("\n" + "="*80)
print("CONFUSION MATRICES")
print("="*80)

cm_mace = confusion_matrix(y_mace, mace_oof_preds_class)
print("\nMAC Confusion Matrix:")
print("         Predicted")
print("         0    1    2")
print("Actual")
for i, row in enumerate(cm_mace):
    print(f"   {i}   {row[0]:4d} {row[1]:4d} {row[2]:4d}")

print(f"\nMAC Class Distribution:")
print(f"  True:      {np.bincount(y_mace)}")
print(f"  Predicted: {np.bincount(mace_oof_preds_class)}")

# ============================================================================
# 7. COMPARISON
# ============================================================================

print("\n" + "="*80)
print("SCORE COMPARISON")
print("="*80)

scores = [
    ('Baseline', 0.0382),
    ('Optimized', 0.1503),
    ('+ Calibration', 0.1713),
    ('+ Oversampling (NEW)', score_final)
]

print("\nScore Evolution:")
for name, s in scores:
    bar = "#" * int(s * 20)
    improvement = ""
    if name == '+ Oversampling (NEW)':
        diff = s - 0.1713
        improvement = f" ({diff:+.4f})"
    print(f"  {name:25s} {s:.4f} {bar}{improvement}")

# ============================================================================
# 8. GENERATE SUBMISSION
# ============================================================================

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

submission_file = 'cardihack_submission_oversampled.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")

print("\n" + "="*80)
print("OVERSAMPLING TRAINING COMPLETE")
print("="*80)

if score_final > 0.1713:
    print(f"\nSUCCESS! Improved by {score_final - 0.1713:.4f} points")
    print(f"\nUse file: {submission_file} (Score: {score_final:.4f})")
else:
    print(f"\nScore did not improve: {score_final:.4f} vs 0.1713")
    print(f"Difference: {score_final - 0.1713:+.4f}")
    print(f"\nRecommendation: Use cardihack_submission_calibrated.csv (Score: 0.1713)")
