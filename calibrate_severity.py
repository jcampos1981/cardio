"""
CardI-HACK - Isotonic Calibration for SEVERITY
Calibra las probabilidades de SEVERITY usando isotonic regression
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - ISOTONIC CALIBRATION FOR SEVERITY")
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

X_train = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

X_test = test[test_feature_cols].copy()
test_ids = test['trustii_id'].values

X_train = X_train.fillna(X_train.median())
X_test = X_test.fillna(X_train.median())

clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                     'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                     'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler = StandardScaler()
X_train[clinical_features] = scaler.fit_transform(X_train[clinical_features])
X_test[clinical_features] = scaler.transform(X_test[clinical_features])

print(f"[OK] Data loaded: {X_train.shape}")

# ============================================================================
# 2. MODEL PARAMETERS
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

mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

# ============================================================================
# 3. GENERATE OUT-OF-FOLD PREDICTIONS AND CALIBRATE
# ============================================================================

print("\n" + "="*80)
print("TRAINING MODELS AND APPLYING ISOTONIC CALIBRATION")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train), dtype=int)
severity_oof_preds_raw = np.zeros(len(X_train))
severity_oof_preds_calibrated = np.zeros(len(X_train))

mace_test_preds = np.zeros(len(X_test))
severity_test_preds_raw = np.zeros(len(X_test))

calibrators = []

print("\nTraining with 5-Fold CV and calibrating...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_mace), 1):
    print(f"\nFold {fold}/5...")

    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr_mace, y_val_mace = y_mace[train_idx], y_mace[val_idx]
    w_tr_mace = sample_weights_mace[train_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr_mace, weight=w_tr_mace)
    val_data = lgb.Dataset(X_val, label=y_val_mace, reference=train_data)

    model_mace = lgb.train(
        params_mace,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_proba = model_mace.predict(X_val, num_iteration=model_mace.best_iteration)
    val_preds_class = np.argmax(val_preds_proba, axis=1)
    mace_oof_preds_class[val_idx] = val_preds_class

    test_preds_proba = model_mace.predict(X_test, num_iteration=model_mace.best_iteration)
    mace_test_preds += np.argmax(test_preds_proba, axis=1) / n_folds

    y_tr_sev, y_val_sev = y_severity[train_idx], y_severity[val_idx]
    w_tr_sev = sample_weights_severity[train_idx]

    train_data_sev = lgb.Dataset(X_tr, label=y_tr_sev, weight=w_tr_sev)
    val_data_sev = lgb.Dataset(X_val, label=y_val_sev, reference=train_data_sev)

    model_severity = lgb.train(
        params_severity,
        train_data_sev,
        num_boost_round=500,
        valid_sets=[val_data_sev],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_sev_raw = model_severity.predict(X_val, num_iteration=model_severity.best_iteration)
    severity_oof_preds_raw[val_idx] = val_preds_sev_raw

    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_preds_sev_raw, y_val_sev)
    calibrators.append(calibrator)

    val_preds_sev_calibrated = calibrator.transform(val_preds_sev_raw)
    severity_oof_preds_calibrated[val_idx] = val_preds_sev_calibrated

    test_preds_sev_raw = model_severity.predict(X_test, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

    print(f"  Calibrator fitted")

mace_test_preds_final = np.round(mace_test_preds).astype(int)

print("\n[OK] Training and calibration complete")

# ============================================================================
# 4. APPLY CALIBRATION TO TEST SET
# ============================================================================

print("\n" + "="*80)
print("APPLYING CALIBRATION TO TEST SET")
print("="*80)

severity_test_preds_calibrated = np.zeros(len(X_test))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

print(f"[OK] Test predictions calibrated")

# ============================================================================
# 5. CALCULATE METRICS - BEFORE AND AFTER CALIBRATION
# ============================================================================

print("\n" + "="*80)
print("METRICS COMPARISON")
print("="*80)

qwk = cohen_kappa_score(y_mace, mace_oof_preds_class, weights='quadratic')

severity_oof_raw_clipped = np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
severity_oof_cal_clipped = np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)

sample_weights_logloss = np.array([severity_weights[y] for y in y_severity])

weighted_logloss_raw = log_loss(y_severity, severity_oof_raw_clipped,
                                sample_weight=sample_weights_logloss)
weighted_logloss_cal = log_loss(y_severity, severity_oof_cal_clipped,
                               sample_weight=sample_weights_logloss)

dummy_prob = y_severity.mean()
dummy_preds = np.full_like(y_severity, dummy_prob, dtype=float)
dummy_logloss = log_loss(y_severity, dummy_preds, sample_weight=sample_weights_logloss)

worst_preds_extreme = np.where(y_severity == 1, 0.001, 0.999)
worst_logloss = log_loss(y_severity, worst_preds_extreme, sample_weight=sample_weights_logloss)

def rescale_logloss(wll, dll, worst_ll):
    if wll <= dll:
        return 1 - (wll / dll)
    else:
        return (wll - dll) / (worst_ll - dll)

rescaled_raw = rescale_logloss(weighted_logloss_raw, dummy_logloss, worst_logloss)
rescaled_cal = rescale_logloss(weighted_logloss_cal, dummy_logloss, worst_logloss)

alpha = 0.7
score_raw = alpha * qwk + (1 - alpha) * rescaled_raw
score_cal = alpha * qwk + (1 - alpha) * rescaled_cal

print("\nBEFORE CALIBRATION:")
print(f"  QWK (MACE): {qwk:.4f}")
print(f"  Weighted Log Loss (SEVERITY): {weighted_logloss_raw:.4f}")
print(f"  Rescaled Log Loss: {rescaled_raw:.4f}")
print(f"  SCORE: {score_raw:.4f}")

print("\nAFTER ISOTONIC CALIBRATION:")
print(f"  QWK (MACE): {qwk:.4f}")
print(f"  Weighted Log Loss (SEVERITY): {weighted_logloss_cal:.4f}")
print(f"  Rescaled Log Loss: {rescaled_cal:.4f}")
print(f"  SCORE: {score_cal:.4f}")

print("\n" + "="*80)
print("IMPROVEMENT:")
print(f"  Weighted Log Loss: {weighted_logloss_raw:.4f} -> {weighted_logloss_cal:.4f} ({weighted_logloss_raw - weighted_logloss_cal:+.4f})")
print(f"  Rescaled Log Loss: {rescaled_raw:.4f} -> {rescaled_cal:.4f} ({rescaled_cal - rescaled_raw:+.4f})")
print(f"  FINAL SCORE: {score_raw:.4f} -> {score_cal:.4f} ({score_cal - score_raw:+.4f})")
print(f"  Improvement: {(score_cal - score_raw)/score_raw*100:+.2f}%")
print("="*80)

# ============================================================================
# 6. GENERATE SUBMISSION
# ============================================================================

print("\n" + "="*80)
print("GENERATING CALIBRATED SUBMISSION")
print("="*80)

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

print(f"\nPrediction summary:")
print(f"MACE distribution:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY - RAW:")
print(f"  Range: [{severity_test_preds_raw.min():.4f}, {severity_test_preds_raw.max():.4f}]")
print(f"  Mean: {severity_test_preds_raw.mean():.4f}")
print(f"\nSEVERITY - CALIBRATED:")
print(f"  Range: [{severity_test_preds_calibrated.min():.4f}, {severity_test_preds_calibrated.max():.4f}]")
print(f"  Mean: {severity_test_preds_calibrated.mean():.4f}")

submission_file = 'cardihack_submission_calibrated.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Calibrated submission saved to: {submission_file}")

print("\n" + "="*80)
print("CALIBRATION COMPLETE")
print("="*80)

if score_cal > score_raw:
    print(f"\nSUCCESS! Score improved by {score_cal - score_raw:.4f} points")
    print(f"Use file: {submission_file}")
else:
    print(f"\nWARNING: Score did not improve ({score_cal - score_raw:+.4f})")
    print(f"Consider using original submission instead")
