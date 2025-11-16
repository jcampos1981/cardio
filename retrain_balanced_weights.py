"""
CardI-HACK - Retrain with Balanced Weights
1. SEVERITY: {0:1.5, 1:1} -> {0:1.0, 1:2.5}
2. MACE: {0:1, 1:3, 2:4} -> {0:1, 1:6, 2:4}
3. Aplica calibración isotónica al final
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss, confusion_matrix
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - RETRAIN WITH BALANCED WEIGHTS")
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
# 2. NEW BALANCED WEIGHTS
# ============================================================================

print("\n" + "="*80)
print("WEIGHT CONFIGURATION")
print("="*80)

print("\nMAC WEIGHTS:")
print("  OLD: {0: 1, 1: 3, 2: 4}")
mace_weights_new = {0: 1, 1: 6, 2: 4}
print(f"  NEW: {mace_weights_new}")
print("  -> Doubled weight for class 1 to improve detection")

print("\nSEVERITY WEIGHTS:")
print("  OLD: {0: 1.5, 1: 1.0}")
severity_weights_new = {0: 1.0, 1: 2.5}
print(f"  NEW: {severity_weights_new}")
print("  -> Increased weight for class 1 to improve recall")

sample_weights_mace = np.array([mace_weights_new[y] for y in y_mace])
sample_weights_severity = np.array([severity_weights_new[y] for y in y_severity])

# ============================================================================
# 3. MODEL PARAMETERS (same as optimized)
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

# ============================================================================
# 4. TRAIN WITH NEW WEIGHTS
# ============================================================================

print("\n" + "="*80)
print("TRAINING WITH NEW BALANCED WEIGHTS")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train), dtype=int)
severity_oof_preds_raw = np.zeros(len(X_train))
severity_oof_preds_calibrated = np.zeros(len(X_train))

mace_test_preds = np.zeros(len(X_test))
severity_test_preds_raw = np.zeros(len(X_test))

calibrators = []
qwk_scores = []

print("\nTraining 5-Fold CV...")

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

    qwk = cohen_kappa_score(y_val_mace, val_preds_class, weights='quadratic')
    qwk_scores.append(qwk)
    print(f"  MACE QWK: {qwk:.4f}")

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

mace_test_preds_final = np.round(mace_test_preds).astype(int)

print("\n[OK] Training complete")
print(f"Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

# ============================================================================
# 5. APPLY CALIBRATION TO TEST SET
# ============================================================================

severity_test_preds_calibrated = np.zeros(len(X_test))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

print("[OK] Test predictions calibrated")

# ============================================================================
# 6. CALCULATE METRICS
# ============================================================================

print("\n" + "="*80)
print("METRICS EVALUATION")
print("="*80)

qwk_final = cohen_kappa_score(y_mace, mace_oof_preds_class, weights='quadratic')

severity_oof_cal_clipped = np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
sample_weights_logloss = np.array([severity_weights_new[y] for y in y_severity])

weighted_logloss = log_loss(y_severity, severity_oof_cal_clipped,
                            sample_weight=sample_weights_logloss)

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

severity_preds_class = (severity_oof_preds_calibrated > 0.5).astype(int)
cm_severity = confusion_matrix(y_severity, severity_preds_class)
print("\nSEVERITY Confusion Matrix:")
print("         Predicted")
print("         0    1")
print("Actual")
for i, row in enumerate(cm_severity):
    print(f"   {i}   {row[0]:4d} {row[1]:4d}")

tp = cm_severity[1,1]
fn = cm_severity[1,0]
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
print(f"\nSEVERITY Recall: {recall:.4f} ({tp}/{tp+fn} positives detected)")

# ============================================================================
# 7. COMPARE WITH PREVIOUS VERSIONS
# ============================================================================

print("\n" + "="*80)
print("SCORE COMPARISON")
print("="*80)

scores_comparison = [
    ("Baseline (no optimization)", 0.0382),
    ("Optimized (Optuna)", 0.1503),
    ("+ Isotonic Calibration", 0.1713),
    ("+ Balanced Weights (NEW)", score_final)
]

print("\nScore Evolution:")
for name, score in scores_comparison:
    bar = "#" * int(score * 20)
    print(f"  {name:35s} {score:.4f} {bar}")

print(f"\nTotal improvement: {score_final - 0.0382:.4f} (+{(score_final/0.0382 - 1)*100:.1f}%)")
print(f"From previous best: {score_final - 0.1713:.4f} (+{(score_final - 0.1713)/0.1713*100:.1f}%)")

# ============================================================================
# 8. GENERATE SUBMISSION
# ============================================================================

print("\n" + "="*80)
print("GENERATING FINAL SUBMISSION")
print("="*80)

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

print(f"\nPrediction summary:")
print(f"MACE distribution:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY:")
print(f"  Range: [{submission['OUTCOME SEVERITY'].min():.4f}, {submission['OUTCOME SEVERITY'].max():.4f}]")
print(f"  Mean: {submission['OUTCOME SEVERITY'].mean():.4f}")

submission_file = 'cardihack_submission_final_balanced.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Final submission saved to: {submission_file}")

print("\n" + "="*80)
print("TRAINING WITH BALANCED WEIGHTS COMPLETE")
print("="*80)

if score_final > 0.1713:
    improvement = score_final - 0.1713
    print(f"\nSUCCESS! Score improved by {improvement:.4f} points")
    print(f"New best score: {score_final:.4f}")
    print(f"\nUse file: {submission_file}")
else:
    print(f"\nWARNING: Score did not improve over calibrated version")
    print(f"Current: {score_final:.4f} vs Previous: 0.1713")
    print(f"Consider using cardihack_submission_calibrated.csv instead")
