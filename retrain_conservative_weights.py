"""
CardI-HACK - Retrain with CONSERVATIVE Balanced Weights
Ajuste más suave que no desestabilice el modelo:
1. MACE: {0:1, 1:3, 2:4} -> {0:1, 1:4.5, 2:4} (más suave)
2. SEVERITY: {0:1.5, 1:1} -> {0:1.5, 1:1.75} (incremento moderado)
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
print("CARDIHACK - RETRAIN WITH CONSERVATIVE BALANCED WEIGHTS")
print("="*80)

# Load data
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

# CONSERVATIVE WEIGHTS
print("\n" + "="*80)
print("CONSERVATIVE WEIGHT CONFIGURATION")
print("="*80)

print("\nMAC WEIGHTS:")
print("  ORIGINAL: {0: 1, 1: 3, 2: 4}")
print("  AGGRESSIVE (failed): {0: 1, 1: 6, 2: 4}")
mace_weights_new = {0: 1, 1: 4.5, 2: 4}
print(f"  CONSERVATIVE (new): {mace_weights_new}")

print("\nSEVERITY WEIGHTS:")
print("  ORIGINAL: {0: 1.5, 1: 1.0}")
print("  AGGRESSIVE (failed): {0: 1.0, 1: 2.5}")
severity_weights_new = {0: 1.5, 1: 1.75}
print(f"  CONSERVATIVE (new): {severity_weights_new}")

sample_weights_mace = np.array([mace_weights_new[y] for y in y_mace])
sample_weights_severity = np.array([severity_weights_new[y] for y in y_severity])

# Model parameters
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

# Train with conservative weights
print("\n" + "="*80)
print("TRAINING WITH CONSERVATIVE WEIGHTS")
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
    print(f"\nFold {fold}/5...", end=" ")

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
    print(f"QWK: {qwk:.4f}")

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

print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

# Apply calibration to test
severity_test_preds_calibrated = np.zeros(len(X_test))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

# Calculate metrics
print("\n" + "="*80)
print("FINAL METRICS")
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

# Comparison
print("\n" + "="*80)
print("SCORE COMPARISON")
print("="*80)

scores = [
    ('Baseline', 0.0382),
    ('Optimized', 0.1503),
    ('+ Calibration', 0.1713),
    ('+ Aggressive Weights (failed)', 0.1216),
    ('+ Conservative Weights (NEW)', score_final)
]

print("\nScore Evolution:")
for name, s in scores:
    bar = "#" * int(s * 20)
    print(f"  {name:35s} {s:.4f} {bar}")

if score_final > 0.1713:
    print(f"\nSUCCESS! Improved by {score_final - 0.1713:.4f} points")
elif score_final > 0.1216:
    print(f"\nBetter than aggressive, but still below calibrated baseline")
    print(f"Difference: {score_final - 0.1713:+.4f}")
else:
    print(f"\nWARNING: Still worse than best version")

# Generate submission
submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

submission_file = 'cardihack_submission_conservative.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")

print("\n" + "="*80)
print("RECOMMENDATION:")
print("="*80)

if score_final > 0.1713:
    print(f"\nUse: {submission_file} (Score: {score_final:.4f})")
else:
    print(f"\nUse: cardihack_submission_calibrated.csv (Score: 0.1713)")
    print(f"Current attempt scored {score_final:.4f} - not better")
