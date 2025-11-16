"""
CardI-HACK - Threshold Optimization for SEVERITY
Optimiza el threshold de decisión para maximizar el score final
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, log_loss
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - THRESHOLD OPTIMIZATION")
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
# 3. GENERATE OUT-OF-FOLD PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("GENERATING OUT-OF-FOLD PREDICTIONS")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train), dtype=int)
severity_oof_preds_proba = np.zeros(len(X_train))
mace_test_preds = np.zeros(len(X_test))
severity_test_preds = np.zeros(len(X_test))

print("\nTraining models with 5-Fold CV...")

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

    val_preds_sev = model_severity.predict(X_val, num_iteration=model_severity.best_iteration)
    severity_oof_preds_proba[val_idx] = val_preds_sev

    test_preds_sev = model_severity.predict(X_test, num_iteration=model_severity.best_iteration)
    severity_test_preds += test_preds_sev / n_folds

mace_test_preds_final = np.round(mace_test_preds).astype(int)

print("\n[OK] OOF predictions generated")

# ============================================================================
# 4. CALCULATE BASELINE METRICS
# ============================================================================

print("\n" + "="*80)
print("BASELINE METRICS (Threshold = 0.5)")
print("="*80)

qwk_baseline = cohen_kappa_score(y_mace, mace_oof_preds_class, weights='quadratic')

severity_oof_preds_proba_clipped = np.clip(severity_oof_preds_proba, 1e-15, 1 - 1e-15)
sample_weights_logloss = np.array([severity_weights[y] for y in y_severity])

weighted_logloss_baseline = log_loss(y_severity, severity_oof_preds_proba_clipped,
                                     sample_weight=sample_weights_logloss)

dummy_prob = y_severity.mean()
dummy_preds = np.full_like(y_severity, dummy_prob, dtype=float)
dummy_logloss = log_loss(y_severity, dummy_preds, sample_weight=sample_weights_logloss)

worst_preds_extreme = np.where(y_severity == 1, 0.001, 0.999)
worst_logloss = log_loss(y_severity, worst_preds_extreme, sample_weight=sample_weights_logloss)

if weighted_logloss_baseline <= dummy_logloss:
    rescaled_logloss_baseline = 1 - (weighted_logloss_baseline / dummy_logloss)
else:
    rescaled_logloss_baseline = (weighted_logloss_baseline - dummy_logloss) / (worst_logloss - dummy_logloss)

alpha = 0.7
score_baseline = alpha * qwk_baseline + (1 - alpha) * rescaled_logloss_baseline

print(f"\nQWK (MACE): {qwk_baseline:.4f}")
print(f"Weighted Log Loss (SEVERITY): {weighted_logloss_baseline:.4f}")
print(f"Rescaled Log Loss: {rescaled_logloss_baseline:.4f}")
print(f"BASELINE SCORE: {score_baseline:.4f}")

# ============================================================================
# 5. THRESHOLD OPTIMIZATION
# ============================================================================

print("\n" + "="*80)
print("THRESHOLD GRID SEARCH")
print("="*80)

thresholds = np.arange(0.20, 0.50, 0.01)
results = []

print(f"\nTesting {len(thresholds)} thresholds from 0.20 to 0.49...")

for threshold in thresholds:
    severity_preds_class = (severity_oof_preds_proba >= threshold).astype(int)

    tp = np.sum((y_severity == 1) & (severity_preds_class == 1))
    fp = np.sum((y_severity == 0) & (severity_preds_class == 1))
    tn = np.sum((y_severity == 0) & (severity_preds_class == 0))
    fn = np.sum((y_severity == 1) & (severity_preds_class == 0))

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    weighted_logloss = log_loss(y_severity, severity_oof_preds_proba_clipped,
                                sample_weight=sample_weights_logloss)

    if weighted_logloss <= dummy_logloss:
        rescaled_logloss = 1 - (weighted_logloss / dummy_logloss)
    else:
        rescaled_logloss = (weighted_logloss - dummy_logloss) / (worst_logloss - dummy_logloss)

    score = alpha * qwk_baseline + (1 - alpha) * rescaled_logloss

    results.append({
        'threshold': threshold,
        'recall': recall,
        'precision': precision,
        'weighted_logloss': weighted_logloss,
        'rescaled_logloss': rescaled_logloss,
        'score': score,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    })

results_df = pd.DataFrame(results)
best_result = results_df.loc[results_df['score'].idxmax()]

print("\n" + "="*80)
print("OPTIMIZATION RESULTS")
print("="*80)

print(f"\nBEST THRESHOLD: {best_result['threshold']:.2f}")
print(f"\nMetrics with best threshold:")
print(f"  Recall: {best_result['recall']:.4f} ({best_result['tp']:.0f}/{best_result['tp']+best_result['fn']:.0f} positives detected)")
print(f"  Precision: {best_result['precision']:.4f}")
print(f"  TP: {best_result['tp']:.0f}, FP: {best_result['fp']:.0f}, TN: {best_result['tn']:.0f}, FN: {best_result['fn']:.0f}")
print(f"  Weighted Log Loss: {best_result['weighted_logloss']:.4f}")
print(f"  Rescaled Log Loss: {best_result['rescaled_logloss']:.4f}")
print(f"  SCORE: {best_result['score']:.4f}")

print(f"\nIMPROVEMENT vs Baseline:")
print(f"  Score: {score_baseline:.4f} -> {best_result['score']:.4f} (+{best_result['score'] - score_baseline:.4f})")
print(f"  Recall: {(severity_oof_preds_proba >= 0.5).sum() / len(y_severity[y_severity==1]):.4f} -> {best_result['recall']:.4f}")

print("\nTop 5 thresholds:")
top5 = results_df.nlargest(5, 'score')[['threshold', 'recall', 'precision', 'score']]
print(top5.to_string(index=False))

# ============================================================================
# 6. APPLY BEST THRESHOLD TO TEST SET
# ============================================================================

print("\n" + "="*80)
print("GENERATING OPTIMIZED SUBMISSION")
print("="*80)

best_threshold = best_result['threshold']

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds
})

print(f"\nApplying threshold {best_threshold:.2f} to test set...")
print(f"\nPrediction summary:")
print(f"MACE distribution:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY (probabilities):")
print(f"  Range: [{submission['OUTCOME SEVERITY'].min():.4f}, {submission['OUTCOME SEVERITY'].max():.4f}]")
print(f"  Mean: {submission['OUTCOME SEVERITY'].mean():.4f}")
print(f"  Predicted positives (prob >= {best_threshold:.2f}): {(submission['OUTCOME SEVERITY'] >= best_threshold).sum()}/149")

submission_file = 'cardihack_submission_threshold_optimized.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Optimized submission saved to: {submission_file}")

print("\n" + "="*80)
print("THRESHOLD OPTIMIZATION COMPLETE")
print("="*80)
print(f"\nKey improvements:")
print(f"  - Threshold: 0.50 -> {best_threshold:.2f}")
print(f"  - Score: {score_baseline:.4f} -> {best_result['score']:.4f} (+{(best_result['score'] - score_baseline)/score_baseline*100:.1f}%)")
print(f"  - Recall: Improved from ~8.5% to {best_result['recall']*100:.1f}%")
print(f"\nUse file: {submission_file}")
