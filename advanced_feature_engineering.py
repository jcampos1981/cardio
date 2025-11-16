"""
CardI-HACK - Advanced Feature Engineering
1. PRS con pesos aprendidos (LASSO/Elastic Net)
2. Selección de SNPs top (mutual information)
3. Interacciones SNP-clínico
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - ADVANCED FEATURE ENGINEERING")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

print(f"[OK] Data loaded: Train {train.shape}, Test {test.shape}")

# ============================================================================
# 2. BASIC FEATURE ENGINEERING
# ============================================================================

def basic_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

train = basic_features(train)
test = basic_features(test)

# ============================================================================
# 3. ADVANCED FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*80)
print("STEP 1: WEIGHTED PRS WITH LASSO/ELASTIC NET")
print("="*80)

# Prepare SNP data
snp_cols_priority = [f'SNP{i}' for i in range(1, 76)]
X_snps_train = train[snp_cols_priority].fillna(0).values
X_snps_test = test[snp_cols_priority].fillna(0).values

y_mace = train['OUTCOME MACE'].values
y_severity = train['OUTCOME SEVERITY'].values

# Learn PRS weights for MACE using LASSO
print("\nLearning PRS weights for MACE...")
lasso_mace = LassoCV(cv=5, random_state=42, max_iter=2000, n_jobs=-1)
lasso_mace.fit(X_snps_train, y_mace)

prs_weights_mace = lasso_mace.coef_
non_zero_mace = np.sum(prs_weights_mace != 0)
print(f"  Selected {non_zero_mace}/75 SNPs with LASSO")
print(f"  Alpha: {lasso_mace.alpha_:.4f}")

# Learn PRS weights for SEVERITY using LASSO
print("\nLearning PRS weights for SEVERITY...")
lasso_severity = LassoCV(cv=5, random_state=42, max_iter=2000, n_jobs=-1)
lasso_severity.fit(X_snps_train, y_severity)

prs_weights_severity = lasso_severity.coef_
non_zero_severity = np.sum(prs_weights_severity != 0)
print(f"  Selected {non_zero_severity}/75 SNPs with LASSO")
print(f"  Alpha: {lasso_severity.alpha_:.4f}")

# Create weighted PRS features
train['PRS_weighted_mace'] = X_snps_train @ prs_weights_mace
test['PRS_weighted_mace'] = X_snps_test @ prs_weights_mace

train['PRS_weighted_severity'] = X_snps_train @ prs_weights_severity
test['PRS_weighted_severity'] = X_snps_test @ prs_weights_severity

print(f"\n[OK] Created weighted PRS features")

# ============================================================================
# 4. SELECT TOP SNPs USING MUTUAL INFORMATION
# ============================================================================

print("\n" + "="*80)
print("STEP 2: SELECT TOP SNPs WITH MUTUAL INFORMATION")
print("="*80)

# Get all SNPs (1-288)
all_snp_cols = [f'SNP{i}' for i in range(1, 289)]
X_all_snps_train = train[all_snp_cols].fillna(0).values
X_all_snps_test = test[all_snp_cols].fillna(0).values

# Mutual information for MACE
print("\nCalculating mutual information for MACE...")
mi_mace = mutual_info_classif(X_all_snps_train, y_mace, random_state=42)
top_k_mace = 30
top_snp_idx_mace = np.argsort(mi_mace)[-top_k_mace:]
top_snp_names_mace = [all_snp_cols[i] for i in top_snp_idx_mace]

print(f"  Top {top_k_mace} SNPs for MACE:")
for i, (idx, name) in enumerate(zip(top_snp_idx_mace[-10:], top_snp_names_mace[-10:]), 1):
    print(f"    {i}. {name}: MI={mi_mace[idx]:.4f}")

# Mutual information for SEVERITY
print("\nCalculating mutual information for SEVERITY...")
mi_severity = mutual_info_classif(X_all_snps_train, y_severity, random_state=42)
top_k_severity = 30
top_snp_idx_severity = np.argsort(mi_severity)[-top_k_severity:]
top_snp_names_severity = [all_snp_cols[i] for i in top_snp_idx_severity]

print(f"  Top {top_k_severity} SNPs for SEVERITY:")
for i, (idx, name) in enumerate(zip(top_snp_idx_severity[-10:], top_snp_names_severity[-10:]), 1):
    print(f"    {i}. {name}: MI={mi_severity[idx]:.4f}")

print(f"\n[OK] Selected top SNPs using mutual information")

# ============================================================================
# 5. CREATE SNP-CLINICAL INTERACTIONS
# ============================================================================

print("\n" + "="*80)
print("STEP 3: CREATE SNP-CLINICAL INTERACTIONS")
print("="*80)

# Top clinical features
clinical_important = ['Age_Baseline', 'Epaiss_max', 'FEVG', 'Diam_OG', 'age_thickness']

# Take top 5 SNPs from each MI analysis
top_5_snps_mace = top_snp_names_mace[-5:]
top_5_snps_severity = top_snp_names_severity[-5:]
top_snps_combined = list(set(top_5_snps_mace + top_5_snps_severity))

print(f"\nCreating interactions between {len(top_snps_combined)} top SNPs and {len(clinical_important)} clinical features...")

interaction_count = 0
for snp in top_snps_combined:
    for clinical in clinical_important:
        interaction_name = f'{snp}_x_{clinical}'
        train[interaction_name] = train[snp].fillna(0) * train[clinical].fillna(0)
        test[interaction_name] = test[snp].fillna(0) * test[clinical].fillna(0)
        interaction_count += 1

print(f"[OK] Created {interaction_count} SNP-clinical interactions")

# ============================================================================
# 6. PREPARE FINAL FEATURE SET
# ============================================================================

print("\n" + "="*80)
print("PREPARING FINAL FEATURE SET")
print("="*80)

# Original clinical features
clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Genre', 'Epaiss_max',
                     'Gradient', 'TVNS', 'FEVG', 'ATCD_MS', 'SYNCOPE', 'Diam_OG',
                     'Variant.Pathogene']

# All features to use
features_to_use = (
    clinical_features +
    ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa'] +
    ['PRS_weighted_mace', 'PRS_weighted_severity'] +
    all_snp_cols +
    [col for col in train.columns if '_x_' in col]  # All interactions
)

# Filter only existing columns
target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
features_to_use = [f for f in features_to_use if f in train.columns and f not in target_cols + [id_col]]

X_train = train[features_to_use].copy()
X_test = test[[f for f in features_to_use if f in test.columns]].copy()

# Impute missing values
X_train = X_train.fillna(X_train.median())
X_test = X_test.fillna(X_train.median())

# Standardize clinical and engineered features
features_to_scale = (
    clinical_features +
    ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa',
     'PRS_weighted_mace', 'PRS_weighted_severity'] +
    [col for col in X_train.columns if '_x_' in col]
)
features_to_scale = [f for f in features_to_scale if f in X_train.columns]

scaler = StandardScaler()
X_train[features_to_scale] = scaler.fit_transform(X_train[features_to_scale])
X_test[features_to_scale] = scaler.transform(X_test[features_to_scale])

print(f"\n[OK] Final feature set: {X_train.shape[1]} features")
print(f"  - Original features: {len(clinical_features) + 4}")
print(f"  - SNPs: {len(all_snp_cols)}")
print(f"  - Weighted PRS: 2")
print(f"  - Interactions: {interaction_count}")

# ============================================================================
# 7. TRAIN MODELS WITH ADVANCED FEATURES
# ============================================================================

print("\n" + "="*80)
print("TRAINING MODELS WITH ADVANCED FEATURES")
print("="*80)

# Model parameters (same as optimized)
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

# Original weights
mace_weights = {0: 1, 1: 3, 2: 4}
severity_weights = {0: 1.5, 1: 1.0}

sample_weights_mace = np.array([mace_weights[y] for y in y_mace])
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

# Cross-validation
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

# Apply calibration
severity_test_preds_calibrated = np.zeros(len(X_test))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

# ============================================================================
# 8. CALCULATE FINAL METRICS
# ============================================================================

print("\n" + "="*80)
print("FINAL METRICS")
print("="*80)

qwk_final = cohen_kappa_score(y_mace, mace_oof_preds_class, weights='quadratic')

severity_oof_cal_clipped = np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
sample_weights_logloss = np.array([severity_weights[y] for y in y_severity])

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

# ============================================================================
# 9. COMPARISON
# ============================================================================

print("\n" + "="*80)
print("SCORE COMPARISON")
print("="*80)

scores = [
    ('Baseline', 0.0382),
    ('Optimized', 0.1503),
    ('+ Calibration', 0.1713),
    ('+ Advanced Features (NEW)', score_final)
]

print("\nScore Evolution:")
for name, s in scores:
    bar = "#" * int(s * 20)
    improvement = ""
    if name == '+ Advanced Features (NEW)':
        diff = s - 0.1713
        improvement = f" ({diff:+.4f})"
    print(f"  {name:35s} {s:.4f} {bar}{improvement}")

# ============================================================================
# 10. GENERATE SUBMISSION
# ============================================================================

test_ids = test['trustii_id'].values

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

submission_file = 'cardihack_submission_advanced_features.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")

print("\n" + "="*80)
print("ADVANCED FEATURE ENGINEERING COMPLETE")
print("="*80)

if score_final > 0.1713:
    print(f"\nSUCCESS! Improved by {score_final - 0.1713:.4f} points")
    print(f"\nUse file: {submission_file} (Score: {score_final:.4f})")
else:
    print(f"\nScore did not improve: {score_final:.4f} vs 0.1713")
    print(f"Difference: {score_final - 0.1713:+.4f}")
    print(f"\nRecommendation: Use cardihack_submission_calibrated.csv (Score: 0.1713)")
