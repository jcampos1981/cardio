"""
CardI-HACK - Training with CORRECT CONSTRAINTS
SEVERITY: Only Age_Baseline, Genre, and Genetic data
MACE: All variables allowed
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import cohen_kappa_score, log_loss, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# OFFICIAL SCORING FUNCTION
# ============================================================================

def compute_cardihack_score(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    """Official CardI-HACK scoring function"""
    mace_sample_weights = compute_sample_weight(
        y=true_df["OUTCOME MACE"],
        class_weight={0: 1, 1: 3, 2: 4}
    )

    severity_sample_weights = compute_sample_weight(
        y=true_df["OUTCOME SEVERITY"],
        class_weight={1: 1, 0: 1.5}
    )

    log_loss_score = log_loss(
        true_df["OUTCOME SEVERITY"],
        pred_df["OUTCOME SEVERITY"],
        sample_weight=severity_sample_weights
    )

    ck_score = cohen_kappa_score(
        true_df["OUTCOME MACE"],
        pred_df["OUTCOME MACE"],
        weights='quadratic',
        sample_weight=mace_sample_weights
    )

    random_logloss = 0.566

    worst_logloss = log_loss(
        true_df["OUTCOME SEVERITY"],
        (~true_df["OUTCOME SEVERITY"].astype(bool)).astype(float),
        sample_weight=severity_sample_weights
    )

    rescaled_log_loss_score = (
        1 - (log_loss_score / random_logloss)
        if log_loss_score <= random_logloss
        else -(log_loss_score - random_logloss) / (worst_logloss - random_logloss)
    )

    return 0.7 * ck_score + 0.3 * rescaled_log_loss_score

print("="*80)
print("CARDIHACK - TRAINING WITH CORRECT CONSTRAINTS")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

print("\n[CONSTRAINT CHECK]")
print("SEVERITY can only use: Age_Baseline, Genre, Variant.Pathogene, SNP1-288")
print("MACE can use: ALL variables")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def engineer_features_mace(df):
    """Feature engineering for MACE - CAN USE ALL VARIABLES"""
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

def engineer_features_severity(df):
    """Feature engineering for SEVERITY - ONLY Age, Genre, Genetics"""
    df = df.copy()
    # PRS from SNP1-75 (simple sum)
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)

    # PRS from all SNPs (1-288)
    all_snp_cols = [f'SNP{i}' for i in range(1, 289)]
    df['PRS_all'] = df[all_snp_cols].sum(axis=1)

    # Age interactions with genetics
    df['age_prs'] = df['Age_Baseline'] * df['PRS_simple']
    df['age_variant'] = df['Age_Baseline'] * df['Variant.Pathogene']

    return df

train_mace = engineer_features_mace(train)
test_mace = engineer_features_mace(test)

train_severity = engineer_features_severity(train)
test_severity = engineer_features_severity(test)

# ============================================================================
# 3. PREPARE FEATURES FOR EACH MODEL
# ============================================================================

target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'

# MACE: All features allowed
mace_feature_cols = [col for col in train_mace.columns if col not in target_cols + [id_col]]
test_mace_cols = [col for col in mace_feature_cols if col in test_mace.columns]

# SEVERITY: Only Age_Baseline, Genre, Variant.Pathogene, SNPs, and engineered genetic features
severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
severity_snp_cols = [f'SNP{i}' for i in range(1, 289)]
severity_engineered = ['PRS_simple', 'PRS_all', 'age_prs', 'age_variant']
severity_feature_cols = severity_base_cols + severity_snp_cols + severity_engineered
test_severity_cols = [col for col in severity_feature_cols if col in test_severity.columns]

print(f"\n[OK] MACE features: {len(test_mace_cols)}")
print(f"[OK] SEVERITY features: {len(test_severity_cols)} (CONSTRAINED)")
print(f"\nSEVERITY features used:")
print(f"  - Age_Baseline: Yes")
print(f"  - Genre: Yes")
print(f"  - Variant.Pathogene: Yes")
print(f"  - SNPs (1-288): Yes")
print(f"  - PRS features: {severity_engineered}")
print(f"\nSEVERITY features EXCLUDED (per constraints):")
print(f"  - BMI, BSA, Epaiss_max, Gradient, FEVG, Diam_OG, TVNS, etc.")

# Extract targets
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

# Prepare datasets
X_train_mace = train_mace[mace_feature_cols].copy()
X_test_mace = test_mace[test_mace_cols].copy()

X_train_severity = train_severity[severity_feature_cols].copy()
X_test_severity = test_severity[test_severity_cols].copy()

test_ids = test['trustii_id'].values

# Fill missing values
X_train_mace = X_train_mace.fillna(X_train_mace.median())
X_test_mace = X_test_mace.fillna(X_train_mace.median())

X_train_severity = X_train_severity.fillna(X_train_severity.median())
X_test_severity = X_test_severity.fillna(X_train_severity.median())

# Scale features
clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                          'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                          'lvef_age', 'bmi_bsa', 'PRS_simple']

clinical_features_severity = ['Age_Baseline', 'PRS_simple', 'PRS_all', 'age_prs', 'age_variant']

scaler_mace = StandardScaler()
X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(X_train_mace[clinical_features_mace])
X_test_mace[clinical_features_mace] = scaler_mace.transform(X_test_mace[clinical_features_mace])

scaler_severity = StandardScaler()
X_train_severity[clinical_features_severity] = scaler_severity.fit_transform(X_train_severity[clinical_features_severity])
X_test_severity[clinical_features_severity] = scaler_severity.transform(X_test_severity[clinical_features_severity])

print(f"\n[OK] Data prepared")

# ============================================================================
# 4. MODEL PARAMETERS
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
# 5. TRAIN WITH CORRECT CONSTRAINTS
# ============================================================================

print("\n" + "="*80)
print("TRAINING WITH CORRECT CONSTRAINTS")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
severity_oof_preds_raw = np.zeros(len(X_train_severity))
severity_oof_preds_calibrated = np.zeros(len(X_train_severity))

mace_test_preds = np.zeros(len(X_test_mace))
severity_test_preds_raw = np.zeros(len(X_test_severity))

calibrators = []
qwk_scores = []

print("\nTraining 5-Fold CV with calibration...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
    print(f"\nFold {fold}/5...")

    # ========================================================================
    # TRAIN MACE MODEL (ALL FEATURES)
    # ========================================================================

    X_tr_mace, X_val_mace = X_train_mace.iloc[train_idx], X_train_mace.iloc[val_idx]
    y_tr_mace, y_val_mace = y_mace[train_idx], y_mace[val_idx]
    w_tr_mace = sample_weights_mace[train_idx]

    train_data_mace = lgb.Dataset(X_tr_mace, label=y_tr_mace, weight=w_tr_mace)
    val_data_mace = lgb.Dataset(X_val_mace, label=y_val_mace, reference=train_data_mace)

    model_mace = lgb.train(
        params_mace,
        train_data_mace,
        num_boost_round=500,
        valid_sets=[val_data_mace],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_proba_mace = model_mace.predict(X_val_mace, num_iteration=model_mace.best_iteration)
    val_preds_class_mace = np.argmax(val_preds_proba_mace, axis=1)
    mace_oof_preds_class[val_idx] = val_preds_class_mace

    qwk = cohen_kappa_score(y_val_mace, val_preds_class_mace, weights='quadratic')
    qwk_scores.append(qwk)
    print(f"  MACE QWK: {qwk:.4f}")

    test_preds_proba_mace = model_mace.predict(X_test_mace, num_iteration=model_mace.best_iteration)
    mace_test_preds += np.argmax(test_preds_proba_mace, axis=1) / n_folds

    # ========================================================================
    # TRAIN SEVERITY MODEL (CONSTRAINED FEATURES)
    # ========================================================================

    X_tr_sev, X_val_sev = X_train_severity.iloc[train_idx], X_train_severity.iloc[val_idx]
    y_tr_sev, y_val_sev = y_severity[train_idx], y_severity[val_idx]
    w_tr_sev = sample_weights_severity[train_idx]

    train_data_sev = lgb.Dataset(X_tr_sev, label=y_tr_sev, weight=w_tr_sev)
    val_data_sev = lgb.Dataset(X_val_sev, label=y_val_sev, reference=train_data_sev)

    model_severity = lgb.train(
        params_severity,
        train_data_sev,
        num_boost_round=500,
        valid_sets=[val_data_sev],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_sev_raw = model_severity.predict(X_val_sev, num_iteration=model_severity.best_iteration)
    severity_oof_preds_raw[val_idx] = val_preds_sev_raw

    # ISOTONIC CALIBRATION
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_preds_sev_raw, y_val_sev)
    calibrators.append(calibrator)

    val_preds_sev_calibrated = calibrator.transform(val_preds_sev_raw)
    severity_oof_preds_calibrated[val_idx] = val_preds_sev_calibrated

    test_preds_sev_raw = model_severity.predict(X_test_severity, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

mace_test_preds_final = np.round(mace_test_preds).astype(int)

print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

# Apply calibration to test
severity_test_preds_calibrated = np.zeros(len(X_test_severity))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

# ============================================================================
# 6. CALCULATE OFFICIAL SCORE
# ============================================================================

print("\n" + "="*80)
print("OFFICIAL SCORE (WITH CORRECT CONSTRAINTS)")
print("="*80)

true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
})

official_score = compute_cardihack_score(true_df, pred_df)

print(f"\n{'='*80}")
print(f"OFFICIAL SCORE: {official_score:.4f}")
print(f"{'='*80}")

# ============================================================================
# 7. DETAILED BREAKDOWN
# ============================================================================

print("\n" + "="*80)
print("DETAILED BREAKDOWN")
print("="*80)

mace_sample_weights = compute_sample_weight(
    y=true_df["OUTCOME MACE"],
    class_weight={0: 1, 1: 3, 2: 4}
)

severity_sample_weights = compute_sample_weight(
    y=true_df["OUTCOME SEVERITY"],
    class_weight={1: 1, 0: 1.5}
)

qwk_weighted = cohen_kappa_score(
    y_mace,
    mace_oof_preds_class,
    weights='quadratic',
    sample_weight=mace_sample_weights
)

weighted_logloss = log_loss(
    y_severity,
    pred_df["OUTCOME SEVERITY"],
    sample_weight=severity_sample_weights
)

random_logloss = 0.566

worst_logloss = log_loss(
    y_severity,
    (~y_severity.astype(bool)).astype(float),
    sample_weight=severity_sample_weights
)

rescaled_logloss = (
    1 - (weighted_logloss / random_logloss)
    if weighted_logloss <= random_logloss
    else -(weighted_logloss - random_logloss) / (worst_logloss - random_logloss)
)

print(f"\nQWK (MACE):                        {qwk_weighted:.4f}")
print(f"\nWeighted Log Loss (SEVERITY):      {weighted_logloss:.4f}")
print(f"Random Baseline:                   {random_logloss:.4f}")
print(f"Rescaled Log Loss:                 {rescaled_logloss:.4f}")

print(f"\nScore Composition:")
print(f"  MACE contribution (70%):         {0.7 * qwk_weighted:.4f}")
print(f"  SEVERITY contribution (30%):     {0.3 * rescaled_logloss:.4f}")
print(f"  {'='*60}")
print(f"  TOTAL:                           {official_score:.4f}")

# ============================================================================
# 8. CONFUSION MATRICES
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

severity_preds_class = (severity_oof_preds_calibrated > 0.5).astype(int)
cm_severity = confusion_matrix(y_severity, severity_preds_class)
print("\nSEVERITY Confusion Matrix:")
print("         Predicted")
print("         0    1")
print("Actual")
for i, row in enumerate(cm_severity):
    print(f"   {i}   {row[0]:4d} {row[1]:4d}")

# ============================================================================
# 9. GENERATE SUBMISSION
# ============================================================================

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

submission_file = 'cardihack_submission_CORRECT_CONSTRAINTS.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")

print("\n" + "="*80)
print("COMPARISON WITH PREVIOUS SCORES")
print("="*80)

scores = [
    ('Baseline', 0.1344),
    ('+ Calibration (WRONG - violated constraints)', 0.1560),
    ('+ Correct Constraints (NEW)', official_score)
]

print("\nScore Evolution:")
for name, s in scores:
    bar = "#" * int(s * 20)
    if name == '+ Correct Constraints (NEW)':
        diff = s - 0.1560
        print(f"  {name:45s} {s:.4f} {bar} ({diff:+.4f})")
    else:
        print(f"  {name:45s} {s:.4f} {bar}")

print("\n" + "="*80)
print("TRAINING WITH CORRECT CONSTRAINTS COMPLETE")
print("="*80)

print(f"\n** FINAL OFFICIAL SCORE: {official_score:.4f} **")
print(f"\nThis model now RESPECTS the challenge constraints:")
print(f"  - SEVERITY uses ONLY: Age_Baseline, Genre, Variant.Pathogene, SNPs")
print(f"  - MACE uses: All variables")
