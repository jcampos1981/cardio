"""
CardI-HACK Challenge - Score Calculator (OFFICIAL SCORING FUNCTION)
Calcula el score final usando la función oficial del challenge
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# OFFICIAL SCORING FUNCTION
# ============================================================================

def compute_cardihack_score(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    """
    Official CardI-HACK scoring function
    """
    # MACE sample weights
    mace_sample_weights = compute_sample_weight(
        y=true_df["OUTCOME MACE"],
        class_weight={0: 1, 1: 3, 2: 4}
    )

    # SEVERITY sample weights
    severity_sample_weights = compute_sample_weight(
        y=true_df["OUTCOME SEVERITY"],
        class_weight={1: 1, 0: 1.5}
    )

    # Weighted Log Loss for SEVERITY
    log_loss_score = log_loss(
        true_df["OUTCOME SEVERITY"],
        pred_df["OUTCOME SEVERITY"],
        sample_weight=severity_sample_weights
    )

    # Quadratic Weighted Kappa for MACE (WITH sample_weight!)
    ck_score = cohen_kappa_score(
        true_df["OUTCOME MACE"],
        pred_df["OUTCOME MACE"],
        weights='quadratic',
        sample_weight=mace_sample_weights
    )

    # Fixed random baseline
    random_logloss = 0.566

    # Worst case: predict opposite
    worst_logloss = log_loss(
        true_df["OUTCOME SEVERITY"],
        (~true_df["OUTCOME SEVERITY"].astype(bool)).astype(float),
        sample_weight=severity_sample_weights
    )

    # Rescaled log loss
    rescaled_log_loss_score = (
        1 - (log_loss_score / random_logloss)
        if log_loss_score <= random_logloss
        else -(log_loss_score - random_logloss) / (worst_logloss - random_logloss)
    )

    # Final score
    return 0.7 * ck_score + 0.3 * rescaled_log_loss_score

print("="*80)
print("CARDIHACK - SCORE CALCULATOR")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')

# Feature engineering
def engineer_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

train = engineer_features(train)

# Prepare features
target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
feature_cols = [col for col in train.columns if col not in target_cols + [id_col]]

X_train = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

# Preprocessing
X_train = X_train.fillna(X_train.median())

clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                     'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                     'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler = StandardScaler()
X_train[clinical_features] = scaler.fit_transform(X_train[clinical_features])

print(f"[OK] Data loaded: {X_train.shape}")

# ============================================================================
# 2. TRAIN MODELS AND GET OUT-OF-FOLD PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("TRAINING MODELS WITH OPTIMIZED PARAMETERS")
print("="*80)

# Best params from Optuna optimization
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

# Sample weights
mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

# Cross-validation
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

# Out-of-fold predictions
mace_oof_preds_class = np.zeros(len(X_train), dtype=int)
mace_oof_preds_proba = np.zeros((len(X_train), 3))
severity_oof_preds_proba = np.zeros(len(X_train))

qwk_scores = []
logloss_scores = []

print("\nTraining with 5-Fold Cross-Validation...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_mace), 1):
    print(f"\nFold {fold}/5...")

    # MACE model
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

    # Predict MACE
    val_preds_proba = model_mace.predict(X_val, num_iteration=model_mace.best_iteration)
    val_preds_class = np.argmax(val_preds_proba, axis=1)
    mace_oof_preds_class[val_idx] = val_preds_class
    mace_oof_preds_proba[val_idx] = val_preds_proba

    # Calculate QWK for this fold
    qwk = cohen_kappa_score(y_val_mace, val_preds_class, weights='quadratic')
    qwk_scores.append(qwk)

    # SEVERITY model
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

    # Predict SEVERITY
    val_preds_sev = model_severity.predict(X_val, num_iteration=model_severity.best_iteration)
    severity_oof_preds_proba[val_idx] = val_preds_sev

    print(f"  Fold {fold} - QWK: {qwk:.4f}")

# ============================================================================
# 3. CALCULATE METRICS USING OFFICIAL SCORING FUNCTION
# ============================================================================

print("\n" + "="*80)
print("CALCULATING FINAL METRICS (OFFICIAL SCORING)")
print("="*80)

# Prepare DataFrames for official scoring function
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_proba, 1e-15, 1 - 1e-15)
})

# Calculate official score
official_score = compute_cardihack_score(true_df, pred_df)

print(f"\n{'='*80}")
print(f"OFFICIAL SCORE: {official_score:.4f}")
print(f"{'='*80}")

# ============================================================================
# 4. DETAILED METRICS BREAKDOWN
# ============================================================================

print("\n" + "="*80)
print("DETAILED BREAKDOWN")
print("="*80)

# Calculate individual components for analysis
mace_sample_weights = compute_sample_weight(
    y=true_df["OUTCOME MACE"],
    class_weight={0: 1, 1: 3, 2: 4}
)

severity_sample_weights = compute_sample_weight(
    y=true_df["OUTCOME SEVERITY"],
    class_weight={1: 1, 0: 1.5}
)

# QWK with sample weights (OFFICIAL)
qwk_weighted = cohen_kappa_score(
    y_mace,
    mace_oof_preds_class,
    weights='quadratic',
    sample_weight=mace_sample_weights
)

# QWK without sample weights (for comparison)
qwk_unweighted = cohen_kappa_score(
    y_mace,
    mace_oof_preds_class,
    weights='quadratic'
)

print(f"\nQWK (MACE):")
print(f"  With sample weights (OFFICIAL):    {qwk_weighted:.4f}")
print(f"  Without sample weights:            {qwk_unweighted:.4f}")
print(f"  Difference:                        {qwk_weighted - qwk_unweighted:+.4f}")
print(f"  Per-fold average (unweighted):     {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

# Weighted Log Loss
weighted_logloss = log_loss(
    y_severity,
    pred_df["OUTCOME SEVERITY"],
    sample_weight=severity_sample_weights
)

# Baselines
random_logloss = 0.566  # Official fixed value

worst_logloss = log_loss(
    y_severity,
    (~y_severity.astype(bool)).astype(float),
    sample_weight=severity_sample_weights
)

# Rescaled Log Loss
rescaled_logloss = (
    1 - (weighted_logloss / random_logloss)
    if weighted_logloss <= random_logloss
    else -(weighted_logloss - random_logloss) / (worst_logloss - random_logloss)
)

print(f"\nWeighted Log Loss (SEVERITY):")
print(f"  Model Log Loss:                    {weighted_logloss:.4f}")
print(f"  Random Baseline (OFFICIAL):        {random_logloss:.4f}")
print(f"  Worst Case (predict opposite):     {worst_logloss:.4f}")
print(f"  Rescaled Log Loss:                 {rescaled_logloss:.4f}")

print(f"\nScore Composition:")
print(f"  MACE contribution (70%):           {0.7 * qwk_weighted:.4f}")
print(f"  SEVERITY contribution (30%):       {0.3 * rescaled_logloss:.4f}")
print(f"  {'='*60}")
print(f"  TOTAL SCORE:                       {official_score:.4f}")

# ============================================================================
# 5. CONFUSION MATRICES
# ============================================================================

print("\n" + "="*80)
print("CONFUSION MATRICES")
print("="*80)

# MACE confusion matrix
from sklearn.metrics import confusion_matrix

cm_mace = confusion_matrix(y_mace, mace_oof_preds_class)
print("\nMAC Confusion Matrix:")
print("         Predicted")
print("         0    1    2")
print("Actual")
for i, row in enumerate(cm_mace):
    print(f"   {i}   {row[0]:4d} {row[1]:4d} {row[2]:4d}")

# Class distribution
print("\nMAC Class Distribution:")
print(f"  True:      {np.bincount(y_mace)}")
print(f"  Predicted: {np.bincount(mace_oof_preds_class)}")

# SEVERITY confusion matrix
severity_preds_class = (severity_oof_preds_proba > 0.5).astype(int)
cm_severity = confusion_matrix(y_severity, severity_preds_class)
print("\nSEVERITY Confusion Matrix:")
print("         Predicted")
print("         0    1")
print("Actual")
for i, row in enumerate(cm_severity):
    print(f"   {i}   {row[0]:4d} {row[1]:4d}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
