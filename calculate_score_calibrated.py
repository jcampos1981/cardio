"""
CardI-HACK - Calculate Official Score for CALIBRATED Model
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
print("CARDIHACK - OFFICIAL SCORE FOR CALIBRATED MODEL")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')

def engineer_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]
    df['PRS_simple'] = df[snp_cols].sum(axis=1)
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    return df

train = engineer_features(train)

target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
feature_cols = [col for col in train.columns if col not in target_cols + [id_col]]

X_train = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

X_train = X_train.fillna(X_train.median())

clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                     'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                     'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler = StandardScaler()
X_train[clinical_features] = scaler.fit_transform(X_train[clinical_features])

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
# 3. TRAIN WITH CALIBRATION
# ============================================================================

print("\n" + "="*80)
print("TRAINING MODELS WITH ISOTONIC CALIBRATION")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train), dtype=int)
severity_oof_preds_raw = np.zeros(len(X_train))
severity_oof_preds_calibrated = np.zeros(len(X_train))

calibrators = []

print("\nTraining with 5-Fold CV and calibration...")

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

    # ISOTONIC CALIBRATION
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_preds_sev_raw, y_val_sev)
    calibrators.append(calibrator)

    val_preds_sev_calibrated = calibrator.transform(val_preds_sev_raw)
    severity_oof_preds_calibrated[val_idx] = val_preds_sev_calibrated

    print("Done")

print("\n[OK] Training and calibration complete")

# ============================================================================
# 4. CALCULATE OFFICIAL SCORES
# ============================================================================

print("\n" + "="*80)
print("OFFICIAL SCORE COMPARISON")
print("="*80)

# Prepare DataFrames
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

# WITHOUT CALIBRATION
pred_df_raw = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
})

score_raw = compute_cardihack_score(true_df, pred_df_raw)

# WITH CALIBRATION
pred_df_calibrated = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
})

score_calibrated = compute_cardihack_score(true_df, pred_df_calibrated)

print(f"\nBEFORE CALIBRATION:")
print(f"  Official Score: {score_raw:.4f}")

print(f"\nAFTER ISOTONIC CALIBRATION:")
print(f"  Official Score: {score_calibrated:.4f}")

print(f"\nIMPROVEMENT:")
print(f"  Difference: {score_calibrated - score_raw:+.4f}")
print(f"  Relative:   {(score_calibrated - score_raw) / score_raw * 100:+.1f}%")

# ============================================================================
# 5. DETAILED BREAKDOWN
# ============================================================================

print("\n" + "="*80)
print("DETAILED BREAKDOWN (CALIBRATED MODEL)")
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

weighted_logloss_cal = log_loss(
    y_severity,
    pred_df_calibrated["OUTCOME SEVERITY"],
    sample_weight=severity_sample_weights
)

random_logloss = 0.566

worst_logloss = log_loss(
    y_severity,
    (~y_severity.astype(bool)).astype(float),
    sample_weight=severity_sample_weights
)

rescaled_logloss_cal = (
    1 - (weighted_logloss_cal / random_logloss)
    if weighted_logloss_cal <= random_logloss
    else -(weighted_logloss_cal - random_logloss) / (worst_logloss - random_logloss)
)

print(f"\nQWK (MACE) with sample weights:    {qwk_weighted:.4f}")
print(f"\nWeighted Log Loss (SEVERITY):")
print(f"  Model Log Loss:                  {weighted_logloss_cal:.4f}")
print(f"  Random Baseline:                 {random_logloss:.4f}")
print(f"  Worst Case:                      {worst_logloss:.4f}")
print(f"  Rescaled Log Loss:               {rescaled_logloss_cal:.4f}")

print(f"\nScore Composition:")
print(f"  MACE contribution (70%):         {0.7 * qwk_weighted:.4f}")
print(f"  SEVERITY contribution (30%):     {0.3 * rescaled_logloss_cal:.4f}")
print(f"  {'='*60}")
print(f"  TOTAL OFFICIAL SCORE:            {score_calibrated:.4f}")

# ============================================================================
# 6. CONFUSION MATRIX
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

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)

print(f"\n** BEST MODEL OFFICIAL SCORE: {score_calibrated:.4f} **")
