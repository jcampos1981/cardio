#!/usr/bin/env python
"""
Test: Reproduce exact baseline from cardihack_top41_final.ipynb
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def compute_cardihack_score(true_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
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

print("="*70)
print("Baseline Reproduction Test: LightGBM Only")
print("="*70)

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

y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values
test_ids = test['trustii_id'].values

mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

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

N_TOP_SNPS = 41

# MACE data (prepared ONCE, outside fold loop)
mace_base_cols = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                  'Gradient', 'FEVG', 'Diam_OG', 'Genre']
mace_variant = ['Variant.Pathogene']
mace_engineered = ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa']
all_snp_cols = [f'SNP{i}' for i in range(1, 289)]

mace_feature_cols = mace_base_cols + mace_variant + all_snp_cols + mace_engineered

X_train_mace = train[mace_feature_cols].copy()
X_test_mace = test[mace_feature_cols].copy()

X_train_mace = X_train_mace.fillna(X_train_mace.median())
X_test_mace = X_test_mace.fillna(X_train_mace.median())

clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                          'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                          'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler_mace = StandardScaler()
X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(X_train_mace[clinical_features_mace])
X_test_mace[clinical_features_mace] = scaler_mace.transform(X_test_mace[clinical_features_mace])

# 5-Fold CV
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
severity_oof_preds_raw = np.zeros(len(train))

mace_test_preds_proba = np.zeros((len(X_test_mace), 3))
severity_test_preds_raw = np.zeros(len(test))

qwk_scores = []

print(f"\nTraining 5-Fold CV with Top {N_TOP_SNPS} SNPs...\n")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
    print(f"Fold {fold}/{n_folds}... ", end="", flush=True)

    # Feature selection for SEVERITY
    X_snps_fold_train = train.iloc[train_idx][all_snp_cols].fillna(0)
    y_sev_fold_train = y_severity[train_idx]

    mi_scores = mutual_info_classif(
        X_snps_fold_train,
        y_sev_fold_train,
        discrete_features=True,
        random_state=42
    )

    mi_df = pd.DataFrame({
        'SNP': all_snp_cols,
        'MI_Score': mi_scores
    }).sort_values('MI_Score', ascending=False)

    top_snps_this_fold = mi_df.head(N_TOP_SNPS)['SNP'].tolist()

    # SEVERITY data (prepared per fold)
    severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
    severity_engineered = ['PRS_simple']
    severity_feature_cols = severity_base_cols + top_snps_this_fold + severity_engineered

    X_train_severity_fold = train[severity_feature_cols].copy()
    X_test_severity_fold = test[severity_feature_cols].copy()

    X_train_severity_fold = X_train_severity_fold.fillna(X_train_severity_fold.median())
    X_test_severity_fold = X_test_severity_fold.fillna(X_train_severity_fold.median())

    severity_scale_cols = ['Age_Baseline', 'PRS_simple']
    scaler_severity = StandardScaler()
    X_train_severity_fold[severity_scale_cols] = scaler_severity.fit_transform(
        X_train_severity_fold[severity_scale_cols]
    )
    X_test_severity_fold[severity_scale_cols] = scaler_severity.transform(
        X_test_severity_fold[severity_scale_cols]
    )

    # MACE training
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

    test_preds_proba_mace = model_mace.predict(X_test_mace, num_iteration=model_mace.best_iteration)
    mace_test_preds_proba += test_preds_proba_mace / n_folds

    # SEVERITY training
    X_tr_sev = X_train_severity_fold.iloc[train_idx]
    X_val_sev = X_train_severity_fold.iloc[val_idx]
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

    test_preds_sev_raw = model_severity.predict(X_test_severity_fold, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

    print(f"QWK: {qwk:.4f}")

# Evaluate
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
})

cv_score = compute_cardihack_score(true_df, pred_df)

print(f"\n{'='*70}")
print(f"Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
print(f"Official CV Score: {cv_score:.4f}")
print(f"Expected: 0.1993")
print(f"Match: {'YES! ✓' if abs(cv_score - 0.1993) < 0.001 else 'NO ✗'}")
print("="*70)
