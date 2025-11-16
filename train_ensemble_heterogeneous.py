#!/usr/bin/env python
"""
CardI-HACK: Heterogeneous Ensemble (LightGBM + XGBoost + CatBoost)
Target: 0.22+ Score
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
from scipy.optimize import minimize
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import warnings
warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)

print("="*70)
print("CardI-HACK: Heterogeneous Ensemble Strategy")
print("="*70)
print("Algorithms: LightGBM + XGBoost + CatBoost")
print("Models: 6 total (3 for MACE, 3 for SEVERITY)")
print("Strategy: 5-Fold CV + Weighted Ensemble Optimization")
print("="*70)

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

# Load data
print("\n" + "="*70)
print("Loading data...")
print("="*70)
train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

print(f"Train: {len(train)} samples")
print(f"Test: {len(test)} samples")
print(f"\nMACE distribution:\n{train['OUTCOME MACE'].value_counts().sort_index()}")
print(f"\nSEVERITY distribution:\n{train['OUTCOME SEVERITY'].value_counts().sort_index()}")

# Feature engineering
def engineer_features(df):
    df = df.copy()
    snp_cols = [f'SNP{i}' for i in range(1, 76)]

    # Basic PRS
    df['PRS_simple'] = df[snp_cols].sum(axis=1)

    # Clinical interactions
    df['age_thickness'] = df['Age_Baseline'] * df['Epaiss_max']
    df['lvef_age'] = df['FEVG'] * df['Age_Baseline']
    df['bmi_bsa'] = df['BMI'] * df['BSA']
    df['age_gradient'] = df['Age_Baseline'] * df['Gradient']
    df['fevg_gradient'] = df['FEVG'] * df['Gradient']

    return df

train = engineer_features(train)
test = engineer_features(test)

y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values
test_ids = test['trustii_id'].values

all_snp_cols = [f'SNP{i}' for i in range(1, 289)]
N_TOP_SNPS = 41

# Model configurations
print("\n" + "="*70)
print("Model Hyperparameters")
print("="*70)

# LightGBM params (optimized from previous runs)
params_lgb_mace = {
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.08,
    'max_depth': 3,
    'num_leaves': 98,
    'min_child_samples': 43,
    'subsample': 0.68,
    'colsample_bytree': 0.67,
    'reg_alpha': 0.18,
    'reg_lambda': 0.30,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

params_lgb_severity = {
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

# XGBoost params
params_xgb_mace = {
    'objective': 'multi:softprob',
    'num_class': 3,
    'eval_metric': 'mlogloss',
    'learning_rate': 0.05,
    'max_depth': 4,
    'min_child_weight': 5,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'reg_alpha': 0.3,
    'reg_lambda': 0.5,
    'random_state': 42,
    'tree_method': 'hist',
    'verbosity': 0
}

params_xgb_severity = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'learning_rate': 0.05,
    'max_depth': 3,
    'min_child_weight': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.2,
    'reg_lambda': 0.3,
    'random_state': 42,
    'tree_method': 'hist',
    'verbosity': 0
}

# CatBoost params
params_cb_mace = {
    'loss_function': 'MultiClass',
    'iterations': 500,
    'learning_rate': 0.05,
    'depth': 4,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'verbose': 0,
    'allow_writing_files': False
}

params_cb_severity = {
    'loss_function': 'Logloss',
    'iterations': 500,
    'learning_rate': 0.05,
    'depth': 3,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'verbose': 0,
    'allow_writing_files': False
}

print("✓ LightGBM: MACE (multiclass), SEVERITY (binary)")
print("✓ XGBoost: MACE (softprob), SEVERITY (logistic)")
print("✓ CatBoost: MACE (MultiClass), SEVERITY (Logloss)")

# Prepare data structures for OOF predictions
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

# OOF predictions: [model_type, samples]
oof_mace_lgb = np.zeros((len(train), 3))  # probabilities
oof_mace_xgb = np.zeros((len(train), 3))
oof_mace_cb = np.zeros((len(train), 3))

oof_severity_lgb = np.zeros(len(train))
oof_severity_xgb = np.zeros(len(train))
oof_severity_cb = np.zeros(len(train))

# Test predictions
test_mace_lgb = np.zeros((len(test), 3))
test_mace_xgb = np.zeros((len(test), 3))
test_mace_cb = np.zeros((len(test), 3))

test_severity_lgb = np.zeros(len(test))
test_severity_xgb = np.zeros(len(test))
test_severity_cb = np.zeros(len(test))

# Training with 5-fold CV
print("\n" + "="*70)
print("Training 5-Fold Cross-Validation (3 Algorithms × 2 Outcomes = 6 Models)")
print("="*70)

for fold, (train_idx, val_idx) in enumerate(skf.split(train, y_mace), 1):
    print(f"\n{'='*70}")
    print(f"Fold {fold}/{n_folds}")
    print(f"{'='*70}")

    # Feature Selection per Fold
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
    print(f"Top {N_TOP_SNPS} SNPs selected (MI: {mi_df.iloc[0]['MI_Score']:.4f} - {mi_df.iloc[N_TOP_SNPS-1]['MI_Score']:.4f})")

    # ========== MACE MODELS ==========
    # IMPORTANT: MACE uses ALL 288 SNPs (not just top 41)
    mace_base_cols = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                      'Gradient', 'FEVG', 'Diam_OG', 'Genre']
    mace_variant = ['Variant.Pathogene']
    mace_engineered = ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa']

    mace_feature_cols = mace_base_cols + mace_variant + all_snp_cols + mace_engineered

    X_train_mace = train.iloc[train_idx][mace_feature_cols].copy()
    X_val_mace = train.iloc[val_idx][mace_feature_cols].copy()
    X_test_mace = test[mace_feature_cols].copy()

    X_train_mace = X_train_mace.fillna(X_train_mace.median())
    X_val_mace = X_val_mace.fillna(X_train_mace.median())
    X_test_mace = X_test_mace.fillna(X_train_mace.median())

    # Scale clinical features
    clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                              'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                              'lvef_age', 'bmi_bsa', 'PRS_simple']
    scaler_mace = StandardScaler()
    X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(X_train_mace[clinical_features_mace])
    X_val_mace[clinical_features_mace] = scaler_mace.transform(X_val_mace[clinical_features_mace])
    X_test_mace[clinical_features_mace] = scaler_mace.transform(X_test_mace[clinical_features_mace])

    y_train_mace = y_mace[train_idx]
    y_val_mace = y_mace[val_idx]

    # Sample weights
    mace_weights = {0: 1, 1: 3, 2: 4}
    sample_weights_mace_train = np.array([mace_weights[y] for y in y_train_mace])
    sample_weights_mace_val = np.array([mace_weights[y] for y in y_val_mace])

    print(f"\n[MACE Models]")

    # --- LightGBM MACE ---
    train_lgb = lgb.Dataset(X_train_mace, label=y_train_mace, weight=sample_weights_mace_train)
    val_lgb = lgb.Dataset(X_val_mace, label=y_val_mace, weight=sample_weights_mace_val, reference=train_lgb)

    model_lgb_mace = lgb.train(
        params_lgb_mace,
        train_lgb,
        num_boost_round=500,
        valid_sets=[val_lgb],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    oof_mace_lgb[val_idx] = model_lgb_mace.predict(X_val_mace, num_iteration=model_lgb_mace.best_iteration)
    test_mace_lgb += model_lgb_mace.predict(X_test_mace, num_iteration=model_lgb_mace.best_iteration) / n_folds

    qwk_lgb = cohen_kappa_score(y_val_mace, np.argmax(oof_mace_lgb[val_idx], axis=1),
                                 weights='quadratic', sample_weight=sample_weights_mace_val)
    print(f"  LightGBM QWK: {qwk_lgb:.4f}")

    # --- XGBoost MACE ---
    dtrain_xgb = xgb.DMatrix(X_train_mace, label=y_train_mace, weight=sample_weights_mace_train)
    dval_xgb = xgb.DMatrix(X_val_mace, label=y_val_mace, weight=sample_weights_mace_val)

    model_xgb_mace = xgb.train(
        params_xgb_mace,
        dtrain_xgb,
        num_boost_round=500,
        evals=[(dval_xgb, 'val')],
        early_stopping_rounds=50,
        verbose_eval=False
    )

    oof_mace_xgb[val_idx] = model_xgb_mace.predict(dval_xgb, iteration_range=(0, model_xgb_mace.best_iteration + 1))
    test_mace_xgb += model_xgb_mace.predict(xgb.DMatrix(X_test_mace),
                                             iteration_range=(0, model_xgb_mace.best_iteration + 1)) / n_folds

    qwk_xgb = cohen_kappa_score(y_val_mace, np.argmax(oof_mace_xgb[val_idx], axis=1),
                                 weights='quadratic', sample_weight=sample_weights_mace_val)
    print(f"  XGBoost QWK: {qwk_xgb:.4f}")

    # --- CatBoost MACE ---
    train_cb = cb.Pool(X_train_mace, label=y_train_mace, weight=sample_weights_mace_train)
    val_cb = cb.Pool(X_val_mace, label=y_val_mace, weight=sample_weights_mace_val)

    model_cb_mace = cb.CatBoost(params_cb_mace)
    model_cb_mace.fit(train_cb, eval_set=val_cb, early_stopping_rounds=50, verbose=False)

    oof_mace_cb[val_idx] = model_cb_mace.predict(X_val_mace, prediction_type='Probability')
    test_mace_cb += model_cb_mace.predict(X_test_mace, prediction_type='Probability') / n_folds

    qwk_cb = cohen_kappa_score(y_val_mace, np.argmax(oof_mace_cb[val_idx], axis=1),
                                weights='quadratic', sample_weight=sample_weights_mace_val)
    print(f"  CatBoost QWK: {qwk_cb:.4f}")

    # ========== SEVERITY MODELS ==========
    # SEVERITY uses only Top 41 SNPs selected by MI
    severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
    severity_engineered = ['PRS_simple']
    severity_feature_cols = severity_base_cols + top_snps_this_fold + severity_engineered

    X_train_sev = train.iloc[train_idx][severity_feature_cols].copy()
    X_val_sev = train.iloc[val_idx][severity_feature_cols].copy()
    X_test_sev = test[severity_feature_cols].copy()

    X_train_sev = X_train_sev.fillna(X_train_sev.median())
    X_val_sev = X_val_sev.fillna(X_train_sev.median())
    X_test_sev = X_test_sev.fillna(X_train_sev.median())

    # Scale only numerical features
    severity_scale_cols = ['Age_Baseline', 'PRS_simple']
    scaler_sev = StandardScaler()
    X_train_sev[severity_scale_cols] = scaler_sev.fit_transform(X_train_sev[severity_scale_cols])
    X_val_sev[severity_scale_cols] = scaler_sev.transform(X_val_sev[severity_scale_cols])
    X_test_sev[severity_scale_cols] = scaler_sev.transform(X_test_sev[severity_scale_cols])

    y_train_sev = y_severity[train_idx]
    y_val_sev = y_severity[val_idx]

    # Sample weights
    sev_weights = {0: 1.5, 1: 1.0}
    sample_weights_sev_train = np.array([sev_weights[y] for y in y_train_sev])
    sample_weights_sev_val = np.array([sev_weights[y] for y in y_val_sev])

    print(f"\n[SEVERITY Models]")

    # --- LightGBM SEVERITY ---
    train_lgb_sev = lgb.Dataset(X_train_sev, label=y_train_sev, weight=sample_weights_sev_train)
    val_lgb_sev = lgb.Dataset(X_val_sev, label=y_val_sev, weight=sample_weights_sev_val, reference=train_lgb_sev)

    model_lgb_sev = lgb.train(
        params_lgb_severity,
        train_lgb_sev,
        num_boost_round=500,
        valid_sets=[val_lgb_sev],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    oof_severity_lgb[val_idx] = model_lgb_sev.predict(X_val_sev, num_iteration=model_lgb_sev.best_iteration)
    test_severity_lgb += model_lgb_sev.predict(X_test_sev, num_iteration=model_lgb_sev.best_iteration) / n_folds

    logloss_lgb = log_loss(y_val_sev, oof_severity_lgb[val_idx], sample_weight=sample_weights_sev_val)
    print(f"  LightGBM LogLoss: {logloss_lgb:.4f}")

    # --- XGBoost SEVERITY ---
    dtrain_xgb_sev = xgb.DMatrix(X_train_sev, label=y_train_sev, weight=sample_weights_sev_train)
    dval_xgb_sev = xgb.DMatrix(X_val_sev, label=y_val_sev, weight=sample_weights_sev_val)

    model_xgb_sev = xgb.train(
        params_xgb_severity,
        dtrain_xgb_sev,
        num_boost_round=500,
        evals=[(dval_xgb_sev, 'val')],
        early_stopping_rounds=50,
        verbose_eval=False
    )

    oof_severity_xgb[val_idx] = model_xgb_sev.predict(dval_xgb_sev,
                                                       iteration_range=(0, model_xgb_sev.best_iteration + 1))
    test_severity_xgb += model_xgb_sev.predict(xgb.DMatrix(X_test_sev),
                                                iteration_range=(0, model_xgb_sev.best_iteration + 1)) / n_folds

    logloss_xgb = log_loss(y_val_sev, oof_severity_xgb[val_idx], sample_weight=sample_weights_sev_val)
    print(f"  XGBoost LogLoss: {logloss_xgb:.4f}")

    # --- CatBoost SEVERITY ---
    train_cb_sev = cb.Pool(X_train_sev, label=y_train_sev, weight=sample_weights_sev_train)
    val_cb_sev = cb.Pool(X_val_sev, label=y_val_sev, weight=sample_weights_sev_val)

    model_cb_sev = cb.CatBoost(params_cb_severity)
    model_cb_sev.fit(train_cb_sev, eval_set=val_cb_sev, early_stopping_rounds=50, verbose=False)

    oof_severity_cb[val_idx] = model_cb_sev.predict(X_val_sev, prediction_type='Probability')[:, 1]
    test_severity_cb += model_cb_sev.predict(X_test_sev, prediction_type='Probability')[:, 1] / n_folds

    logloss_cb = log_loss(y_val_sev, oof_severity_cb[val_idx], sample_weight=sample_weights_sev_val)
    print(f"  CatBoost LogLoss: {logloss_cb:.4f}")

print(f"\n{'='*70}")
print("5-Fold CV Training Complete!")
print("="*70)

# ========== ENSEMBLE WEIGHT OPTIMIZATION ==========
print("\n" + "="*70)
print("Optimizing Ensemble Weights")
print("="*70)

def optimize_ensemble_weights(weights, oof_preds_list, y_true, y_severity_true):
    """
    Objective function for ensemble optimization
    weights: [w_lgb, w_xgb, w_cb]
    """
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()

    # Weighted average for MACE (probabilities)
    oof_mace_ensemble = (
        weights[0] * oof_preds_list[0] +
        weights[1] * oof_preds_list[1] +
        weights[2] * oof_preds_list[2]
    )

    # Weighted average for SEVERITY (probabilities)
    oof_severity_ensemble = (
        weights[0] * oof_preds_list[3] +
        weights[1] * oof_preds_list[4] +
        weights[2] * oof_preds_list[5]
    )

    # Compute CardI-HACK score
    true_df = pd.DataFrame({
        'OUTCOME MACE': y_true,
        'OUTCOME SEVERITY': y_severity_true
    })

    pred_df = pd.DataFrame({
        'OUTCOME MACE': np.argmax(oof_mace_ensemble, axis=1),
        'OUTCOME SEVERITY': np.clip(oof_severity_ensemble, 1e-15, 1 - 1e-15)
    })

    score = compute_cardihack_score(true_df, pred_df)

    # Negative because we're minimizing
    return -score

# Optimize weights
initial_weights = [1/3, 1/3, 1/3]
bounds = [(0.01, 1.0)] * 3

print("Optimizing weights for maximum CardI-HACK score...")
result = minimize(
    optimize_ensemble_weights,
    initial_weights,
    args=([oof_mace_lgb, oof_mace_xgb, oof_mace_cb,
           oof_severity_lgb, oof_severity_xgb, oof_severity_cb],
          y_mace, y_severity),
    bounds=bounds,
    method='L-BFGS-B'
)

optimal_weights = result.x / result.x.sum()
print(f"\nOptimal Weights:")
print(f"  LightGBM: {optimal_weights[0]:.4f}")
print(f"  XGBoost:  {optimal_weights[1]:.4f}")
print(f"  CatBoost: {optimal_weights[2]:.4f}")

# Compute final OOF predictions with optimal weights
oof_mace_final = (
    optimal_weights[0] * oof_mace_lgb +
    optimal_weights[1] * oof_mace_xgb +
    optimal_weights[2] * oof_mace_cb
)

oof_severity_final = (
    optimal_weights[0] * oof_severity_lgb +
    optimal_weights[1] * oof_severity_xgb +
    optimal_weights[2] * oof_severity_cb
)

# Evaluate final CV score
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': np.argmax(oof_mace_final, axis=1),
    'OUTCOME SEVERITY': np.clip(oof_severity_final, 1e-15, 1 - 1e-15)
})

final_cv_score = compute_cardihack_score(true_df, pred_df)

print(f"\n{'='*70}")
print("FINAL CROSS-VALIDATION RESULTS")
print("="*70)
print(f"Official CV Score (Optimized Ensemble): {final_cv_score:.4f}")
print("="*70)

# Individual model scores for comparison
print("\nIndividual Model Scores (for reference):")

for name, oof_mace, oof_sev in [
    ("LightGBM", oof_mace_lgb, oof_severity_lgb),
    ("XGBoost", oof_mace_xgb, oof_severity_xgb),
    ("CatBoost", oof_mace_cb, oof_severity_cb)
]:
    pred_df_ind = pd.DataFrame({
        'OUTCOME MACE': np.argmax(oof_mace, axis=1),
        'OUTCOME SEVERITY': np.clip(oof_sev, 1e-15, 1 - 1e-15)
    })
    score_ind = compute_cardihack_score(true_df, pred_df_ind)
    print(f"  {name}: {score_ind:.4f}")

# ========== GENERATE SUBMISSION ==========
print("\n" + "="*70)
print("Generating Final Test Predictions")
print("="*70)

# Apply optimal weights to test predictions
test_mace_final = (
    optimal_weights[0] * test_mace_lgb +
    optimal_weights[1] * test_mace_xgb +
    optimal_weights[2] * test_mace_cb
)

test_severity_final = (
    optimal_weights[0] * test_severity_lgb +
    optimal_weights[1] * test_severity_xgb +
    optimal_weights[2] * test_severity_cb
)

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': np.argmax(test_mace_final, axis=1),
    'OUTCOME SEVERITY': np.clip(test_severity_final, 1e-15, 1 - 1e-15)
})

submission.to_csv('cardihack_submission_ensemble_heterogeneous.csv', index=False)

print("\nSubmission saved: cardihack_submission_ensemble_heterogeneous.csv")
print(f"Submission shape: {submission.shape}")
print(f"\nFirst 5 rows:")
print(submission.head())
print(f"\nMACE distribution in test predictions:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY statistics in test predictions:")
print(submission['OUTCOME SEVERITY'].describe())

print("\n" + "="*70)
print("ENSEMBLE HETEROGENEOUS TRAINING COMPLETE!")
print("="*70)
print(f"Final CV Score: {final_cv_score:.4f}")
print(f"Target Score: 0.22")
print(f"Improvement over baseline (0.1993): {final_cv_score - 0.1993:+.4f}")
print("="*70)
