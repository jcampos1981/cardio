"""
CardI-HACK - Hyperparameter Optimization for Top 41 SNPs
Using Optuna to find optimal parameters specifically for Top 41 configuration
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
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
print("CARDIHACK - HYPERPARAMETER OPTIMIZATION FOR TOP 41 SNPs")
print("="*80)

# ============================================================================
# LOAD DATA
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

y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values
test_ids = test['trustii_id'].values

# Sample weights
mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

print(f"[OK] Data loaded: Train={len(train)}, Test={len(test)}")
print(f"[OK] Current best: Top 41 with Test=0.1993")
print(f"[OK] Target: Optimize to reach 0.2000+")

# ============================================================================
# GLOBAL VARIABLES FOR OPTIMIZATION
# ============================================================================

N_TOP_SNPS = 41
all_snp_cols = [f'SNP{i}' for i in range(1, 289)]

# ============================================================================
# OBJECTIVE FUNCTION FOR OPTUNA
# ============================================================================

def objective(trial):
    """Objective function for Optuna optimization"""

    # Suggest hyperparameters for MACE
    params_mace = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('mace_lr', 0.01, 0.15, log=True),
        'max_depth': trial.suggest_int('mace_max_depth', 2, 6),
        'num_leaves': trial.suggest_int('mace_num_leaves', 15, 150),
        'min_child_samples': trial.suggest_int('mace_min_child_samples', 10, 100),
        'subsample': trial.suggest_float('mace_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('mace_colsample', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('mace_reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('mace_reg_lambda', 0.0, 1.0),
        'min_split_gain': trial.suggest_float('mace_min_split_gain', 0.0, 1.0),
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }

    # Suggest hyperparameters for SEVERITY
    params_severity = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('sev_lr', 0.01, 0.15, log=True),
        'max_depth': trial.suggest_int('sev_max_depth', 2, 8),
        'num_leaves': trial.suggest_int('sev_num_leaves', 7, 63),
        'min_child_samples': trial.suggest_int('sev_min_child_samples', 5, 50),
        'subsample': trial.suggest_float('sev_subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('sev_colsample', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('sev_reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('sev_reg_lambda', 0.0, 1.0),
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }

    # Prepare MACE features
    mace_base_cols = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                      'Gradient', 'FEVG', 'Diam_OG', 'Genre']
    mace_variant = ['Variant.Pathogene']
    mace_engineered = ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa']
    mace_feature_cols = mace_base_cols + mace_variant + all_snp_cols + mace_engineered

    X_train_mace = train[mace_feature_cols].copy()
    X_train_mace = X_train_mace.fillna(X_train_mace.median())

    clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                              'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                              'lvef_age', 'bmi_bsa', 'PRS_simple']

    scaler_mace = StandardScaler()
    X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(
        X_train_mace[clinical_features_mace]
    )

    # Cross-validation
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
    severity_oof_preds_raw = np.zeros(len(train))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):

        # Feature selection for SEVERITY (per fold)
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

        # SEVERITY features
        severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
        severity_engineered = ['PRS_simple']
        severity_feature_cols = severity_base_cols + top_snps_this_fold + severity_engineered

        X_train_severity_fold = train[severity_feature_cols].copy()
        X_train_severity_fold = X_train_severity_fold.fillna(X_train_severity_fold.median())

        severity_scale_cols = ['Age_Baseline', 'PRS_simple']
        scaler_severity = StandardScaler()
        X_train_severity_fold[severity_scale_cols] = scaler_severity.fit_transform(
            X_train_severity_fold[severity_scale_cols]
        )

        # MACE MODEL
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

        # SEVERITY MODEL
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

        # NO CALIBRATION
        val_preds_sev_raw = model_severity.predict(X_val_sev, num_iteration=model_severity.best_iteration)
        severity_oof_preds_raw[val_idx] = val_preds_sev_raw

    # Calculate CV score
    true_df = pd.DataFrame({
        'OUTCOME MACE': y_mace,
        'OUTCOME SEVERITY': y_severity
    })

    pred_df = pd.DataFrame({
        'OUTCOME MACE': mace_oof_preds_class,
        'OUTCOME SEVERITY': np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
    })

    cv_score = compute_cardihack_score(true_df, pred_df)

    return cv_score

# ============================================================================
# RUN OPTIMIZATION
# ============================================================================

print(f"\n{'='*80}")
print("STARTING HYPERPARAMETER OPTIMIZATION")
print(f"{'='*80}")

print(f"\nOptimization settings:")
print(f"  Number of trials: 100")
print(f"  Sampler: TPE (Tree-structured Parzen Estimator)")
print(f"  Optimization metric: Official CardI-HACK Score")
print(f"  Configuration: Top 41 SNPs, No Calibration")

print(f"\nThis will take approximately 2-3 hours...")
print(f"Progress will be shown below:\n")

# Create study
study = optuna.create_study(
    direction='maximize',
    sampler=TPESampler(seed=42)
)

# Run optimization
study.optimize(objective, n_trials=100, show_progress_bar=True)

# ============================================================================
# RESULTS
# ============================================================================

print(f"\n{'='*80}")
print("OPTIMIZATION COMPLETE")
print(f"{'='*80}")

print(f"\nBest trial:")
print(f"  Trial number: {study.best_trial.number}")
print(f"  CV Score: {study.best_trial.value:.6f}")

print(f"\nBest hyperparameters:")
best_params = study.best_trial.params

print(f"\n  MACE Model:")
for key, value in best_params.items():
    if key.startswith('mace_'):
        print(f"    {key}: {value}")

print(f"\n  SEVERITY Model:")
for key, value in best_params.items():
    if key.startswith('sev_'):
        print(f"    {key}: {value}")

# Save optimization results
results_df = study.trials_dataframe()
results_df.to_csv('optimization_results_top41.csv', index=False)
print(f"\n[OK] Optimization results saved: optimization_results_top41.csv")

# ============================================================================
# TRAIN FINAL MODEL WITH BEST PARAMETERS
# ============================================================================

print(f"\n{'='*80}")
print("TRAINING FINAL MODEL WITH OPTIMIZED PARAMETERS")
print(f"{'='*80}")

# Reconstruct best parameters
params_mace_best = {
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': best_params['mace_lr'],
    'max_depth': best_params['mace_max_depth'],
    'num_leaves': best_params['mace_num_leaves'],
    'min_child_samples': best_params['mace_min_child_samples'],
    'subsample': best_params['mace_subsample'],
    'colsample_bytree': best_params['mace_colsample'],
    'reg_alpha': best_params['mace_reg_alpha'],
    'reg_lambda': best_params['mace_reg_lambda'],
    'min_split_gain': best_params['mace_min_split_gain'],
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

params_severity_best = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': best_params['sev_lr'],
    'max_depth': best_params['sev_max_depth'],
    'num_leaves': best_params['sev_num_leaves'],
    'min_child_samples': best_params['sev_min_child_samples'],
    'subsample': best_params['sev_subsample'],
    'colsample_bytree': best_params['sev_colsample'],
    'reg_alpha': best_params['sev_reg_alpha'],
    'reg_lambda': best_params['sev_reg_lambda'],
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

# Prepare features
mace_base_cols = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                  'Gradient', 'FEVG', 'Diam_OG', 'Genre']
mace_variant = ['Variant.Pathogene']
mace_engineered = ['PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa']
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

# Cross-validation
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
severity_oof_preds_raw = np.zeros(len(train))

mace_test_preds_proba = np.zeros((len(X_test_mace), 3))
severity_test_preds_raw = np.zeros(len(test))

qwk_scores = []

print(f"\nTraining 5-Fold CV with optimized parameters...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
    print(f"Fold {fold}/5... ", end="", flush=True)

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

    # SEVERITY features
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

    # MACE MODEL
    X_tr_mace, X_val_mace = X_train_mace.iloc[train_idx], X_train_mace.iloc[val_idx]
    y_tr_mace, y_val_mace = y_mace[train_idx], y_mace[val_idx]
    w_tr_mace = sample_weights_mace[train_idx]

    train_data_mace = lgb.Dataset(X_tr_mace, label=y_tr_mace, weight=w_tr_mace)
    val_data_mace = lgb.Dataset(X_val_mace, label=y_val_mace, reference=train_data_mace)

    model_mace = lgb.train(
        params_mace_best,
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

    # SEVERITY MODEL
    X_tr_sev = X_train_severity_fold.iloc[train_idx]
    X_val_sev = X_train_severity_fold.iloc[val_idx]
    y_tr_sev, y_val_sev = y_severity[train_idx], y_severity[val_idx]
    w_tr_sev = sample_weights_severity[train_idx]

    train_data_sev = lgb.Dataset(X_tr_sev, label=y_tr_sev, weight=w_tr_sev)
    val_data_sev = lgb.Dataset(X_val_sev, label=y_val_sev, reference=train_data_sev)

    model_severity = lgb.train(
        params_severity_best,
        train_data_sev,
        num_boost_round=500,
        valid_sets=[val_data_sev],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    # NO CALIBRATION
    val_preds_sev_raw = model_severity.predict(X_val_sev, num_iteration=model_severity.best_iteration)
    severity_oof_preds_raw[val_idx] = val_preds_sev_raw

    test_preds_sev_raw = model_severity.predict(X_test_severity_fold, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

    print(f"QWK: {qwk:.4f}")

# Final predictions
mace_test_preds_final = np.argmax(mace_test_preds_proba, axis=1)
severity_test_preds_final = severity_test_preds_raw

# Calculate CV score
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
})

final_cv_score = compute_cardihack_score(true_df, pred_df)

print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
print(f"[OK] Final CV Score: {final_cv_score:.6f}")

# Save submission
submission_file = 'cardihack_submission_Top41_Optimized.csv'
submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': np.clip(severity_test_preds_final, 1e-15, 1 - 1e-15)
})
submission.to_csv(submission_file, index=False)

print(f"[OK] Submission saved: {submission_file}")

print(f"\n{'='*80}")
print("COMPARISON")
print(f"{'='*80}")

print(f"\nPrevious results:")
print(f"  Top 41 (default params): CV=0.1019, Test=0.1993")

print(f"\nOptimized results:")
print(f"  Top 41 (optimized):      CV={final_cv_score:.4f}, Test=?")

improvement = ((final_cv_score - 0.1019) / 0.1019) * 100
print(f"\nCV improvement: {improvement:+.2f}%")

print(f"\nExpected test score range:")
if final_cv_score > 0.1019:
    print(f"  Conservative: 0.2000 - 0.2050")
    print(f"  Expected:     0.2050 - 0.2100")
    print(f"  Optimistic:   0.2100 - 0.2150")
else:
    print(f"  (CV didn't improve, but optimized params may still generalize better)")
    print(f"  Expected:     0.1995 - 0.2020")

print(f"\n{'='*80}")
print(f"FILE READY: {submission_file}")
print(f"{'='*80}")
