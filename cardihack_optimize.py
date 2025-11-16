"""
CardI-HACK Challenge - Hyperparameter Optimization with Optuna
Focus: Maximize QWK for MACE (70% of score)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - OPTUNA OPTIMIZATION (Focus on MACE QWK)")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA (Same as before)
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

print(f"\nTrain: {train.shape}, Test: {test.shape}")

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
test = engineer_features(test)

# Prepare features
target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'
feature_cols = [col for col in train.columns if col not in target_cols + [id_col]]
test_feature_cols = [col for col in feature_cols if col in test.columns]

X_train = train[feature_cols].copy()
y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

X_test = test[test_feature_cols].copy()
test_ids = test['trustii_id'].values

# Preprocessing
X_train = X_train.fillna(X_train.median())
X_test = X_test.fillna(X_train.median())

clinical_features = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                     'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                     'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler = StandardScaler()
X_train[clinical_features] = scaler.fit_transform(X_train[clinical_features])
X_test[clinical_features] = scaler.transform(X_test[clinical_features])

print("[OK] Data preprocessing complete")

# ============================================================================
# 2. OPTUNA OBJECTIVE FUNCTION - OPTIMIZE MACE (QWK)
# ============================================================================

def objective_mace(trial):
    """Optimize hyperparameters for MACE using QWK metric"""

    # Hyperparameters to optimize
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
        'random_state': 42,
        'verbose': -1,
        'n_jobs': -1
    }

    # Sample weights for MACE: {0: 1, 1: 3, 2: 4}
    mace_weights = {0: 1, 1: 3, 2: 4}
    sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

    # Cross-validation
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    qwk_scores = []

    for train_idx, val_idx in skf.split(X_train, y_mace):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_mace[train_idx], y_mace[val_idx]
        w_tr = sample_weights_mace[train_idx]

        train_data = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )

        # Predict and calculate QWK
        val_preds_proba = model.predict(X_val, num_iteration=model.best_iteration)
        val_preds = np.argmax(val_preds_proba, axis=1)
        qwk = cohen_kappa_score(y_val, val_preds, weights='quadratic')
        qwk_scores.append(qwk)

    return np.mean(qwk_scores)

# ============================================================================
# 3. RUN OPTIMIZATION
# ============================================================================

print("\n" + "="*80)
print("STARTING OPTUNA OPTIMIZATION FOR MACE (30 trials)")
print("="*80)

study_mace = optuna.create_study(
    direction='maximize',
    sampler=TPESampler(seed=42),
    study_name='mace_qwk_optimization'
)

study_mace.optimize(objective_mace, n_trials=30, show_progress_bar=True)

print("\n" + "="*80)
print("OPTIMIZATION COMPLETE!")
print("="*80)

print(f"\nBest QWK: {study_mace.best_value:.4f}")
print(f"\nBest parameters:")
for key, value in study_mace.best_params.items():
    print(f"  {key}: {value}")

# ============================================================================
# 4. TRAIN FINAL MODEL WITH BEST PARAMETERS
# ============================================================================

print("\n" + "="*80)
print("TRAINING FINAL MODELS WITH OPTIMIZED PARAMETERS")
print("="*80)

# Best params for MACE
best_params_mace = study_mace.best_params.copy()
best_params_mace.update({
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
})

# Sample weights
mace_weights = {0: 1, 1: 3, 2: 4}
sample_weights_mace = np.array([mace_weights[y] for y in y_mace])

severity_weights = {0: 1.5, 1: 1.0}
sample_weights_severity = np.array([severity_weights[y] for y in y_severity])

# Train MACE model with best params
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_oof_preds = np.zeros(len(X_train))
mace_test_preds = np.zeros(len(X_test))
qwk_scores = []

print("\nTraining MACE model with optimized parameters...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_mace), 1):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_mace[train_idx], y_mace[val_idx]
    w_tr = sample_weights_mace[train_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        best_params_mace,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    val_preds_proba = model.predict(X_val, num_iteration=model.best_iteration)
    val_preds = np.argmax(val_preds_proba, axis=1)
    mace_oof_preds[val_idx] = val_preds

    qwk = cohen_kappa_score(y_val, val_preds, weights='quadratic')
    qwk_scores.append(qwk)
    print(f"Fold {fold} - QWK: {qwk:.4f}")

    test_preds_proba = model.predict(X_test, num_iteration=model.best_iteration)
    mace_test_preds += np.argmax(test_preds_proba, axis=1) / n_folds

print(f"\nMAC final QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

mace_test_preds_final = np.round(mace_test_preds).astype(int)

# Train SEVERITY model (use simpler params)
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

severity_test_preds = np.zeros(len(X_test))

print("\nTraining SEVERITY model...")

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_severity), 1):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_severity[train_idx], y_severity[val_idx]
    w_tr = sample_weights_severity[train_idx]

    train_data = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params_severity,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )

    test_preds = model.predict(X_test, num_iteration=model.best_iteration)
    severity_test_preds += test_preds / n_folds

print("[OK] SEVERITY model training complete")

# ============================================================================
# 5. GENERATE OPTIMIZED SUBMISSION
# ============================================================================

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds
})

print("\n" + "="*80)
print("SUBMISSION STATISTICS")
print("="*80)

print(f"\nMAC distribution:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY stats: min={submission['OUTCOME SEVERITY'].min():.4f}, "
      f"max={submission['OUTCOME SEVERITY'].max():.4f}, "
      f"mean={submission['OUTCOME SEVERITY'].mean():.4f}")

submission_file = 'cardihack_submission_optimized.csv'
submission.to_csv(submission_file, index=False)
print(f"\n[OK] Optimized submission saved to: {submission_file}")

print("\n" + "="*80)
print("OPTIMIZATION COMPLETE! Check the new submission file.")
print("="*80)
