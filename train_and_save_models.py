"""
CardI-HACK - Train and Save Models
Entrena los modelos optimizados y los guarda en disco
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CARDIHACK - TRAIN AND SAVE MODELS")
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
# 3. TRAIN AND SAVE MODELS (5-FOLD)
# ============================================================================

print("\n" + "="*80)
print("TRAINING MACE MODELS (5-FOLD)")
print("="*80)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

models_mace = []
models_severity = []
qwk_scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_mace), 1):
    print(f"\nFold {fold}/{n_folds}...")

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

    val_preds_proba = model_mace.predict(X_val, num_iteration=model_mace.best_iteration)
    val_preds = np.argmax(val_preds_proba, axis=1)
    qwk = cohen_kappa_score(y_val_mace, val_preds, weights='quadratic')
    qwk_scores.append(qwk)

    models_mace.append(model_mace)
    print(f"  QWK: {qwk:.4f}")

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

    models_severity.append(model_severity)

print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")

# ============================================================================
# 4. SAVE MODELS
# ============================================================================

print("\n" + "="*80)
print("SAVING MODELS")
print("="*80)

# Save individual fold models
for fold, (model_mace, model_severity) in enumerate(zip(models_mace, models_severity), 1):
    model_mace.save_model(f'models/mace_fold{fold}.txt')
    model_severity.save_model(f'models/severity_fold{fold}.txt')
    print(f"[OK] Saved fold {fold} models")

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("[OK] Saved scaler")

# Save feature columns
with open('models/feature_cols.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)
print("[OK] Saved feature columns")

# Save clinical features list
with open('models/clinical_features.pkl', 'wb') as f:
    pickle.dump(clinical_features, f)
print("[OK] Saved clinical features")

# Save model info
model_info = {
    'n_folds': n_folds,
    'qwk_scores': qwk_scores,
    'avg_qwk': np.mean(qwk_scores),
    'std_qwk': np.std(qwk_scores),
    'params_mace': params_mace,
    'params_severity': params_severity,
    'mace_weights': mace_weights,
    'severity_weights': severity_weights,
    'feature_count': len(feature_cols)
}

with open('models/model_info.pkl', 'wb') as f:
    pickle.dump(model_info, f)
print("[OK] Saved model info")

print("\n" + "="*80)
print("ALL MODELS SAVED SUCCESSFULLY")
print("="*80)
print(f"\nModels saved in: H:\\ToyotaCardiHack\\models\\")
print(f"  - 5 MACE models: mace_fold1.txt to mace_fold5.txt")
print(f"  - 5 SEVERITY models: severity_fold1.txt to severity_fold5.txt")
print(f"  - scaler.pkl")
print(f"  - feature_cols.pkl")
print(f"  - clinical_features.pkl")
print(f"  - model_info.pkl")
