"""
CardI-HACK - Feature Selection with Mutual Information
Selecciona los top SNPs mas informativos para SEVERITY
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import IsotonicRegression
from sklearn.feature_selection import mutual_info_classif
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
print("CARDIHACK - FEATURE SELECTION WITH MUTUAL INFORMATION")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

print(f"\n[OK] Data loaded: {train.shape}")

# ============================================================================
# 2. FEATURE SELECTION WITH MUTUAL INFORMATION
# ============================================================================

print("\n" + "="*80)
print("STEP 1: FEATURE SELECTION FOR SEVERITY")
print("="*80)

# Get all SNP columns
all_snp_cols = [f'SNP{i}' for i in range(1, 289)]
X_snps = train[all_snp_cols].fillna(0)

print(f"\nCalculating Mutual Information for {len(all_snp_cols)} SNPs...")

# Calculate MI scores for each SNP vs SEVERITY
mi_scores = mutual_info_classif(X_snps, y_severity, discrete_features=True, random_state=42)

# Create DataFrame with results
mi_df = pd.DataFrame({
    'SNP': all_snp_cols,
    'MI_Score': mi_scores
}).sort_values('MI_Score', ascending=False)

print(f"\n[OK] Mutual Information calculated")
print(f"\nTop 10 most informative SNPs:")
print(mi_df.head(10).to_string(index=False))

# Test different numbers of top SNPs
n_snps_to_test = [15, 30, 50]

print(f"\n\nWill test with: {n_snps_to_test} top SNPs")

# ============================================================================
# 3. FEATURE ENGINEERING FOR MACE (ALL FEATURES)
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

train_mace = engineer_features_mace(train)
test_mace = engineer_features_mace(test)

target_cols = ['OUTCOME SEVERITY', 'OUTCOME MACE']
id_col = 'ID'

# MACE features
mace_feature_cols = [col for col in train_mace.columns if col not in target_cols + [id_col]]
test_mace_cols = [col for col in mace_feature_cols if col in test_mace.columns]

X_train_mace = train_mace[mace_feature_cols].copy()
X_test_mace = test_mace[test_mace_cols].copy()

X_train_mace = X_train_mace.fillna(X_train_mace.median())
X_test_mace = X_test_mace.fillna(X_train_mace.median())

# Scale MACE features
clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                          'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                          'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler_mace = StandardScaler()
X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(X_train_mace[clinical_features_mace])
X_test_mace[clinical_features_mace] = scaler_mace.transform(X_test_mace[clinical_features_mace])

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

test_ids = test['trustii_id'].values

# ============================================================================
# 5. TRAIN MODELS WITH DIFFERENT NUMBER OF TOP SNPs
# ============================================================================

results = []

for n_top_snps in n_snps_to_test:
    print("\n" + "="*80)
    print(f"TESTING WITH TOP {n_top_snps} SNPs")
    print("="*80)

    # Select top SNPs
    top_snps = mi_df.head(n_top_snps)['SNP'].tolist()

    # Build SEVERITY features with selected SNPs
    severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
    severity_feature_cols = severity_base_cols + top_snps

    # Create PRS from selected SNPs
    train_severity = train.copy()
    test_severity = test.copy()

    train_severity['PRS_selected'] = train[top_snps].sum(axis=1)
    test_severity['PRS_selected'] = test[top_snps].sum(axis=1)

    train_severity['age_prs'] = train_severity['Age_Baseline'] * train_severity['PRS_selected']
    test_severity['age_prs'] = test_severity['Age_Baseline'] * test_severity['PRS_selected']

    severity_feature_cols_final = severity_feature_cols + ['PRS_selected', 'age_prs']
    test_severity_cols = [col for col in severity_feature_cols_final if col in test_severity.columns]

    X_train_severity = train_severity[severity_feature_cols_final].copy()
    X_test_severity = test_severity[test_severity_cols].copy()

    X_train_severity = X_train_severity.fillna(X_train_severity.median())
    X_test_severity = X_test_severity.fillna(X_train_severity.median())

    # Scale SEVERITY features
    severity_scale_cols = ['Age_Baseline', 'PRS_selected', 'age_prs']
    scaler_severity = StandardScaler()
    X_train_severity[severity_scale_cols] = scaler_severity.fit_transform(X_train_severity[severity_scale_cols])
    X_test_severity[severity_scale_cols] = scaler_severity.transform(X_test_severity[severity_scale_cols])

    print(f"\nSEVERITY features: {len(severity_feature_cols_final)}")
    print(f"  Base: {severity_base_cols}")
    print(f"  Top SNPs: {n_top_snps}")
    print(f"  Engineered: ['PRS_selected', 'age_prs']")
    print(f"  Samples/Features ratio: {len(X_train_severity)}/{len(severity_feature_cols_final)} = {len(X_train_severity)/len(severity_feature_cols_final):.2f}:1")

    # Cross-validation
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
    severity_oof_preds_raw = np.zeros(len(X_train_severity))
    severity_oof_preds_calibrated = np.zeros(len(X_train_severity))

    mace_test_preds_proba = np.zeros((len(X_test_mace), 3))  # Changed: store probabilities for 3 classes
    severity_test_preds_raw = np.zeros(len(X_test_severity))

    calibrators = []
    qwk_scores = []

    print(f"\nTraining 5-Fold CV...")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
        # MACE model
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
        mace_test_preds_proba += test_preds_proba_mace / n_folds  # Fixed: average probabilities, not classes

        # SEVERITY model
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

        # Isotonic calibration
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(val_preds_sev_raw, y_val_sev)
        calibrators.append(calibrator)

        val_preds_sev_calibrated = calibrator.transform(val_preds_sev_raw)
        severity_oof_preds_calibrated[val_idx] = val_preds_sev_calibrated

        test_preds_sev_raw = model_severity.predict(X_test_severity, num_iteration=model_severity.best_iteration)
        severity_test_preds_raw += test_preds_sev_raw / n_folds

    mace_test_preds_final = np.argmax(mace_test_preds_proba, axis=1)  # Fixed: argmax of averaged probabilities

    # Apply calibration to test
    severity_test_preds_calibrated = np.zeros(len(X_test_severity))
    for calibrator in calibrators:
        severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

    # Calculate official score
    true_df = pd.DataFrame({
        'OUTCOME MACE': y_mace,
        'OUTCOME SEVERITY': y_severity
    })

    pred_df = pd.DataFrame({
        'OUTCOME MACE': mace_oof_preds_class,
        'OUTCOME SEVERITY': np.clip(severity_oof_preds_calibrated, 1e-15, 1 - 1e-15)
    })

    official_score = compute_cardihack_score(true_df, pred_df)

    # Store results
    results.append({
        'n_snps': n_top_snps,
        'score': official_score,
        'qwk_avg': np.mean(qwk_scores),
        'qwk_std': np.std(qwk_scores)
    })

    print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
    print(f"[OK] Official Score: {official_score:.4f}")

# ============================================================================
# 6. RESULTS COMPARISON
# ============================================================================

print("\n" + "="*80)
print("RESULTS SUMMARY")
print("="*80)

results_df = pd.DataFrame(results)
print(f"\n{results_df.to_string(index=False)}")

best_result = results_df.loc[results_df['score'].idxmax()]
best_n_snps = int(best_result['n_snps'])
best_score = best_result['score']

print(f"\n" + "="*80)
print(f"BEST CONFIGURATION: TOP {best_n_snps} SNPs")
print(f"Score: {best_score:.4f}")
print("="*80)

print(f"\nImprovement over baseline (0.1408):")
print(f"  Absolute: {best_score - 0.1408:+.4f}")
print(f"  Relative: {(best_score - 0.1408) / 0.1408 * 100:+.1f}%")

# ============================================================================
# 7. RETRAIN WITH BEST CONFIGURATION AND SAVE SUBMISSION
# ============================================================================

print(f"\n" + "="*80)
print(f"RETRAINING WITH BEST CONFIGURATION (TOP {best_n_snps} SNPs)")
print("="*80)

# Select top SNPs
top_snps = mi_df.head(best_n_snps)['SNP'].tolist()

# Build features
severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']
severity_feature_cols = severity_base_cols + top_snps

train_severity = train.copy()
test_severity = test.copy()

train_severity['PRS_selected'] = train[top_snps].sum(axis=1)
test_severity['PRS_selected'] = test[top_snps].sum(axis=1)

train_severity['age_prs'] = train_severity['Age_Baseline'] * train_severity['PRS_selected']
test_severity['age_prs'] = test_severity['Age_Baseline'] * test_severity['PRS_selected']

severity_feature_cols_final = severity_feature_cols + ['PRS_selected', 'age_prs']
test_severity_cols = [col for col in severity_feature_cols_final if col in test_severity.columns]

X_train_severity = train_severity[severity_feature_cols_final].copy()
X_test_severity = test_severity[test_severity_cols].copy()

X_train_severity = X_train_severity.fillna(X_train_severity.median())
X_test_severity = X_test_severity.fillna(X_train_severity.median())

severity_scale_cols = ['Age_Baseline', 'PRS_selected', 'age_prs']
scaler_severity = StandardScaler()
X_train_severity[severity_scale_cols] = scaler_severity.fit_transform(X_train_severity[severity_scale_cols])
X_test_severity[severity_scale_cols] = scaler_severity.transform(X_test_severity[severity_scale_cols])

# Final training
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

mace_test_preds_proba = np.zeros((len(X_test_mace), 3))  # Fixed: store probabilities for 3 classes
severity_test_preds_raw = np.zeros(len(X_test_severity))
calibrators = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
    # MACE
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

    test_preds_proba_mace = model_mace.predict(X_test_mace, num_iteration=model_mace.best_iteration)
    mace_test_preds_proba += test_preds_proba_mace / n_folds  # Fixed: average probabilities, not classes

    # SEVERITY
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

    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_preds_sev_raw, y_val_sev)
    calibrators.append(calibrator)

    test_preds_sev_raw = model_severity.predict(X_test_severity, num_iteration=model_severity.best_iteration)
    severity_test_preds_raw += test_preds_sev_raw / n_folds

mace_test_preds_final = np.argmax(mace_test_preds_proba, axis=1)  # Fixed: argmax of averaged probabilities

severity_test_preds_calibrated = np.zeros(len(X_test_severity))
for calibrator in calibrators:
    severity_test_preds_calibrated += calibrator.transform(severity_test_preds_raw) / n_folds

# Save submission
submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': severity_test_preds_calibrated
})

submission_file = f'cardihack_submission_FeatureSelection_Top{best_n_snps}.csv'
submission.to_csv(submission_file, index=False)

print(f"\n[OK] Submission saved to: {submission_file}")

# Save selected SNPs for reference
selected_snps_df = mi_df.head(best_n_snps)
selected_snps_df.to_csv(f'selected_top_{best_n_snps}_snps.csv', index=False)
print(f"[OK] Selected SNPs saved to: selected_top_{best_n_snps}_snps.csv")

print("\n" + "="*80)
print("FEATURE SELECTION COMPLETE")
print("="*80)

print(f"\n** FINAL SCORE: {best_score:.4f} **")
print(f"** IMPROVEMENT: {best_score - 0.1408:+.4f} ({(best_score - 0.1408) / 0.1408 * 100:+.1f}%) **")
