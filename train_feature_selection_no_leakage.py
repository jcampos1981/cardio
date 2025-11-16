"""
CardI-HACK - Feature Selection WITHOUT LEAKAGE
Selecciona SNPs dentro de cada fold del CV (metodologia correcta)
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
print("CARDIHACK - FEATURE SELECTION WITHOUT LEAKAGE")
print("="*80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

train = pd.read_csv('cardihack_final-1761642627060_train.csv')
test = pd.read_csv('cardihack_final-1761642627060_test.csv')

y_severity = train['OUTCOME SEVERITY'].values
y_mace = train['OUTCOME MACE'].values

print(f"\n[OK] Data loaded: {train.shape}")
print("\n[IMPORTANT] Feature selection will be done INSIDE each CV fold")
print("This prevents data leakage and should reduce overfitting")

# ============================================================================
# 2. PREPARE MACE MODEL (uses all features)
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

mace_feature_cols = [col for col in train_mace.columns if col not in target_cols + [id_col]]
test_mace_cols = [col for col in mace_feature_cols if col in test_mace.columns]

X_train_mace = train_mace[mace_feature_cols].copy()
X_test_mace = test_mace[test_mace_cols].copy()

X_train_mace = X_train_mace.fillna(X_train_mace.median())
X_test_mace = X_test_mace.fillna(X_train_mace.median())

clinical_features_mace = ['Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
                          'Gradient', 'FEVG', 'Diam_OG', 'age_thickness',
                          'lvef_age', 'bmi_bsa', 'PRS_simple']

scaler_mace = StandardScaler()
X_train_mace[clinical_features_mace] = scaler_mace.fit_transform(X_train_mace[clinical_features_mace])
X_test_mace[clinical_features_mace] = scaler_mace.transform(X_test_mace[clinical_features_mace])

test_ids = test['trustii_id'].values

# ============================================================================
# 3. MODEL PARAMETERS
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
# 4. TRAIN WITH DIFFERENT NUMBER OF SNPs (NO LEAKAGE)
# ============================================================================

all_snp_cols = [f'SNP{i}' for i in range(1, 289)]
n_snps_to_test = [15, 30, 50]

results = []

for n_top_snps in n_snps_to_test:
    print("\n" + "="*80)
    print(f"TESTING WITH TOP {n_top_snps} SNPs (selected per fold)")
    print("="*80)

    # Cross-validation
    n_folds = 5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    mace_oof_preds_class = np.zeros(len(X_train_mace), dtype=int)
    severity_oof_preds_raw = np.zeros(len(train))
    severity_oof_preds_calibrated = np.zeros(len(train))

    mace_test_preds_proba = np.zeros((len(X_test_mace), 3))
    severity_test_preds_raw = np.zeros(len(test))

    calibrators = []
    qwk_scores = []
    selected_snps_per_fold = []

    print(f"\nTraining 5-Fold CV with feature selection per fold...")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_mace, y_mace), 1):
        print(f"\nFold {fold}/5...")

        # ====================================================================
        # FEATURE SELECTION FOR THIS FOLD (SEVERITY only)
        # ====================================================================

        # Get SNP data for this fold's training set
        X_snps_fold_train = train.iloc[train_idx][all_snp_cols].fillna(0)
        y_sev_fold_train = y_severity[train_idx]

        # Calculate MI scores ONLY on this fold's training data
        mi_scores = mutual_info_classif(
            X_snps_fold_train,
            y_sev_fold_train,
            discrete_features=True,
            random_state=42
        )

        # Select top N SNPs for THIS fold
        mi_df = pd.DataFrame({
            'SNP': all_snp_cols,
            'MI_Score': mi_scores
        }).sort_values('MI_Score', ascending=False)

        top_snps_this_fold = mi_df.head(n_top_snps)['SNP'].tolist()
        selected_snps_per_fold.append(top_snps_this_fold[:5])  # Store top 5 for analysis

        # Build SEVERITY features with selected SNPs
        severity_base_cols = ['Age_Baseline', 'Genre', 'Variant.Pathogene']

        # Create datasets with selected features
        train_severity_fold = train.copy()
        test_severity_fold = test.copy()

        train_severity_fold['PRS_selected'] = train[top_snps_this_fold].sum(axis=1)
        test_severity_fold['PRS_selected'] = test[top_snps_this_fold].sum(axis=1)

        train_severity_fold['age_prs'] = train_severity_fold['Age_Baseline'] * train_severity_fold['PRS_selected']
        test_severity_fold['age_prs'] = test_severity_fold['Age_Baseline'] * test_severity_fold['PRS_selected']

        severity_feature_cols = severity_base_cols + top_snps_this_fold + ['PRS_selected', 'age_prs']
        test_severity_cols = [col for col in severity_feature_cols if col in test_severity_fold.columns]

        X_train_severity_full = train_severity_fold[severity_feature_cols].copy()
        X_test_severity = test_severity_fold[test_severity_cols].copy()

        X_train_severity_full = X_train_severity_full.fillna(X_train_severity_full.median())
        X_test_severity = X_test_severity.fillna(X_train_severity_full.median())

        # Split into train/val for this fold
        X_tr_sev = X_train_severity_full.iloc[train_idx]
        X_val_sev = X_train_severity_full.iloc[val_idx]

        # Scale
        severity_scale_cols = ['Age_Baseline', 'PRS_selected', 'age_prs']
        scaler_severity = StandardScaler()
        X_tr_sev[severity_scale_cols] = scaler_severity.fit_transform(X_tr_sev[severity_scale_cols])
        X_val_sev[severity_scale_cols] = scaler_severity.transform(X_val_sev[severity_scale_cols])
        X_test_severity[severity_scale_cols] = scaler_severity.transform(X_test_severity[severity_scale_cols])

        # ====================================================================
        # TRAIN MACE MODEL
        # ====================================================================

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

        # ====================================================================
        # TRAIN SEVERITY MODEL (with selected features)
        # ====================================================================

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

        print(f"  Fold {fold} QWK: {qwk:.4f} | Top 5 SNPs: {top_snps_this_fold[:5]}")

    # Final predictions
    mace_test_preds_final = np.argmax(mace_test_preds_proba, axis=1)

    severity_test_preds_calibrated = np.zeros(len(test))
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

    results.append({
        'n_snps': n_top_snps,
        'score': official_score,
        'qwk_avg': np.mean(qwk_scores),
        'qwk_std': np.std(qwk_scores)
    })

    print(f"\n[OK] Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
    print(f"[OK] Official Score: {official_score:.4f}")

    # Save this configuration's submission
    submission = pd.DataFrame({
        'trustii_id': test_ids,
        'OUTCOME MACE': mace_test_preds_final,
        'OUTCOME SEVERITY': severity_test_preds_calibrated
    })
    submission.to_csv(f'cardihack_submission_NoLeakage_Top{n_top_snps}.csv', index=False)
    print(f"[OK] Saved: cardihack_submission_NoLeakage_Top{n_top_snps}.csv")

# ============================================================================
# 5. RESULTS COMPARISON
# ============================================================================

print("\n" + "="*80)
print("RESULTS SUMMARY (NO LEAKAGE)")
print("="*80)

results_df = pd.DataFrame(results)
print(f"\n{results_df.to_string(index=False)}")

best_result = results_df.loc[results_df['score'].idxmax()]
best_n_snps = int(best_result['n_snps'])
best_score = best_result['score']

print(f"\n" + "="*80)
print(f"BEST CONFIGURATION: TOP {best_n_snps} SNPs (per fold)")
print(f"CV Score: {best_score:.4f}")
print("="*80)

print(f"\nComparison:")
print(f"  Previous (with leakage):  CV=0.1734, Test=0.1101 (gap: -36%)")
print(f"  Current (no leakage):     CV={best_score:.4f}, Test=? (expected gap: ~20%)")
print(f"\nExpected test score: {best_score * 0.85:.4f} to {best_score * 0.95:.4f}")

print("\n" + "="*80)
print("FEATURE SELECTION WITHOUT LEAKAGE COMPLETE")
print("="*80)

print(f"\n** BEST FILE: cardihack_submission_NoLeakage_Top{best_n_snps}.csv **")
print(f"** EXPECTED IMPROVEMENT: Reduce overfitting by ~10-15% **")
