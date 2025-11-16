#!/usr/bin/env python
"""
CardI-HACK: Neural Networks with SNP Embeddings
Target: 0.22+ Score
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.utils.class_weight import compute_sample_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")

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
print("\n" + "="*60)
print("Loading data...")
print("="*60)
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

def create_mace_model(n_snps, n_clinical_features, embedding_dim=8):
    """Neural network with embeddings for MACE prediction (3 classes)"""
    # SNP inputs (categorical: 0, 1, 2)
    snp_inputs = []
    snp_embeddings = []

    for i in range(n_snps):
        snp_input = Input(shape=(1,), name=f'snp_{i}')
        snp_inputs.append(snp_input)

        # Embedding: 3 categories (0, 1, 2) → embedding_dim dimensions
        embedding = layers.Embedding(
            input_dim=3,
            output_dim=embedding_dim,
            name=f'embedding_snp_{i}'
        )(snp_input)
        embedding = layers.Flatten()(embedding)
        snp_embeddings.append(embedding)

    # Clinical features input
    clinical_input = Input(shape=(n_clinical_features,), name='clinical')

    # Concatenate all embeddings + clinical features
    if snp_embeddings:
        concatenated = layers.Concatenate()(snp_embeddings + [clinical_input])
    else:
        concatenated = clinical_input

    # Deep network
    x = layers.BatchNormalization()(concatenated)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    # Output: 3 classes (MACE: 0, 1, 2)
    output = layers.Dense(3, activation='softmax', name='mace_output')(x)

    model = Model(inputs=snp_inputs + [clinical_input], outputs=output)

    return model

def create_severity_model(n_snps, n_clinical_features, embedding_dim=8):
    """Neural network with embeddings for SEVERITY prediction (binary)"""
    # SNP inputs
    snp_inputs = []
    snp_embeddings = []

    for i in range(n_snps):
        snp_input = Input(shape=(1,), name=f'snp_{i}')
        snp_inputs.append(snp_input)

        embedding = layers.Embedding(
            input_dim=3,
            output_dim=embedding_dim,
            name=f'embedding_snp_{i}'
        )(snp_input)
        embedding = layers.Flatten()(embedding)
        snp_embeddings.append(embedding)

    # Clinical features
    clinical_input = Input(shape=(n_clinical_features,), name='clinical')

    # Concatenate
    if snp_embeddings:
        concatenated = layers.Concatenate()(snp_embeddings + [clinical_input])
    else:
        concatenated = clinical_input

    # Deep network (smaller than MACE)
    x = layers.BatchNormalization()(concatenated)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.2)(x)

    # Output: binary (SEVERITY: 0 or 1)
    output = layers.Dense(1, activation='sigmoid', name='severity_output')(x)

    model = Model(inputs=snp_inputs + [clinical_input], outputs=output)

    return model

def prepare_nn_inputs(df, snp_cols, clinical_cols):
    """Prepare inputs for neural network"""
    snp_inputs = [df[snp].values for snp in snp_cols]
    clinical_input = df[clinical_cols].values

    return snp_inputs + [clinical_input]

# 5-Fold Cross-Validation Training
print("\n" + "="*60)
print(f"Training 5-Fold CV with Neural Networks (Top {N_TOP_SNPS} SNPs + Embeddings)")
print("="*60)

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

# For OOF predictions
mace_oof_preds_class = np.zeros(len(train), dtype=int)
severity_oof_preds_raw = np.zeros(len(train))

# For test predictions
mace_test_preds_proba = np.zeros((len(test), 3))
severity_test_preds_raw = np.zeros(len(test))

qwk_scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(train, y_mace), 1):
    print(f"\n{'='*60}")
    print(f"Fold {fold}/{n_folds}")
    print(f"{'='*60}")

    # ===== Feature Selection per Fold (avoid leakage) =====
    X_snps_fold_train = train.iloc[train_idx][all_snp_cols].fillna(0)
    y_sev_fold_train = y_severity[train_idx]

    # Select top SNPs based on mutual information with SEVERITY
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
    print(f"\nTop {N_TOP_SNPS} SNPs selected for this fold")
    print(f"MI Score range: {mi_df.iloc[0]['MI_Score']:.4f} - {mi_df.iloc[N_TOP_SNPS-1]['MI_Score']:.4f}")

    # ===== Prepare MACE features =====
    mace_clinical_cols = [
        'Age_Baseline', 'Age_Diag', 'BMI', 'BSA', 'Epaiss_max',
        'Gradient', 'FEVG', 'Diam_OG', 'Genre', 'Variant.Pathogene',
        'PRS_simple', 'age_thickness', 'lvef_age', 'bmi_bsa',
        'age_gradient', 'fevg_gradient'
    ]

    # Prepare MACE data
    train_mace_data = train.iloc[train_idx][top_snps_this_fold + mace_clinical_cols].fillna(0)
    val_mace_data = train.iloc[val_idx][top_snps_this_fold + mace_clinical_cols].fillna(0)
    test_mace_data = test[top_snps_this_fold + mace_clinical_cols].fillna(0)

    # Scale clinical features
    scaler_mace = StandardScaler()
    train_mace_data[mace_clinical_cols] = scaler_mace.fit_transform(train_mace_data[mace_clinical_cols])
    val_mace_data[mace_clinical_cols] = scaler_mace.transform(val_mace_data[mace_clinical_cols])
    test_mace_data[mace_clinical_cols] = scaler_mace.transform(test_mace_data[mace_clinical_cols])

    # Prepare inputs for NN
    X_train_mace = prepare_nn_inputs(train_mace_data, top_snps_this_fold, mace_clinical_cols)
    X_val_mace = prepare_nn_inputs(val_mace_data, top_snps_this_fold, mace_clinical_cols)
    X_test_mace = prepare_nn_inputs(test_mace_data, top_snps_this_fold, mace_clinical_cols)

    y_train_mace = y_mace[train_idx]
    y_val_mace = y_mace[val_idx]

    # Class weights for MACE
    mace_weights = {0: 1, 1: 3, 2: 4}
    sample_weights_mace = np.array([mace_weights[y] for y in y_train_mace])

    # ===== Train MACE Model =====
    print(f"\n--- Training MACE Model ---")
    model_mace = create_mace_model(
        n_snps=N_TOP_SNPS,
        n_clinical_features=len(mace_clinical_cols),
        embedding_dim=8
    )

    model_mace.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks_mace = [
        EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=0)
    ]

    history_mace = model_mace.fit(
        X_train_mace,
        y_train_mace,
        validation_data=(X_val_mace, y_val_mace),
        epochs=200,
        batch_size=32,
        sample_weight=sample_weights_mace,
        callbacks=callbacks_mace,
        verbose=0
    )

    # Predictions
    val_preds_proba_mace = model_mace.predict(X_val_mace, verbose=0)
    val_preds_class_mace = np.argmax(val_preds_proba_mace, axis=1)
    mace_oof_preds_class[val_idx] = val_preds_class_mace

    # QWK score
    val_weights_mace = np.array([mace_weights[y] for y in y_val_mace])
    qwk = cohen_kappa_score(
        y_val_mace,
        val_preds_class_mace,
        weights='quadratic',
        sample_weight=val_weights_mace
    )
    qwk_scores.append(qwk)

    print(f"Best epoch: {len(history_mace.history['loss']) - 30}")
    print(f"Val Loss: {min(history_mace.history['val_loss']):.4f}")
    print(f"QWK Score: {qwk:.4f}")

    # Test predictions
    test_preds_proba_mace = model_mace.predict(X_test_mace, verbose=0)
    mace_test_preds_proba += test_preds_proba_mace / n_folds

    # ===== Prepare SEVERITY features =====
    severity_clinical_cols = [
        'Age_Baseline', 'Genre', 'Variant.Pathogene', 'PRS_simple'
    ]

    train_sev_data = train.iloc[train_idx][top_snps_this_fold + severity_clinical_cols].fillna(0)
    val_sev_data = train.iloc[val_idx][top_snps_this_fold + severity_clinical_cols].fillna(0)
    test_sev_data = test[top_snps_this_fold + severity_clinical_cols].fillna(0)

    # Scale
    scaler_sev = StandardScaler()
    train_sev_data[severity_clinical_cols] = scaler_sev.fit_transform(train_sev_data[severity_clinical_cols])
    val_sev_data[severity_clinical_cols] = scaler_sev.transform(val_sev_data[severity_clinical_cols])
    test_sev_data[severity_clinical_cols] = scaler_sev.transform(test_sev_data[severity_clinical_cols])

    # Prepare inputs
    X_train_sev = prepare_nn_inputs(train_sev_data, top_snps_this_fold, severity_clinical_cols)
    X_val_sev = prepare_nn_inputs(val_sev_data, top_snps_this_fold, severity_clinical_cols)
    X_test_sev = prepare_nn_inputs(test_sev_data, top_snps_this_fold, severity_clinical_cols)

    y_train_sev = y_severity[train_idx]
    y_val_sev = y_severity[val_idx]

    # Class weights for SEVERITY
    sev_weights = {0: 1.5, 1: 1.0}
    sample_weights_sev = np.array([sev_weights[y] for y in y_train_sev])

    # ===== Train SEVERITY Model =====
    print(f"\n--- Training SEVERITY Model ---")
    model_severity = create_severity_model(
        n_snps=N_TOP_SNPS,
        n_clinical_features=len(severity_clinical_cols),
        embedding_dim=8
    )

    model_severity.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    callbacks_sev = [
        EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=0)
    ]

    history_sev = model_severity.fit(
        X_train_sev,
        y_train_sev,
        validation_data=(X_val_sev, y_val_sev),
        epochs=200,
        batch_size=32,
        sample_weight=sample_weights_sev,
        callbacks=callbacks_sev,
        verbose=0
    )

    # Predictions
    val_preds_sev = model_severity.predict(X_val_sev, verbose=0).flatten()
    severity_oof_preds_raw[val_idx] = val_preds_sev

    # Evaluate
    val_weights_sev = np.array([sev_weights[y] for y in y_val_sev])
    val_logloss = log_loss(y_val_sev, val_preds_sev, sample_weight=val_weights_sev)

    print(f"Best epoch: {len(history_sev.history['loss']) - 30}")
    print(f"Val Loss: {min(history_sev.history['val_loss']):.4f}")
    print(f"Weighted Log Loss: {val_logloss:.4f}")

    # Test predictions
    test_preds_sev = model_severity.predict(X_test_sev, verbose=0).flatten()
    severity_test_preds_raw += test_preds_sev / n_folds

    print(f"\n{'='*60}")

# Compute official CV score
true_df = pd.DataFrame({
    'OUTCOME MACE': y_mace,
    'OUTCOME SEVERITY': y_severity
})

pred_df = pd.DataFrame({
    'OUTCOME MACE': mace_oof_preds_class,
    'OUTCOME SEVERITY': np.clip(severity_oof_preds_raw, 1e-15, 1 - 1e-15)
})

cv_score = compute_cardihack_score(true_df, pred_df)

print(f"\n{'='*60}")
print(f"FINAL CROSS-VALIDATION RESULTS")
print(f"{'='*60}")
print(f"Average QWK: {np.mean(qwk_scores):.4f} (+/- {np.std(qwk_scores):.4f})")
print(f"QWK per fold: {[f'{q:.4f}' for q in qwk_scores]}")
print(f"\nOfficial CV Score: {cv_score:.4f}")
print(f"{'='*60}")

# Generate Submission
mace_test_preds_final = np.argmax(mace_test_preds_proba, axis=1)
severity_test_preds_final = severity_test_preds_raw

submission = pd.DataFrame({
    'trustii_id': test_ids,
    'OUTCOME MACE': mace_test_preds_final,
    'OUTCOME SEVERITY': np.clip(severity_test_preds_final, 1e-15, 1 - 1e-15)
})

submission.to_csv('cardihack_submission_neural_embeddings.csv', index=False)

print("\n" + "="*60)
print("SUBMISSION GENERATED")
print("="*60)
print(f"\nSubmission saved: cardihack_submission_neural_embeddings.csv")
print(f"Submission shape: {submission.shape}")
print(f"\nFirst 5 rows:")
print(submission.head())
print(f"\nMACE distribution in test predictions:")
print(submission['OUTCOME MACE'].value_counts().sort_index())
print(f"\nSEVERITY statistics in test predictions:")
print(submission['OUTCOME SEVERITY'].describe())
