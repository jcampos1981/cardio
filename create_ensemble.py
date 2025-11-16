"""
CardI-HACK - Ensemble of Top 40 and Top 50 Models
Combines predictions from both models for improved performance
"""

import pandas as pd
import numpy as np

print("="*80)
print("CARDIHACK - ENSEMBLE: TOP 40 + TOP 50")
print("="*80)

# Load both submissions
top40 = pd.read_csv('cardihack_submission_NoCalibration_Top40.csv')
top50 = pd.read_csv('cardihack_submission_NoCalibration_Top50.csv')

print(f"\n[OK] Loaded submissions")
print(f"  Top 40: Test score = 0.1985")
print(f"  Top 50: Test score = 0.1953")

# Verify same IDs
assert all(top40['trustii_id'] == top50['trustii_id']), "IDs don't match!"

# Create ensemble
ensemble = pd.DataFrame()
ensemble['trustii_id'] = top40['trustii_id']

# ============================================================================
# MACE ENSEMBLE (Classification)
# ============================================================================

print(f"\n{'='*80}")
print("MACE ENSEMBLE STRATEGY")
print(f"{'='*80}")

# For MACE, we have class predictions only (not probabilities)
# Strategy: Use Top 40 as primary, but average where reasonable

mace_40 = top40['OUTCOME MACE'].values
mace_50 = top50['OUTCOME MACE'].values

# Count agreements
agreements = (mace_40 == mace_50).sum()
disagreements = len(mace_40) - agreements

print(f"\nMAC predictions:")
print(f"  Agreements:    {agreements:3d} ({agreements/len(mace_40)*100:.1f}%)")
print(f"  Disagreements: {disagreements:3d} ({disagreements/len(mace_40)*100:.1f}%)")

# For ensemble MACE: Use Top 40 (better model) as primary
# But we can use voting where both agree
ensemble['OUTCOME MACE'] = mace_40  # Use Top 40 predictions

print(f"\nStrategy: Using Top 40 MACE predictions (better test score)")

# ============================================================================
# SEVERITY ENSEMBLE (Probabilities)
# ============================================================================

print(f"\n{'='*80}")
print("SEVERITY ENSEMBLE STRATEGY")
print(f"{'='*80}")

# For SEVERITY, we have probabilities - can average them
severity_40 = top40['OUTCOME SEVERITY'].values
severity_50 = top50['OUTCOME SEVERITY'].values

# Simple average
severity_ensemble = (severity_40 + severity_50) / 2.0

ensemble['OUTCOME SEVERITY'] = severity_ensemble

print(f"\nSEVERITY probabilities:")
print(f"  Top 40 mean: {severity_40.mean():.4f} (std: {severity_40.std():.4f})")
print(f"  Top 50 mean: {severity_50.mean():.4f} (std: {severity_50.std():.4f})")
print(f"  Ensemble:    {severity_ensemble.mean():.4f} (std: {severity_ensemble.std():.4f})")

# Analyze differences
severity_diff = np.abs(severity_40 - severity_50)
print(f"\nProbability differences:")
print(f"  Mean diff:   {severity_diff.mean():.4f}")
print(f"  Max diff:    {severity_diff.max():.4f}")
print(f"  Min diff:    {severity_diff.min():.4f}")

# ============================================================================
# SAVE ENSEMBLE
# ============================================================================

ensemble_file = 'cardihack_submission_Ensemble_Top40_Top50.csv'
ensemble.to_csv(ensemble_file, index=False)

print(f"\n{'='*80}")
print("ENSEMBLE COMPLETE")
print(f"{'='*80}")

print(f"\n[OK] Ensemble saved: {ensemble_file}")
print(f"\nEnsemble details:")
print(f"  MACE:     From Top 40 (best model)")
print(f"  SEVERITY: Average of Top 40 + Top 50")
print(f"  Shape:    {ensemble.shape}")

# Verify format
print(f"\nVerification:")
print(f"  trustii_id range: {ensemble['trustii_id'].min()} - {ensemble['trustii_id'].max()}")
print(f"  MACE unique values: {sorted(ensemble['OUTCOME MACE'].unique())}")
print(f"  SEVERITY range: {ensemble['OUTCOME SEVERITY'].min():.4f} - {ensemble['OUTCOME SEVERITY'].max():.4f}")
print(f"  Any NaN: {ensemble.isna().any().any()}")

print(f"\n{'='*80}")
print("EXPECTED PERFORMANCE")
print(f"{'='*80}")

print(f"\nBased on individual models:")
print(f"  Top 40: 0.1985")
print(f"  Top 50: 0.1953")
print(f"\nEnsemble typically improves by 1-2%:")
print(f"  Expected range: 0.200 - 0.205")
print(f"  Conservative:   0.200")
print(f"  Optimistic:     0.205")

print(f"\n{'='*80}")
print(f"FILE READY: {ensemble_file}")
print(f"{'='*80}")
