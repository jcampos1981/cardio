"""
CardI-HACK - Ensemble of Top 40 and Top 42 Models (BEST MODELS)
Combines predictions from the two best performing models
"""

import pandas as pd
import numpy as np

print("="*80)
print("CARDIHACK - ENSEMBLE: TOP 40 + TOP 42 (BEST MODELS)")
print("="*80)

# Load both submissions
top40 = pd.read_csv('cardihack_submission_NoCalibration_Top40.csv')
top42 = pd.read_csv('cardihack_submission_NoCalibration_Top42.csv')

print(f"\n[OK] Loaded submissions")
print(f"  Top 40: Test score = 0.1985")
print(f"  Top 42: Test score = 0.1987 (BEST)")

# Verify same IDs
assert all(top40['trustii_id'] == top42['trustii_id']), "IDs don't match!"

# Create ensemble
ensemble = pd.DataFrame()
ensemble['trustii_id'] = top40['trustii_id']

# ============================================================================
# MACE ENSEMBLE (Classification)
# ============================================================================

print(f"\n{'='*80}")
print("MACE ENSEMBLE STRATEGY")
print(f"{'='*80}")

mace_40 = top40['OUTCOME MACE'].values
mace_42 = top42['OUTCOME MACE'].values

# Count agreements
agreements = (mace_40 == mace_42).sum()
disagreements = len(mace_40) - agreements

print(f"\nMACE predictions:")
print(f"  Agreements:    {agreements:3d} ({agreements/len(mace_40)*100:.1f}%)")
print(f"  Disagreements: {disagreements:3d} ({disagreements/len(mace_40)*100:.1f}%)")

# For ensemble MACE: Use Top 42 (better model) as primary
ensemble['OUTCOME MACE'] = mace_42  # Use Top 42 predictions

if disagreements > 0:
    print(f"\nStrategy: Using Top 42 MACE predictions (best test score)")
    # Show disagreements
    diff_mask = mace_40 != mace_42
    print(f"Disagreements at indices: {np.where(diff_mask)[0].tolist()}")
    for idx in np.where(diff_mask)[0][:5]:  # Show first 5
        print(f"  Sample {idx}: Top40={mace_40[idx]}, Top42={mace_42[idx]}")
else:
    print(f"\nAll MACE predictions are identical - using either model")

# ============================================================================
# SEVERITY ENSEMBLE (Probabilities)
# ============================================================================

print(f"\n{'='*80}")
print("SEVERITY ENSEMBLE STRATEGY")
print(f"{'='*80}")

# For SEVERITY, we have probabilities - can average them
severity_40 = top40['OUTCOME SEVERITY'].values
severity_42 = top42['OUTCOME SEVERITY'].values

# Simple average
severity_ensemble = (severity_40 + severity_42) / 2.0

# Also try weighted average favoring Top 42 (slightly better)
severity_weighted = 0.45 * severity_40 + 0.55 * severity_42

print(f"\nSEVERITY probabilities:")
print(f"  Top 40 mean: {severity_40.mean():.4f} (std: {severity_40.std():.4f})")
print(f"  Top 42 mean: {severity_42.mean():.4f} (std: {severity_42.std():.4f})")
print(f"  Simple avg:  {severity_ensemble.mean():.4f} (std: {severity_ensemble.std():.4f})")
print(f"  Weighted:    {severity_weighted.mean():.4f} (std: {severity_weighted.std():.4f})")

# Analyze differences
severity_diff = np.abs(severity_40 - severity_42)
print(f"\nProbability differences:")
print(f"  Mean diff:   {severity_diff.mean():.4f}")
print(f"  Max diff:    {severity_diff.max():.4f}")
print(f"  Min diff:    {severity_diff.min():.4f}")
print(f"  Median diff: {np.median(severity_diff):.4f}")

# Correlation between models
correlation = np.corrcoef(severity_40, severity_42)[0, 1]
print(f"  Correlation: {correlation:.4f}")

# Use simple average (models are very close in performance)
ensemble['OUTCOME SEVERITY'] = severity_ensemble

# ============================================================================
# SAVE ENSEMBLE
# ============================================================================

ensemble_file = 'cardihack_submission_Ensemble_Top40_Top42.csv'
ensemble.to_csv(ensemble_file, index=False)

print(f"\n{'='*80}")
print("ENSEMBLE COMPLETE")
print(f"{'='*80}")

print(f"\n[OK] Ensemble saved: {ensemble_file}")
print(f"\nEnsemble details:")
print(f"  MACE:     From Top 42 (best model)")
print(f"  SEVERITY: Simple average of Top 40 + Top 42")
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
print(f"  Top 42: 0.1987 (BEST)")
print(f"\nEnsemble analysis:")
print(f"  Models are very close (diff = 0.0002)")
print(f"  SEVERITY correlation: {correlation:.4f}")

if correlation > 0.95:
    print(f"\n  ⚠ High correlation - ensemble may not improve much")
    print(f"  Expected: 0.1987 - 0.1995 (conservative)")
else:
    print(f"\n  ✓ Good diversity - ensemble should help")
    print(f"  Expected: 0.1995 - 0.2005 (optimistic)")

print(f"\nMost likely outcome:")
print(f"  Conservative:   0.1990")
print(f"  Expected:       0.1995")
print(f"  Optimistic:     0.2000")

print(f"\n{'='*80}")
print(f"FILE READY: {ensemble_file}")
print(f"{'='*80}")

# ============================================================================
# BONUS: Also create weighted ensemble favoring Top 42
# ============================================================================

print(f"\n{'='*80}")
print("BONUS: WEIGHTED ENSEMBLE (60% Top42, 40% Top40)")
print(f"{'='*80}")

ensemble_weighted = pd.DataFrame()
ensemble_weighted['trustii_id'] = top40['trustii_id']
ensemble_weighted['OUTCOME MACE'] = mace_42  # Always use Top 42 (best)
ensemble_weighted['OUTCOME SEVERITY'] = 0.4 * severity_40 + 0.6 * severity_42

weighted_file = 'cardihack_submission_Ensemble_Weighted_Top40_Top42.csv'
ensemble_weighted.to_csv(weighted_file, index=False)

print(f"\n[OK] Weighted ensemble saved: {weighted_file}")
print(f"  Weights: 40% Top40, 60% Top42")
print(f"  Rationale: Favor better performing model")

print(f"\n{'='*80}")
print("TWO ENSEMBLE FILES CREATED")
print(f"{'='*80}")
print(f"\n1. Simple average:  {ensemble_file}")
print(f"   Expected: ~0.1990-0.1995")
print(f"\n2. Weighted (60/40): {weighted_file}")
print(f"   Expected: ~0.1990-0.1998")
print(f"\nRecommendation: Try the simple average first")
print(f"{'='*80}")
