"""
CardI-HACK - Ensemble of Top 40, 41, 42 (BEST 3 MODELS)
Combines predictions from the three best performing models
"""

import pandas as pd
import numpy as np

print("="*80)
print("CARDIHACK - ENSEMBLE: TOP 40 + TOP 41 + TOP 42 (BEST 3 MODELS)")
print("="*80)

# Load all three submissions
top40 = pd.read_csv('cardihack_submission_NoCalibration_Top40.csv')
top41 = pd.read_csv('cardihack_submission_NoCalibration_Top41.csv')
top42 = pd.read_csv('cardihack_submission_NoCalibration_Top42.csv')

print(f"\n[OK] Loaded submissions")
print(f"  Top 40: Test score = 0.1985")
print(f"  Top 41: Test score = 0.1993 (BEST)")
print(f"  Top 42: Test score = 0.1987")

# Verify same IDs
assert all(top40['trustii_id'] == top41['trustii_id']), "IDs don't match (40 vs 41)!"
assert all(top40['trustii_id'] == top42['trustii_id']), "IDs don't match (40 vs 42)!"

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
mace_41 = top41['OUTCOME MACE'].values
mace_42 = top42['OUTCOME MACE'].values

# Count agreements
all_agree = ((mace_40 == mace_41) & (mace_41 == mace_42)).sum()
two_agree = ((mace_40 == mace_41) | (mace_40 == mace_42) | (mace_41 == mace_42)).sum()
none_agree = len(mace_40) - two_agree

print(f"\nMACE predictions:")
print(f"  All 3 agree:       {all_agree:3d} ({all_agree/len(mace_40)*100:.1f}%)")
print(f"  At least 2 agree:  {two_agree:3d} ({two_agree/len(mace_40)*100:.1f}%)")
print(f"  All disagree:      {none_agree:3d} ({none_agree/len(mace_40)*100:.1f}%)")

# Voting strategy: majority vote, tie-breaker is Top 41 (best model)
mace_ensemble = np.zeros(len(mace_40), dtype=int)

for i in range(len(mace_40)):
    votes = [mace_40[i], mace_41[i], mace_42[i]]
    # Count votes for each class
    vote_counts = {0: votes.count(0), 1: votes.count(1), 2: votes.count(2)}
    max_votes = max(vote_counts.values())

    # Get classes with max votes
    winners = [k for k, v in vote_counts.items() if v == max_votes]

    if len(winners) == 1:
        # Clear winner
        mace_ensemble[i] = winners[0]
    else:
        # Tie: use Top 41 (best model)
        mace_ensemble[i] = mace_41[i]

ensemble['OUTCOME MACE'] = mace_ensemble

if all_agree == len(mace_40):
    print(f"\nStrategy: All models agree - using unanimous prediction")
else:
    print(f"\nStrategy: Majority voting (tie-breaker: Top 41)")

# ============================================================================
# SEVERITY ENSEMBLE (Probabilities)
# ============================================================================

print(f"\n{'='*80}")
print("SEVERITY ENSEMBLE STRATEGY")
print(f"{'='*80}")

# For SEVERITY, we have probabilities - can average them
severity_40 = top40['OUTCOME SEVERITY'].values
severity_41 = top41['OUTCOME SEVERITY'].values
severity_42 = top42['OUTCOME SEVERITY'].values

# Simple average (equal weights)
severity_simple = (severity_40 + severity_41 + severity_42) / 3.0

# Weighted average (favor Top 41 slightly)
severity_weighted = 0.30 * severity_40 + 0.40 * severity_41 + 0.30 * severity_42

print(f"\nSEVERITY probabilities:")
print(f"  Top 40 mean: {severity_40.mean():.4f} (std: {severity_40.std():.4f})")
print(f"  Top 41 mean: {severity_41.mean():.4f} (std: {severity_41.std():.4f})")
print(f"  Top 42 mean: {severity_42.mean():.4f} (std: {severity_42.std():.4f})")
print(f"\nEnsemble options:")
print(f"  Simple avg (1/3 each):   {severity_simple.mean():.4f} (std: {severity_simple.std():.4f})")
print(f"  Weighted (30/40/30):     {severity_weighted.mean():.4f} (std: {severity_weighted.std():.4f})")

# Correlations
corr_40_41 = np.corrcoef(severity_40, severity_41)[0, 1]
corr_40_42 = np.corrcoef(severity_40, severity_42)[0, 1]
corr_41_42 = np.corrcoef(severity_41, severity_42)[0, 1]

print(f"\nCorrelations:")
print(f"  Top 40 vs 41: {corr_40_41:.4f}")
print(f"  Top 40 vs 42: {corr_40_42:.4f}")
print(f"  Top 41 vs 42: {corr_41_42:.4f}")
print(f"  Average:      {(corr_40_41 + corr_40_42 + corr_41_42)/3:.4f}")

# Use weighted average to favor Top 41
ensemble['OUTCOME SEVERITY'] = severity_weighted

# ============================================================================
# SAVE ENSEMBLES
# ============================================================================

# Save weighted ensemble
ensemble_weighted_file = 'cardihack_submission_Ensemble_Top40_41_42_Weighted.csv'
ensemble.to_csv(ensemble_weighted_file, index=False)

print(f"\n{'='*80}")
print("ENSEMBLE COMPLETE")
print(f"{'='*80}")

print(f"\n[OK] Weighted ensemble saved: {ensemble_weighted_file}")
print(f"\nEnsemble details:")
print(f"  MACE:     Majority voting (tie-breaker: Top 41)")
print(f"  SEVERITY: Weighted average (30% Top40, 40% Top41, 30% Top42)")
print(f"  Shape:    {ensemble.shape}")

# Also create simple average version
ensemble_simple = ensemble.copy()
ensemble_simple['OUTCOME SEVERITY'] = severity_simple

ensemble_simple_file = 'cardihack_submission_Ensemble_Top40_41_42_Simple.csv'
ensemble_simple.to_csv(ensemble_simple_file, index=False)

print(f"\n[OK] Simple ensemble saved: {ensemble_simple_file}")
print(f"\nSimple ensemble details:")
print(f"  MACE:     Majority voting (tie-breaker: Top 41)")
print(f"  SEVERITY: Simple average (1/3 each)")
print(f"  Shape:    {ensemble_simple.shape}")

# Verify format
print(f"\n{'='*80}")
print("VERIFICATION")
print(f"{'='*80}")

for filename in [ensemble_weighted_file, ensemble_simple_file]:
    df = pd.read_csv(filename)
    print(f"\n{filename}:")
    print(f"  trustii_id range: {df['trustii_id'].min()} - {df['trustii_id'].max()}")
    print(f"  MACE unique values: {sorted(df['OUTCOME MACE'].unique())}")
    print(f"  SEVERITY range: {df['OUTCOME SEVERITY'].min():.4f} - {df['OUTCOME SEVERITY'].max():.4f}")
    print(f"  Any NaN: {df.isna().any().any()}")

print(f"\n{'='*80}")
print("EXPECTED PERFORMANCE")
print(f"{'='*80}")

print(f"\nBased on individual models:")
print(f"  Top 40: 0.1985")
print(f"  Top 41: 0.1993 (BEST)")
print(f"  Top 42: 0.1987")

avg_corr = (corr_40_41 + corr_40_42 + corr_41_42) / 3

if avg_corr > 0.95:
    print(f"\nAverage correlation: {avg_corr:.4f} (HIGH)")
    print(f"  Models are very similar - ensemble may not improve much")
    print(f"  Expected: 0.1995 - 0.2000")
elif avg_corr > 0.90:
    print(f"\nAverage correlation: {avg_corr:.4f} (MODERATE-HIGH)")
    print(f"  Models have some diversity - ensemble should help")
    print(f"  Expected: 0.1995 - 0.2005")
else:
    print(f"\nAverage correlation: {avg_corr:.4f} (MODERATE)")
    print(f"  Good diversity - ensemble likely to improve significantly")
    print(f"  Expected: 0.2000 - 0.2010")

print(f"\nMost likely outcomes:")
print(f"  Weighted ensemble:")
print(f"    Conservative:   0.1995")
print(f"    Expected:       0.2000")
print(f"    Optimistic:     0.2005")
print(f"\n  Simple ensemble:")
print(f"    Conservative:   0.1993")
print(f"    Expected:       0.1998")
print(f"    Optimistic:     0.2003")

print(f"\n{'='*80}")
print("TWO ENSEMBLE FILES CREATED")
print(f"{'='*80}")
print(f"\n1. Weighted (recommended): {ensemble_weighted_file}")
print(f"   Weights: 30% Top40, 40% Top41, 30% Top42")
print(f"   Expected: ~0.2000")
print(f"\n2. Simple average:         {ensemble_simple_file}")
print(f"   Weights: Equal (1/3 each)")
print(f"   Expected: ~0.1998")
print(f"\nRecommendation: Try the weighted ensemble first")
print(f"{'='*80}")
