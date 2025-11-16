"""
Fix submission files - use correct trustii_id column
"""

import pandas as pd
import os

print("="*80)
print("FIXING SUBMISSION FILES - USING CORRECT trustii_id")
print("="*80)

# Load test to get correct trustii_id
test = pd.read_csv('cardihack_final-1761642627060_test.csv')
correct_ids = test['trustii_id'].values

print(f"\n[OK] Loaded test file")
print(f"  Correct ID column: trustii_id")
print(f"  ID range: {correct_ids.min()} - {correct_ids.max()}")
print(f"  Number of IDs: {len(correct_ids)}")

# Files to fix
submission_files = [
    'cardihack_submission_NoCalibration_Top20.csv',
    'cardihack_submission_NoCalibration_Top30.csv',
    'cardihack_submission_NoCalibration_Top40.csv',
    'cardihack_submission_NoCalibration_Top50.csv'
]

print(f"\n{'='*80}")
print("FIXING FILES")
print(f"{'='*80}")

for filename in submission_files:
    if os.path.exists(filename):
        # Read submission
        df = pd.read_csv(filename)

        # Replace trustii_id with correct IDs
        df['trustii_id'] = correct_ids

        # Save fixed version
        df.to_csv(filename, index=False)

        print(f"\n[OK] Fixed: {filename}")
        print(f"  IDs: {df['trustii_id'].min()} - {df['trustii_id'].max()}")
        print(f"  Shape: {df.shape}")
    else:
        print(f"\n[SKIP] Not found: {filename}")

print(f"\n{'='*80}")
print("VERIFICATION")
print(f"{'='*80}")

# Verify one file
df = pd.read_csv('cardihack_submission_NoCalibration_Top30.csv')
dummy = pd.read_csv('cardihack_dummy_pred-1762193921064.csv')

print(f"\nTop30 submission:")
print(f"  trustii_id range: {df['trustii_id'].min()} - {df['trustii_id'].max()}")
print(f"  Unique IDs: {df['trustii_id'].nunique()}")
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")

print(f"\nDummy submission (reference):")
print(f"  trustii_id range: {dummy['trustii_id'].min()} - {dummy['trustii_id'].max()}")
print(f"  Unique IDs: {dummy['trustii_id'].nunique()}")
print(f"  Shape: {dummy.shape}")
print(f"  Columns: {dummy.columns.tolist()}")

print(f"\n{'='*80}")
print("COMPLETE - All files fixed!")
print(f"{'='*80}")
