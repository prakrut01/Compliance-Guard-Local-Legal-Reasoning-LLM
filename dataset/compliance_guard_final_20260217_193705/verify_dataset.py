# Quick verification script for Compliance Guard LLM dataset
import pandas as pd
from pathlib import Path

dataset_dir = Path('.')
print("📚 Loading Compliance Guard LLM dataset...")
print("=" * 50)

# Load all splits
train_df = pd.read_parquet(dataset_dir / 'train.parquet')
val_df = pd.read_parquet(dataset_dir / 'validation.parquet')
test_df = pd.read_parquet(dataset_dir / 'test.parquet')

print(f"✅ Training set: {len(train_df):,} examples")
print(f"✅ Validation set: {len(val_df):,} examples")
print(f"✅ Test set: {len(test_df):,} examples")

print("\n📊 Sample from training set:")
sample = train_df.sample(1).iloc[0]
print(f"\n  Source: {sample['source_dataset']}")
print(f"  Task: {sample.get('task_type', 'N/A')}")
print(f"  Difficulty: {sample.get('difficulty', 'N/A')}")
print(f"  Instruction: {sample['instruction'][:150]}...")
print(f"  Input: {sample['input'][:150]}...")
print(f"  Output: {sample['output'][:150]}...")

print("\n✅ Dataset verification complete!")
