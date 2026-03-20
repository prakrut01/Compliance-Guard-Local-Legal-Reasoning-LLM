# Compliance Guard LLM - Final Dataset

## Dataset Overview
- **Total Examples**: 8,848
- **Training Set**: 7,078 (80%)
- **Validation Set**: 885 (10%)
- **Test Set**: 885 (10%)

## Source Distribution
- **legalbench**: 3848 (43.5%)
- **aalap**: 3000 (33.9%)
- **indian_legal**: 2000 (22.6%)

## File Formats
The dataset is provided in multiple formats:
- `*.parquet` - Efficient columnar storage (recommended for training)
- `*.jsonl` - JSON Lines format (good for streaming)
- `*.csv` - Comma-separated values (easy to inspect)

## Split Files
- `train.parquet` / `train.jsonl` / `train.csv` - Training set (80%)
- `validation.parquet` / `validation.jsonl` / `validation.csv` - Validation set (10%)
- `test.parquet` / `test.jsonl` / `test.csv` - Test set (10%)

## Columns
- `instruction`
- `input`
- `output`
- `source_dataset`
- `task_type`
- `difficulty`
- `cot_score`
- `quality_score`
- `id`
- `cot_category`

## Quality Metrics
- **Average CoT Score**: 3.33
- **CoT Examples (score ≥5)**: 3393 (38.3%)
- **Average Output Length**: 1634 chars

## Created
20260217_193705

## Usage Example
```python
import pandas as pd

# Load splits
train_df = pd.read_parquet('train.parquet')
val_df = pd.read_parquet('validation.parquet')
test_df = pd.read_parquet('test.parquet')

print(f"Training examples: {len(train_df)}")
print(f"Validation examples: {len(val_df)}")
print(f"Test examples: {len(test_df)}")
```