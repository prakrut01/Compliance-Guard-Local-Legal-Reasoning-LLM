#!/usr/bin/env python
# scripts/format_dataset.py

import pandas as pd
from datasets import Dataset
import argparse
from pathlib import Path
import json

def format_for_training(df, source_name=""):
    """
    Format the dataset for Unsloth training with chat template
    """
    formatted_data = []
    
    for idx, row in df.iterrows():
        # Create the conversation in chat format
        # System message sets the context
        system_msg = "You are Compliance Guard, an expert legal assistant specialized in Indian law and compliance. Provide accurate, well-reasoned responses based on legal principles and retrieved context."
        
        # User message combines instruction and input (RAG context)
        if pd.notna(row['input']) and row['input'] and len(str(row['input'])) > 10:
            user_msg = f"{row['instruction']}\n\nContext: {row['input']}"
        else:
            user_msg = row['instruction']
        
        # Assistant response
        assistant_msg = row['output']
        
        # Format in chat template
        conversation = {
            "conversations": [
                {"from": "system", "value": system_msg},
                {"from": "human", "value": user_msg},
                {"from": "gpt", "value": assistant_msg}
            ]
        }
        
        # Add metadata
        conversation["metadata"] = {
            "source": row.get('source_dataset', source_name),
            "task_type": row.get('task_type', 'unknown'),
            "difficulty": row.get('difficulty', 'medium'),
            "cot_score": float(row.get('cot_score', 0))
        }
        
        formatted_data.append(conversation)
    
    return formatted_data

def main():
    parser = argparse.ArgumentParser(description='Format dataset for Unsloth training')
    parser.add_argument('--input_dir', type=str, default='data/processed/latest')
    parser.add_argument('--output_dir', type=str, default='data/formatted')
    parser.add_argument('--split', type=str, choices=['train', 'validation', 'test'], default='train')
    
    args = parser.parse_args()
    
    input_path = Path(args.input_dir) / f"{args.split}.parquet"
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"📚 Loading {args.split} dataset from {input_path}")
    df = pd.read_parquet(input_path)
    print(f"✅ Loaded {len(df)} examples")
    
    print("🔄 Formatting for training...")
    formatted = format_for_training(df)
    
    # Save as JSONL (standard for conversational datasets)
    output_file = output_path / f"{args.split}_formatted.jsonl"
    with open(output_file, 'w') as f:
        for item in formatted:
            f.write(json.dumps(item) + '\n')
    
    print(f"✅ Saved formatted dataset to {output_file}")
    
    # Show sample
    print("\n📝 Sample formatted conversation:")
    print(json.dumps(formatted[0], indent=2)[:500] + "...")

if __name__ == "__main__":
    main()