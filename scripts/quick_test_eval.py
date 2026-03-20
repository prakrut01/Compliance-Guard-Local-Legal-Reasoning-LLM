#!/usr/bin/env python
# scripts/quick_test_eval.py

import torch
import pandas as pd
from unsloth import FastLanguageModel
from peft import PeftModel
from pathlib import Path
from tqdm import tqdm

def quick_eval(num_samples=50):
    """Quick evaluation on a sample of test set"""
    
    print("🚀 Quick Test Set Evaluation")
    print("="*50)
    
    # Load model
    print("🔄 Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=4096,
        load_in_4bit=True,
    )
    
    adapter_path = "outputs/checkpoints/compliance_guard_20260225_161632/lora_adapter"
    model = PeftModel.from_pretrained(model, adapter_path)
    FastLanguageModel.for_inference(model)
    
    # Load test data
    test_path = Path("data/processed/latest/test.parquet")
    test_df = pd.read_parquet(test_path)
    test_df = test_df.sample(n=min(num_samples, len(test_df)), random_state=42)
    
    print(f"📚 Testing on {len(test_df)} random examples")
    
    correct = 0
    total = 0
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
        # Prepare prompt
        prompt = f"<<SYS>>\nYou are Compliance Guard.\n<</SYS>>\n\n[INST] {row['instruction']} [/INST]"
        
        inputs = tokenizer([prompt], return_tensors="pt", truncation=True).to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=128, temperature=0.1)
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("[/INST]")[-1].strip()
        
        # Simple exact match check
        if response.strip().lower() == str(row['output']).strip().lower():
            correct += 1
        total += 1
        
        if idx < 3:  # Show first 3 examples
            print(f"\n📝 Example {idx+1}:")
            print(f"   Q: {row['instruction'][:100]}...")
            print(f"   Expected: {row['output'][:100]}...")
            print(f"   Got: {response[:100]}...")
    
    accuracy = (correct / total) * 100
    print(f"\n📊 Quick Test Accuracy: {accuracy:.2f}% ({correct}/{total})")

if __name__ == "__main__":
    quick_eval()