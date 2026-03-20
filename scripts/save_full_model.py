#!/usr/bin/env python
# scripts/save_full_model.py

import torch
from unsloth import FastLanguageModel
from pathlib import Path
import shutil

def save_full_model():
    """Save the full merged model (base + LoRA)"""
    
    run_name = "compliance_guard_20260225_161632"
    base_path = Path(f"outputs/checkpoints/{run_name}")
    
    print("🔄 Loading model with LoRA adapter...")
    
    # Load the base model
    """model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=4096,
        dtype=torch.float16,
        load_in_4bit=True,
    )"""
    
    # Load your trained adapter
    from peft import PeftModel
    adapter_path = base_path / "lora_adapter"
    """model = PeftModel.from_pretrained(model, str(adapter_path))
    
    print("✅ Adapter loaded successfully")
    
    # Merge and save the full model
    print("🔄 Merging LoRA weights with base model...")
    merged_model = model.merge_and_unload()
    
    # Save the full merged model
    full_model_path = base_path / "full_model_merged"
    full_model_path.mkdir(exist_ok=True)
    
    print(f"💾 Saving full merged model to {full_model_path}...")
    merged_model.save_pretrained(str(full_model_path), safe_serialization=True)
    tokenizer.save_pretrained(str(full_model_path))"""
    
    # Also save in 8-bit for faster inference (optional)
    print("🔄 Creating 8-bit version for faster inference...")
    model_8bit, tokenizer_8bit = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=4096,
        dtype=torch.float16,
        load_in_4bit=False,  
        load_in_8bit=True,  # 8-bit quantization
    )
    model_8bit = PeftModel.from_pretrained(model_8bit, str(adapter_path))
    merged_8bit = model_8bit.merge_and_unload()
    
    eightbit_path = base_path / "full_model_8bit"
    eightbit_path.mkdir(exist_ok=True)
    merged_8bit.save_pretrained(str(eightbit_path), safe_serialization=True)
    tokenizer_8bit.save_pretrained(str(eightbit_path))
    
    # Check sizes
    print(f"\n📊 Model Sizes:")
    
    adapter_size = sum(f.stat().st_size for f in adapter_path.glob('**/*') if f.is_file()) / (1024**2)
    #merged_size = sum(f.stat().st_size for f in full_model_path.glob('**/*') if f.is_file()) / (1024**2)
    eightbit_size = sum(f.stat().st_size for f in eightbit_path.glob('**/*') if f.is_file()) / (1024**2)
    
    print(f"  • LoRA adapter: {adapter_size:.0f} MB")
    #print(f"  • Full merged model (4-bit): {merged_size:.0f} MB")
    print(f"  • Full merged model (8-bit): {eightbit_size:.0f} MB")
    
    print(f"\n✅ Full models saved:")
    #print(f"  • 4-bit: {full_model_path}")
    print(f"  • 8-bit: {eightbit_path}")

if __name__ == "__main__":
    save_full_model()