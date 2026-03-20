#!/usr/bin/env python
# scripts/test_model.py

import torch
from unsloth import FastLanguageModel
from pathlib import Path

def test_model():
    print("🚀 Testing Compliance Guard LLM...")
    
    # Load the fine-tuned model
    model_path = "outputs/checkpoints/compliance_guard_20260225_161632/final_model"
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=4096,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    
    FastLanguageModel.for_inference(model)
    
    # Test cases
    test_cases = [
        {
            "instruction": "What is Section 302 IPC?",
            "context": ""
        },
        {
            "instruction": "Analyze this contract clause",
            "context": "The Supplier shall not be liable for any indirect or consequential damages."
        }
    ]
    
    for test in test_cases:
        print(f"\n📝 Test: {test['instruction']}")
        if test['context']:
            print(f"Context: {test['context']}")
        
        # Format prompt
        system_msg = "You are Compliance Guard, an expert legal assistant specialized in Indian law and compliance."
        user_msg = f"{test['instruction']}\n\nContext: {test['context']}" if test['context'] else test['instruction']
        
        prompt = f"<<SYS>>\n{system_msg}\n<</SYS>>\n\n[INST] {user_msg} [/INST]"
        
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.95,
        )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response.split("[/INST]")[-1].strip()
        
        print(f"💡 Response: {response[:200]}...")

if __name__ == "__main__":
    test_model()