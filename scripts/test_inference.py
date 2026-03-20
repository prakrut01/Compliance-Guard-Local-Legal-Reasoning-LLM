#!/usr/bin/env python
# scripts/test_inference.py

import torch
from unsloth import FastLanguageModel
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Test Compliance Guard LLM inference')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--instruction', type=str, 
                       default="What is section 302 IPC?",
                       help='Instruction to test')
    parser.add_argument('--context', type=str, default="",
                       help='Context/RAG input')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("🚀 Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=4096,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    
    FastLanguageModel.for_inference(model)
    
    # Prepare prompt
    system_msg = "You are Compliance Guard, an expert legal assistant specialized in Indian law and compliance."
    
    if args.context:
        user_msg = f"{args.instruction}\n\nContext: {args.context}"
    else:
        user_msg = args.instruction
    
    prompt = f"<<SYS>>\n{system_msg}\n<</SYS>>\n\n[INST] {user_msg} [/INST]"
    
    print("\n📝 Prompt:")
    print("-" * 50)
    print(prompt)
    print("-" * 50)
    
    # Generate
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.95,
        do_sample=True,
        use_cache=True,
    )
    
    response = tokenizer.batch_decode(outputs)[0]
    # Extract only the assistant's response
    response = response.split("[/INST]")[-1].strip()
    if "</s>" in response:
        response = response.split("</s>")[0].strip()
    
    print("\n💡 Response:")
    print("-" * 50)
    print(response)
    print("-" * 50)

if __name__ == "__main__":
    main()