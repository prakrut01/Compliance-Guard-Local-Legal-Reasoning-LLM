#!/usr/bin/env python
# scripts/quick_test_eval_fixed.py

import torch
import pandas as pd
import numpy as np
from unsloth import FastLanguageModel
from peft import PeftModel
from pathlib import Path
from tqdm import tqdm
import difflib
import re
import warnings
warnings.filterwarnings('ignore')

def normalize_text(text):
    """Normalize text for comparison"""
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # Remove extra whitespace
    text = ' '.join(text.split())
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    return text

def compute_similarity(text1, text2):
    """Compute similarity between two texts"""
    text1 = normalize_text(text1)
    text2 = normalize_text(text2)
    
    if not text1 or not text2:
        return 0.0
    
    # Use difflib for sequence matching
    similarity = difflib.SequenceMatcher(None, text1, text2).ratio()
    return similarity * 100

def check_key_terms(response, reference):
    """Check if key legal terms are present"""
    response_lower = response.lower()
    reference_lower = reference.lower()
    
    # Extract potential key terms
    key_terms = []
    
    # Find section references
    sections = re.findall(r'section\s+\d+[a-z]?', reference_lower)
    key_terms.extend(sections)
    
    # Find article references
    articles = re.findall(r'article\s+\d+[a-z]?', reference_lower)
    key_terms.extend(articles)
    
    # Find case names
    cases = re.findall(r'v\.\s+\w+', reference_lower)
    key_terms.extend(cases)
    
    # Find IPC/CrPC references
    ipc_refs = re.findall(r'ipc\s+\d+', reference_lower)
    key_terms.extend(ipc_refs)
    
    # If no specific terms found, use important words
    if not key_terms:
        words = reference_lower.split()
        key_terms = [w for w in words if len(w) > 5][:5]  # Top 5 longer words
    
    if not key_terms:
        return 50.0  # Default if no terms
    
    terms_found = 0
    for term in key_terms:
        if term in response_lower:
            terms_found += 1
    
    return (terms_found / len(key_terms)) * 100

def truncate_text(text, tokenizer, max_length=2048):
    """Truncate text to max_length tokens"""
    tokens = tokenizer.encode(text, truncation=True, max_length=max_length)
    return tokenizer.decode(tokens, skip_special_tokens=True)

def quick_eval_fixed(num_samples=50, max_input_length=2048, max_new_tokens=256):
    """Fixed evaluation with proper truncation"""
    
    print("🚀 Fixed Quick Test Set Evaluation")
    print("="*70)
    print(f"📏 Max input length: {max_input_length} tokens")
    print(f"📏 Max new tokens: {max_new_tokens}")
    print(f"📊 Total sequence length: {max_input_length + max_new_tokens}")
    print("="*70)
    
    # Load model with increased max_seq_length
    print("🔄 Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-bnb-4bit",
        max_seq_length=max_input_length + max_new_tokens,  # Total sequence length
        load_in_4bit=True,
        device_map="auto",
    )
    
    adapter_path = "outputs/checkpoints/compliance_guard_20260225_161632/lora_adapter"
    model = PeftModel.from_pretrained(model, adapter_path)
    FastLanguageModel.for_inference(model)
    
    # Load test data
    test_path = Path("data/processed/latest/test.parquet")
    test_df = pd.read_parquet(test_path)
    test_df = test_df.sample(n=min(num_samples, len(test_df)), random_state=42)
    
    print(f"📚 Testing on {len(test_df)} random examples")
    
    results = []
    
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Evaluating"):
        try:
            # Prepare prompt
            system_msg = "You are Compliance Guard, an expert legal assistant specialized in Indian law and compliance."
            
            if pd.notna(row['input']) and row['input'] and len(str(row['input'])) > 10:
                user_msg = f"{row['instruction']}\n\nContext: {row['input']}"
            else:
                user_msg = row['instruction']
            
            prompt = f"<<SYS>>\n{system_msg}\n<</SYS>>\n\n[INST] {user_msg} [/INST]"
            
            # Truncate if necessary
            tokens = tokenizer.encode(prompt)
            if len(tokens) > max_input_length:
                print(f"\n⚠️ Truncating example {idx} from {len(tokens)} to {max_input_length} tokens")
                prompt = truncate_text(prompt, tokenizer, max_input_length)
            
            inputs = tokenizer([prompt], return_tensors="pt", truncation=True, 
                              max_length=max_input_length).to("cuda")
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.1,
                    top_p=0.95,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response.split("[/INST]")[-1].strip()
            if "</s>" in response:
                response = response.split("</s>")[0].strip()
            
            # Calculate metrics
            reference = str(row['output'])
            
            # Skip if reference is empty
            if not reference.strip():
                continue
            
            # 1. Similarity score
            similarity = compute_similarity(response, reference)
            
            # 2. Key terms coverage
            term_coverage = check_key_terms(response, reference)
            
            # 3. Length ratio
            ref_len = len(reference.split())
            resp_len = len(response.split())
            if ref_len > 0:
                length_ratio = min(resp_len / ref_len, 2.0) * 50
            else:
                length_ratio = 50.0
            
            # 4. Combined score
            combined_score = (similarity * 0.4 + term_coverage * 0.4 + length_ratio * 0.2)
            
            results.append({
                'similarity': similarity,
                'term_coverage': term_coverage,
                'length_ratio': length_ratio,
                'combined_score': combined_score,
                'response': response[:500] + '...' if len(response) > 500 else response,
                'reference': reference[:500] + '...' if len(reference) > 500 else reference,
                'instruction': row['instruction'][:200] + '...' if len(row['instruction']) > 200 else row['instruction'],
                'source': row.get('source_dataset', 'unknown'),
                'task': row.get('task_type', 'unknown'),
            })
            
            # Show first 3 examples
            if idx < 3:
                print(f"\n📝 Example {idx+1}:")
                print(f"   Source: {row.get('source_dataset', 'unknown')}")
                print(f"   Task: {row.get('task_type', 'unknown')}")
                print(f"   Similarity: {similarity:.1f}%")
                print(f"   Term Coverage: {term_coverage:.1f}%")
                print(f"   Combined Score: {combined_score:.1f}%")
                print(f"\n   Expected: {reference[:200]}...")
                print(f"\n   Got: {response[:200]}...")
                print("-" * 60)
                
        except Exception as e:
            print(f"\n❌ Error on example {idx}: {e}")
            continue
    
    if not results:
        print("❌ No results generated!")
        return
    
    # Calculate aggregate metrics
    avg_similarity = np.mean([r['similarity'] for r in results])
    avg_term_coverage = np.mean([r['term_coverage'] for r in results])
    avg_combined = np.mean([r['combined_score'] for r in results])
    
    # Count good responses (combined score > 70%)
    good_responses = sum(1 for r in results if r['combined_score'] > 70)
    
    print("\n" + "="*70)
    print("📊 EVALUATION RESULTS")
    print("="*70)
    print(f"\n📈 Aggregate Metrics (on {len(results)} examples):")
    print(f"  • Average Similarity: {avg_similarity:.1f}%")
    print(f"  • Average Key Term Coverage: {avg_term_coverage:.1f}%")
    print(f"  • Average Combined Score: {avg_combined:.1f}%")
    print(f"  • Good Responses (score >70%): {good_responses}/{len(results)} ({good_responses/len(results)*100:.1f}%)")
    
    # Breakdown by source
    print(f"\n📊 Breakdown by Source:")
    sources = {}
    for r in results:
        src = r['source']
        if src not in sources:
            sources[src] = []
        sources[src].append(r['combined_score'])
    
    for src, scores in sources.items():
        avg = np.mean(scores)
        print(f"  • {src}: {avg:.1f}% ({len(scores)} examples)")
    
    # Breakdown by task (top 5)
    print(f"\n📊 Breakdown by Task (top 5):")
    tasks = {}
    for r in results:
        task = r['task']
        if task not in tasks:
            tasks[task] = []
        tasks[task].append(r['combined_score'])
    
    sorted_tasks = sorted(tasks.items(), key=lambda x: len(x[1]), reverse=True)[:5]
    for task, scores in sorted_tasks:
        avg = np.mean(scores)
        print(f"  • {task[:30]:30}: {avg:.1f}% ({len(scores)} examples)")
    
    # Save results
    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    
    output_path = output_dir / "quick_test_results_fixed.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"\n✅ Detailed results saved to {output_path}")
    
    # Save summary
    summary = {
        'num_examples': len(results),
        'avg_similarity': avg_similarity,
        'avg_term_coverage': avg_term_coverage,
        'avg_combined_score': avg_combined,
        'good_responses_percentage': (good_responses/len(results))*100,
        'by_source': {src: np.mean(scores) for src, scores in sources.items()},
    }
    
    import json
    summary_path = output_dir / "quick_test_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✅ Summary saved to {summary_path}")

if __name__ == "__main__":
    # You can adjust these parameters
    quick_eval_fixed(
        num_samples=50,           # Number of test examples
        max_input_length=2048,    # Max input tokens
        max_new_tokens=256,       # Max generation tokens
    )