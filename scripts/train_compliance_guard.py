#!/usr/bin/env python
# scripts/train_compliance_guard.py (FINAL VERSION)

import os
import sys
import torch
import json
import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Unsloth imports
from unsloth import FastLanguageModel
from unsloth import is_bfloat16_supported

# Hugging Face imports
from transformers import TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset

# Utilities
import wandb
from tqdm.auto import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description='Train Compliance Guard LLM')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default="unsloth/llama-3-8b-bnb-4bit",
                       help='Base model to fine-tune')
    parser.add_argument('--max_seq_length', type=int, default=4096,
                       help='Maximum sequence length')
    
    # LoRA arguments
    parser.add_argument('--lora_r', type=int, default=16,
                       help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=32,
                       help='LoRA alpha')
    parser.add_argument('--lora_dropout', type=float, default=0,
                       help='LoRA dropout (use 0 for faster training)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=2,
                       help='Per device batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                       help='Gradient accumulation steps')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                       help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=3,
                       help='Number of training epochs')
    parser.add_argument('--warmup_steps', type=int, default=50,
                       help='Warmup steps')
    parser.add_argument('--logging_steps', type=int, default=10,
                       help='Logging steps')
    parser.add_argument('--eval_steps', type=int, default=200,
                       help='Evaluation steps')
    parser.add_argument('--save_steps', type=int, default=200,  # Changed to match eval_steps
                       help='Save steps (must be multiple of eval_steps)')
    
    # Data arguments
    parser.add_argument('--train_file', type=str, 
                       default='data/formatted/train_formatted.jsonl',
                       help='Training data file')
    parser.add_argument('--val_file', type=str,
                       default='data/formatted/validation_formatted.jsonl',
                       help='Validation data file')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, 
                       default='outputs/checkpoints',
                       help='Output directory')
    parser.add_argument('--run_name', type=str, 
                       default=f"compliance_guard_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                       help='Run name')
    
    # Misc
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='compliance_guard',
                       help='W&B project name')
    
    return parser.parse_args()

def load_model_and_tokenizer(args):
    """Load model and tokenizer with Unsloth"""
    
    print("🔄 Loading model and tokenizer...")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=True,  # Use 4-bit quantization
        device_map="auto",
    )
    
    print("✅ Model loaded successfully")
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, tokenizer

def add_lora_adapters(model, args):
    """Add LoRA adapters to the model"""
    
    print("🔄 Adding LoRA adapters...")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,  # Using 0 for faster training
        bias="none",
        use_gradient_checkpointing=True,
        random_state=42,
        max_seq_length=args.max_seq_length,
    )
    
    print("✅ LoRA adapters added")
    print(f"📊 Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    return model

def formatting_func(example):
    """Format the conversation for training"""
    conversations = example['conversations']
    
    # Build the prompt
    prompt = ""
    for msg in conversations:
        if msg['from'] == 'system':
            prompt += f"<<SYS>>\n{msg['value']}\n<</SYS>>\n\n"
        elif msg['from'] == 'human':
            prompt += f"[INST] {msg['value']} [/INST]"
        elif msg['from'] == 'gpt':
            prompt += f" {msg['value']}</s>"
    
    return {"text": prompt}

def load_datasets(args):
    """Load and prepare datasets"""
    
    print("📚 Loading datasets...")
    
    # Load training data
    train_dataset = load_dataset('json', data_files=args.train_file, split='train')
    
    # Load validation data if exists
    val_dataset = None
    if Path(args.val_file).exists():
        val_dataset = load_dataset('json', data_files=args.val_file, split='train')
    
    # Apply formatting
    train_dataset = train_dataset.map(formatting_func, remove_columns=train_dataset.column_names)
    if val_dataset:
        val_dataset = val_dataset.map(formatting_func, remove_columns=val_dataset.column_names)
    
    print(f"✅ Training examples: {len(train_dataset)}")
    if val_dataset:
        print(f"✅ Validation examples: {len(val_dataset)}")
    
    return train_dataset, val_dataset

def setup_training_args(args):
    """Setup training arguments - FIXED VERSION"""
    
    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if we have validation data
    has_validation = Path(args.val_file).exists()
    
    # Ensure save_steps is a multiple of eval_steps
    save_steps = args.save_steps
    eval_steps = args.eval_steps
    
    if save_steps % eval_steps != 0:
        print(f"⚠️  Adjusting save_steps from {save_steps} to {eval_steps} to be multiple of eval_steps")
        save_steps = eval_steps
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=args.logging_steps,
        eval_strategy="steps" if has_validation else "no",
        eval_steps=eval_steps if has_validation else None,
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True if has_validation else False,
        metric_for_best_model="eval_loss" if has_validation else None,
        greater_is_better=False,
        push_to_hub=False,
        report_to="wandb" if args.use_wandb else "none",
        run_name=args.run_name,
        gradient_checkpointing=True,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        dataloader_num_workers=4,
        group_by_length=True,
        ddp_find_unused_parameters=False if torch.cuda.device_count() > 1 else None,
    )
    
    return training_args

def train():
    """Main training function"""
    
    args = parse_args()
    
    print("\n" + "="*60)
    print("🚀 COMPLIANCE GUARD LLM - TRAINING")
    print("="*60)
    print(f"\n📋 Configuration:")
    for key, value in vars(args).items():
        print(f"  • {key}: {value}")
    
    # Initialize wandb if requested
    if args.use_wandb:
        wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args)
    
    # Add LoRA adapters
    model = add_lora_adapters(model, args)
    
    # Load datasets
    train_dataset, val_dataset = load_datasets(args)
    
    # Setup training arguments
    training_args = setup_training_args(args)
    
    # Initialize trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
    )
    
    # Start training
    print("\n🏋️  Starting training...")
    trainer.train()
    
    # Save final model
    print("\n💾 Saving final model...")
    final_output_dir = Path(args.output_dir) / args.run_name / "final_model"
    trainer.save_model(str(final_output_dir))
    
    # Also save LoRA adapters separately
    lora_output_dir = Path(args.output_dir) / args.run_name / "lora_adapter"
    model.save_pretrained(str(lora_output_dir))
    tokenizer.save_pretrained(str(lora_output_dir))
    
    # Save training config
    config_path = final_output_dir / "training_config.json"
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"✅ Full model saved to {final_output_dir}")
    print(f"✅ LoRA adapter saved to {lora_output_dir}")
    print("\n🎉 Training complete!")

if __name__ == "__main__":
    train()