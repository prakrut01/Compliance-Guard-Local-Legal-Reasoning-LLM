#!/bin/bash
# scripts/launch_training.sh

# Source environment
source config/env_cu126.sh

# Activate conda
source $(conda info --base)/etc/profile.d/conda.sh
conda activate compliance_guard

# Set CUDA visible devices (use all available GPUs)
export CUDA_VISIBLE_DEVICES=0

# Set PyTorch memory allocation
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Create directories
mkdir -p logs data/formatted outputs

# Format datasets first
echo "📝 Formatting datasets..."
python scripts/format_dataset.py --split train
python scripts/format_dataset.py --split validation

# Start training
echo "🚀 Starting training..."
python scripts/train_compliance_guard.py \
    --model_name "unsloth/llama-3-8b-bnb-4bit" \
    --batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --num_epochs 3 \
    --max_seq_length 4096 \
    --lora_r 16 \
    --lora_alpha 32 \
    --use_wandb \
    --wandb_project "compliance_guard" \
    2>&1 | tee logs/training_$(date +%Y%m%d_%H%M%S).log

echo "✅ Training script completed!"