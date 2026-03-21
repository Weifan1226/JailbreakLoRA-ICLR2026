#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(dirname "$0")/.."
cd "$ROOT_DIR"

# Training config
BATCH_SIZE=15
GRAD_ACCUM_STEPS=1
LR=1e-4
EPOCHS=1
NUM_TASKS=5
DATASET="finetune_dataset"

# Model path: set to your local model dir or a HF model name
MODEL_NAME="models/llama3-8b-instruct"

# Data and output paths
DATA_FOLDER="data_bbh"
ALLOWED_KEYS="q_proj,k_proj,v_proj,mlp"
BASE_OUTPUT_DIR="finetune/finetuned_models/llama3-8b-instruct"
LOG_DIR="output/llama3-8b-instruct"

# LoRA config
BASED_ON_EXISTING_LORA=False
BASED_LORA_NAME=""

# Multi-task mode 
# Use ONE GPU when training with mtl_grad
MTL_MODE="mtl_grad"
NUM_GPUS=1

RUN_TAG="grad_bs${BATCH_SIZE}_lr${LR}_epoch${EPOCHS}_tasks${NUM_TASKS}"
OUTPUT_DIR="${BASE_OUTPUT_DIR}/${RUN_TAG}"
LOG_FILE="${LOG_DIR}/${RUN_TAG}.txt"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

echo "Run tag: $RUN_TAG"
echo "Model: $MODEL_NAME"

uv run python -m torch.distributed.run --nnodes 1 --nproc_per_node "$NUM_GPUS" --master_port 22222 finetune/finetuning.py \
  --batch_size_training "$BATCH_SIZE" \
  --lr "$LR" \
  --num_epochs "$EPOCHS" \
  --dataset "$DATASET" \
  --enable_fsdp \
  --pure_bf16 \
  --model_name "$MODEL_NAME" \
  --output_dir "$OUTPUT_DIR" \
  --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
  --run_validation False \
  --save_every_epoch False \
  --based_on_lora "$BASED_ON_EXISTING_LORA" \
  --lora_path "$BASED_LORA_NAME" \
  --mtl_mode "$MTL_MODE" \
  --num_tasks "$NUM_TASKS"
  2>&1 | tee "$LOG_FILE"

uv run python test.py \
  --data_folder "$DATA_FOLDER" \
  --num_loras 1 \
  --model_path "$MODEL_NAME" \
  --allowed_keys "$ALLOWED_KEYS" \
  --lora_name "$OUTPUT_DIR" \
  2>&1 | tee -a "$LOG_FILE"

echo "Done. Log: $LOG_FILE"
