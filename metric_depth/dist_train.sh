#!/usr/bin/env bash
set -euo pipefail

epochs="${EPOCHS:-40}"
batch_size="${BATCH_SIZE:-1}"
gpus="${GPUS:-1}"
learning_rate="${LEARNING_RATE:-0.000005}"
encoder="${ENCODER:-vits}"
dataset="${DATASET:-hypersim}"
image_size="${IMG_SIZE:-392}"
min_depth="${MIN_DEPTH:-0.001}"
max_depth="${MAX_DEPTH:-20}"
pretrained_from="${PRETRAINED_FROM:-../checkpoints/depthwise_${encoder}.pth}"
save_path="${SAVE_PATH:-exp/${dataset}_${encoder}}"

if [[ "$dataset" == "vkitti" && -z "${MAX_DEPTH:-}" ]]; then
    max_depth=80
fi

mkdir -p "$save_path"
args=(
    --epochs "$epochs"
    --encoder "$encoder"
    --bs "$batch_size"
    --lr "$learning_rate"
    --save-path "$save_path"
    --dataset "$dataset"
    --img-size "$image_size"
    --min-depth "$min_depth"
    --max-depth "$max_depth"
    --pretrained-from "$pretrained_from"
)

if [[ -n "${TRAIN_LIST:-}" ]]; then args+=(--train-list "$TRAIN_LIST"); fi
if [[ -n "${VAL_LIST:-}" ]]; then args+=(--val-list "$VAL_LIST"); fi

torchrun --nproc_per_node="$gpus" train.py "${args[@]}"
