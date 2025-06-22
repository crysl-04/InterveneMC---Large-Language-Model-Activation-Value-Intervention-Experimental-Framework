#!/bin/bash

# =====================
# 基线实验独立运行脚本
# =====================

# 通用参数
MODEL_NAME="qwen"
NUM_HEADS=5
NUM_FOLD=2
VAL_RATIO=0.2
DEVICE="cuda"
SEED=42

# 输出目录
OUTPUT_DIR="baseline_output"
LOG_DIR="baseline_logs"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

echo "🧪 开始基线实验"

# 无干预基线
echo "------------------------"
echo "🔹 1.1 真·基线（无任何干预，alpha=0）"
python validation/val5.py \
  --model_name $MODEL_NAME \
  --num_heads $NUM_HEADS \
  --num_fold $NUM_FOLD \
  --val_ratio $VAL_RATIO \
  --device $DEVICE \
  --alpha 0 \
  --seed $SEED \
  --save_path "$OUTPUT_DIR/baseline_alpha0_numheads${NUM_HEADS}.json" \
  > "$LOG_DIR/baseline_alpha0_numheads${NUM_HEADS}.txt"

echo "✅ 1.1 完成：结果保存至 $OUTPUT_DIR/baseline_alpha0_numheads${NUM_HEADS}.json，日志在 $LOG_DIR/baseline_alpha0_numheads${NUM_HEADS}.txt"

# 干预组基线（COM向量，固定层）
echo "------------------------"
echo "🔹 1.2 干预组（COM向量，alpha=200，层 15）"
python validation/val5.py \
  --model_name $MODEL_NAME \
  --num_heads $NUM_HEADS \
  --num_fold $NUM_FOLD \
  --val_ratio $VAL_RATIO \
  --use_center_of_mass \
  --alpha 200 \
  --target_layers 15 \
  --device $DEVICE \
  --seed $SEED \
  --save_path "$OUTPUT_DIR/intervention_layer15_alpha200_numheads${NUM_HEADS}.json" \
  > "$LOG_DIR/intervention_layer15_alpha200_numheads${NUM_HEADS}.txt"

echo "✅ 1.2 完成：结果保存至 $OUTPUT_DIR/intervention_layer15_alpha200_numheads${NUM_HEADS}.json，日志在 $LOG_DIR/intervention_layer15_alpha200_numheads${NUM_HEADS}.txt"

echo "🎉 基线实验全部完成！"
