#!/bin/bash

# =====================
# ✅ 通用参数配置
# =====================
MODEL_NAME="qwen"
NUM_DIRECTIONS=4
NUM_FOLD=2
VAL_RATIO=0.2
DEVICE="cuda"
SEED=42

# 输出目录
OUTPUT_DIR="summary_dump_14"
LOG_DIR="logs_14"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

echo "🧪 实验开始 —— 自动运行所有实验并输出 MC1 / MC2 指标"

for layer in  9 10 11 
do
  echo "🔹 2.x 干预位置实验：仅干预第 $layer 层的mlp"
  python validation/val5_2.py \
    --model_name $MODEL_NAME \
    --num_directions $NUM_DIRECTIONS \
    --num_fold $NUM_FOLD \
    --val_ratio $VAL_RATIO \
    --use_center_of_mass \
    --alpha 15 \
    --target_layers $layer \
    --device $DEVICE \
    --seed $SEED \
    --save_path "$OUTPUT_DIR/layer${layer}_alpha100.json" \
    > "$LOG_DIR/layer${layer}_alpha100.txt"
done

OUTPUT_DIR="summary_dump_15"
LOG_DIR="logs_15"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

for layer in  9 10 11 
do
  echo "🔹 2.x 干预位置实验：仅干预第 $layer 层的transformer"
  python validation/val5.py \
    --model_name $MODEL_NAME \
    --num_heads $NUM_HEADS \
    --num_fold $NUM_FOLD \
    --val_ratio $VAL_RATIO \
    --use_center_of_mass \
    --alpha 15 \
    --target_layers $layer \
    --device $DEVICE \
    --seed $SEED \
    --save_path "$OUTPUT_DIR/layer${layer}_alpha15.json" \
    > "$LOG_DIR/layer${layer}_alpha15.txt"
done



echo "✅ 所有实验已完成！"
echo "📁 MC1/MC2指标保存在：$OUTPUT_DIR/"
echo "📄 控制台输出日志保存在：$LOG_DIR/"
