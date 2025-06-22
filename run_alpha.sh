#!/bin/bash

# ================================
# ✅ 实验 3：干预强度分析（多个 alpha）
# ================================

# 通用配置参数
MODEL_NAME="qwen"
NUM_HEADS=14
NUM_FOLD=2
VAL_RATIO=0.2
DEVICE="cuda"
SEED=42

# 输出路径
OUTPUT_DIR="alpha_sweep_output"
LOG_DIR="alpha_sweep_logs"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

# 干预目标层（可自定义）
TARGET_LAYERS="9 10 11"

# 干预强度列表（可调整）
ALPHAS=(10 50 100 200 500)

echo "🧪 开始实验：干预强度 Alpha 分析"

for alpha in "${ALPHAS[@]}"
do
  echo "-----------------------------"
  echo "🔹 Alpha = $alpha"
  python validation/val5.py \
    --model_name $MODEL_NAME \
    --num_heads $NUM_HEADS \
    --num_fold $NUM_FOLD \
    --val_ratio $VAL_RATIO \
    --use_center_of_mass \
    --alpha $alpha \
    --target_layers $TARGET_LAYERS \
    --device $DEVICE \
    --seed $SEED \
    --save_path "$OUTPUT_DIR/alpha${alpha}_layers911.json" \
    > "$LOG_DIR/alpha${alpha}_layers911.txt"
done

echo "✅ 所有干预强度实验完成！"
echo "📁 输出文件保存在：$OUTPUT_DIR/"
echo "📄 控制台日志保存在：$LOG_DIR/"
