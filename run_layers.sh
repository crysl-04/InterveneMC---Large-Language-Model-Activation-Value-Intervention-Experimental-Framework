#!/bin/bash

# ===========================
# 干预不同层实验独立运行脚本
# ===========================

# 通用参数
MODEL_NAME="qwen"
NUM_HEADS=14
NUM_FOLD=2
VAL_RATIO=0.2
DEVICE="cuda"
SEED=42
ALPHA=100       # 固定干预强度

# 输出目录
OUTPUT_DIR="layer_intervention_output"
LOG_DIR="layer_intervention_logs"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

echo "🧪 开始不同层干预实验，alpha=$ALPHA"

# 这里定义要干预的层列表，便于未来调整
TARGET_LAYERS=(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23)

for layer in "${TARGET_LAYERS[@]}"
do
  echo "------------------------"
  echo "🔹 干预第 $layer 层，alpha=$ALPHA"
  python validation/val5.py \
    --model_name "$MODEL_NAME" \
    --num_heads $NUM_HEADS \
    --num_fold $NUM_FOLD \
    --val_ratio $VAL_RATIO \
    --use_center_of_mass \
    --alpha $ALPHA \
    --target_layers $layer \
    --device $DEVICE \
    --seed $SEED \
    --save_path "$OUTPUT_DIR/layer${layer}_alpha${ALPHA}.json" \
    > "$LOG_DIR/layer${layer}_alpha${ALPHA}.txt"

  echo "✅ 第 $layer 层实验完成，结果保存在 $OUTPUT_DIR/layer${layer}_alpha${ALPHA}.json"
done

echo "🎉 不同层干预实验全部完成！"
