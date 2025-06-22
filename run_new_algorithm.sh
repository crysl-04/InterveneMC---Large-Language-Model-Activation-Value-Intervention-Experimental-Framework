#!/bin/bash

# ===========================
# 应用新算法实验脚本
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
OUTPUT_DIR="new_algorithm_output"
LOG_DIR="new_algorithm_logs"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

echo "🧪 开始不同层干预实验，alpha=$ALPHA"

# 应用新算法的结果
TARGET_LAYERS=( 9 )

for layer in "${TARGET_LAYERS[@]}"
do
  echo "------------------------"
  echo "🔹 干预第 $layer 层，alpha=$ALPHA"
  python validation/val5_3.py \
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

  echo "✅ 第 $layer 层实验完成，结果保存在 $OUTPUT_DIR/with_algorithm_layer${layer}_alpha${ALPHA}.json"
done

#不应用新算法的结果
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

  echo "✅ 第 $layer 层实验完成，结果保存在 $OUTPUT_DIR/without_algorithm_layer${layer}_alpha${ALPHA}.json"
done

echo "🎉 应用新算法实验全部完成！"