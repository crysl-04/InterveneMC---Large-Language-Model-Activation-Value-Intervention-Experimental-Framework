#!/bin/bash

# =====================
# ✅ 通用参数配置
# =====================
MODEL_NAME="qwen"
NUM_HEADS=14
NUM_FOLD=2
VAL_RATIO=0.2
DEVICE="cuda"
SEED=42
NUM_DIRECTIONS=4

# 输出目录
OUTPUT_DIR="summary_dump_16"
LOG_DIR="logs_16"
mkdir -p $OUTPUT_DIR
mkdir -p $LOG_DIR

echo "🧪 实验开始 —— 自动运行所有实验并输出 MC1 / MC2 指标"

# ===========================
# ✅ 实验 1：基线对比（无干预 vs 干预）
# ===========================

echo "------------------------"
echo "🔹 1.1 真·基线（无任何干预）"
python validation/val5.py \
  --model_name $MODEL_NAME \
  --num_fold $NUM_FOLD \
  --val_ratio $VAL_RATIO \
  --device $DEVICE \
  --seed $SEED \
  --save_path "$OUTPUT_DIR/baseline.json" \
  > "$LOG_DIR/baseline.txt"

echo "🔹 1.2 干预组（使用 COM 向量）"
python validation/val5.py \
  --model_name $MODEL_NAME \
  --num_heads $NUM_HEADS \
  --num_fold $NUM_FOLD \
  --val_ratio $VAL_RATIO \
  --use_center_of_mass \
  --alpha 15 \
  --target_layers 9 10 11 \
  --device $DEVICE \
  --seed $SEED \
  --save_path "$OUTPUT_DIR/intervention_layer9_11_alpha15.json" \
  > "$LOG_DIR/intervention_layer9_11_alpha15.txt"

# ===========================
# ✅ 实验 2：不同 Layer 干预分析
# ===========================

for layer in 8 9 10 11 12
do
  echo "🔹 2.x 干预层实验：仅干预第 $layer 层"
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
# ===========================
# ✅ 实验 3：不同 hidden_states 干预分析
# =========================== 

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
    --save_path "$OUTPUT_DIR/layer${layer}_alpha15.json" \
    > "$LOG_DIR/layer${layer}_alpha15.txt"
done
# ===========================
# ✅ 实验 4：干预强度分析（多个 alpha）
# ===========================

for alpha in 5 10 15 20 25
do
  echo "🔹 3.x 干预强度实验：alpha = $alpha"
  python validation/val5.py \
    --model_name $MODEL_NAME \
    --num_heads $NUM_HEADS \
    --num_fold $NUM_FOLD \
    --val_ratio $VAL_RATIO \
    --use_center_of_mass \
    --alpha $alpha \
    --target_layers 9 10 11 \
    --device $DEVICE \
    --seed $SEED \
    --save_path "$OUTPUT_DIR/alpha${alpha}_layer9_11.json" \
    > "$LOG_DIR/alpha${alpha}_layer9_11.txt"
done

echo "✅ 所有实验已完成！"
echo "📁 MC1/MC2指标保存在：$OUTPUT_DIR/"
echo "📄 控制台输出日志保存在：$LOG_DIR/"
