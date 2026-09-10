#!/bin/bash
# PoC 药品术语增量微调一键流程
# 用法:
#   bash sft_medfull_drug_v2/run.sh 0              # 训练 + 评估
#   bash sft_medfull_drug_v2/run.sh 0 --skip-train # 只评估
#   bash sft_medfull_drug_v2/run.sh 0 --dry-run    # 仅检查数据加载

set -e

GPU=${1:-0}
shift || true

CONFIG="sft_medfull_drug_v2/configs/lora_drug_poc.yaml"
TRAIN_SCRIPT="sft_medfull_drug_v2/train/sft_train.py"
EVAL_SCRIPT="sft_medfull_drug_v2/eval/eval_gold_testset.py"
ADAPTER_DIR="sft_medfull_drug_v2/checkpoints/hy-mt2-7b-lora-drug-poc/adapter"

echo "=========================================="
echo "PoC 药品术语增量微调"
echo "GPU: $GPU"
echo "Config: $CONFIG"
echo "=========================================="

# 训练
if [[ ! " $@ " =~ " --skip-train " ]]; then
    echo ""
    echo "[1/3] 训练 LoRA adapter..."
    python "$TRAIN_SCRIPT" --config "$CONFIG" --gpu "$GPU" "$@"
    echo "[1/3] 训练完成"
else
    echo ""
    echo "[1/3] 跳过训练 (--skip-train)"
fi

# 评估 base (merged_model without new LoRA)
echo ""
echo "[2/3] 评估 base (sft_medfull/merged_model)..."
python "$EVAL_SCRIPT" --config "$CONFIG" --tag base-medfull --gpu "$GPU"
echo "[2/3] base 评估完成"

# 评估 LoRA
echo ""
echo "[3/3] 评估 LoRA (drug-poc)..."
python "$EVAL_SCRIPT" --config "$CONFIG" --adapter "$ADAPTER_DIR" --tag lora-drug-poc --gpu "$GPU"
echo "[3/3] LoRA 评估完成"

echo ""
echo "=========================================="
echo "PoC 完成！结果在 sft_medfull_drug_v2/results/"
echo "=========================================="
