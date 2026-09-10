#!/usr/bin/env bash
# sft_medfull 一键流程: LoRA 训练 -> base 评估 -> LoRA 评估 (20 篇 gold testset)
#
# 用法:
#   bash sft_medfull/run.sh              # 默认 GPU=0
#   bash sft_medfull/run.sh 2            # 指定 GPU=2
#   bash sft_medfull/run.sh 0 --skip-train   # 跳过训练, 只评估(断点/复评)
#   bash sft_medfull/run.sh 0 --dry-run      # 仅检查数据加载
#   bash sft_medfull/run.sh 0 --resume       # 从最新 checkpoint 断点续训

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate py312
PYTHON="${PYTHON:-$(command -v python)}"
CONFIG="$ROOT/configs/lora_medfull.yaml"
ADAPTER="$ROOT/checkpoints/hy-mt2-7b-lora-medfull/adapter"
TAG="lora-medfull"

GPU="${1:-0}"
shift 1 2>/dev/null || true
SKIP_TRAIN=0
DRY_RUN=""
RESUME=""
for a in "$@"; do
  case "$a" in
    --skip-train) SKIP_TRAIN=1 ;;
    --dry-run) DRY_RUN="--dry-run" ;;
    --resume) RESUME="--resume" ;;
  esac
done

echo "== [1/3] LoRA SFT 训练 (GPU=$GPU) =="
if [ "$SKIP_TRAIN" -eq 0 ]; then
  "$PYTHON" "$ROOT/train/sft_train.py" --config "$CONFIG" --gpu "$GPU" $DRY_RUN $RESUME
else
  echo "--skip-train: 跳过训练"
fi

if [ -n "$DRY_RUN" ]; then
  echo "dry-run 结束"
  exit 0
fi

echo "== [2/3] base 模型评估 (20 篇 gold testset) =="
"$PYTHON" "$ROOT/eval/eval_gold_testset.py" --config "$CONFIG" --tag base --gpu "$GPU"

echo "== [3/3] LoRA 模型评估 =="
if [ ! -d "$ADAPTER" ]; then
  echo "adapter 不存在: $ADAPTER" >&2
  exit 1
fi
"$PYTHON" "$ROOT/eval/eval_gold_testset.py" --config "$CONFIG" \
  --adapter "$ADAPTER" --tag "$TAG" --gpu "$GPU"

echo "== 完成: 指标见 $ROOT/results/metrics/{base,$TAG}.json =="
