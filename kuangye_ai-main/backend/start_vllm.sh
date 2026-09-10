#!/bin/bash
#==============================================================================
# 启动 vLLM OpenAI Server，加载本地微调翻译模型
# - 单卡 RTX 4090（TP=1）
# - bf16，max-model-len 8192
# - 监听 127.0.0.1:8000
#
# 用法: bash start_vllm.sh [mt4|mt3|mt2|v3|<自定义模型路径>]
#   mt4  -> sft_medfull/merged_model      (InfoMed-MT4，默认)
#   mt3  -> sft_literature/merged_model   (InfoMed-MT3)
#   mt2  -> sft_v4_base_HY/merged_model   (InfoMed-MT2)
#   v3   -> sft_v3/merged_model           (InfoMed 初代)
#==============================================================================
set -euo pipefail

VLLM_PYTHON="${VLLM_PYTHON:-/usr/local/miniconda3/envs/py312/bin/python}"
WORKSPACE="/workspace/Ranxd"
SERVED_NAME="hunyuan-mt-7b"
HOST="127.0.0.1"
PORT="8000"
TP_SIZE="1"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-6144}"
GPU_MEM_UTIL="0.85"

case "${1:-mt4}" in
    mt4) MODEL_PATH="${WORKSPACE}/sft_medfull/merged_model" ;;
    mt3) MODEL_PATH="${WORKSPACE}/sft_literature/merged_model" ;;
    mt2) MODEL_PATH="${WORKSPACE}/sft_v4_base_HY/merged_model" ;;
    v3)  MODEL_PATH="${WORKSPACE}/sft_v3/merged_model" ;;
    *)   MODEL_PATH="$1" ;;
esac

if [ ! -f "${MODEL_PATH}/config.json" ]; then
    echo "ERROR: 模型路径不存在或无效: ${MODEL_PATH}" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

echo "启动 vLLM: model=${MODEL_PATH} served_name=${SERVED_NAME} tp=${TP_SIZE} port=${PORT}"

exec "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name "${SERVED_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --enable-prefix-caching \
  --trust-remote-code \
  --host "${HOST}" \
  --port "${PORT}"
