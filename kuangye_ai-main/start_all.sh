#!/bin/bash
#==============================================================================
# 紫金云译 - 一键启动/停止所有服务
# 用法: ./start_all.sh [start|stop|status]
#       不带参数默认 start
#==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/backend/logs"
mkdir -p "${LOG_DIR}"

# Python 环境（Web/翻译服务与 vLLM 共用）
PYTHON_WEB="/usr/local/miniconda3/envs/py312/bin/python"

# 服务脚本
VLLM_SCRIPT="${SCRIPT_DIR}/backend/start_vllm.sh"
TRANSLATE_SCRIPT="${SCRIPT_DIR}/translate_service.py"
SERVER_SCRIPT="${SCRIPT_DIR}/backend/server.py"

# PID 文件
PID_DIR="${SCRIPT_DIR}/backend"
VLLM_PID="${PID_DIR}/vllm-server.pid"
TRANSLATE_PID="${PID_DIR}/translate-service.pid"
SERVER_PID="${PID_DIR}/ky-ai.pid"

# 颜色
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'

log()  { echo -e "${GREEN}[$(date '+%H:%M:%S')]${NC} $*"; }
warn() { echo -e "${YELLOW}[$(date '+%H:%M:%S')] WARN:${NC} $*"; }
err()  { echo -e "${RED}[$(date '+%H:%M:%S')] ERROR:${NC} $*" >&2; }

is_pid_running() {
    [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null
}

wait_health() {
    local url="$1" timeout="$2" elapsed=0
    while [ "${elapsed}" -lt "${timeout}" ]; do
        if curl -fsS -m 2 "${url}" >/dev/null 2>&1; then
            return 0
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done
    return 1
}

do_start() {
    log "========== 启动紫金云译所有服务 =========="

    # 模型服务地址（可由环境变量覆盖；指向非本机时跳过本地 vLLM，仅探活远端）
    REMOTE_LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8000/v1}"
    MODEL_HEALTH_URL="$(echo "${REMOTE_LLM_BASE_URL}" | sed 's|/v1$||')/v1/models"
    MODEL_IS_LOCAL=true
    case "${MODEL_HEALTH_URL}" in
        http://127.0.0.1*|http://localhost*) ;;
        *) MODEL_IS_LOCAL=false ;;
    esac

    # 1. vLLM 推理服务
    if [ "${MODEL_IS_LOCAL}" = false ]; then
        log "检测到远程模型服务 (${MODEL_HEALTH_URL})，跳过本地 vLLM 启动，探活远端..."
        if wait_health "${MODEL_HEALTH_URL}" 15; then
            log "远程模型服务就绪 ✓"
        else
            warn "远程模型服务不可达 (${MODEL_HEALTH_URL})，PDF 翻译功能可能不可用"
        fi
    elif is_pid_running "${VLLM_PID}"; then
        log "vLLM 已在运行 (PID=$(cat ${VLLM_PID}))"
    else
        if [ -f "${VLLM_SCRIPT}" ]; then
            log "启动 vLLM 服务（加载本地微调翻译模型，预计 60-120s）..."
            nohup bash "${VLLM_SCRIPT}" >> "${LOG_DIR}/vllm-server.log" 2>> "${LOG_DIR}/vllm-server_err.log" &
            echo $! > "${VLLM_PID}"
            if wait_health "${MODEL_HEALTH_URL}" 300; then
                log "vLLM 服务就绪 ✓"
            else
                warn "vLLM 未就绪，PDF 翻译功能可能不可用"
            fi
        else
            warn "vLLM 脚本不存在 (${VLLM_SCRIPT})，跳过"
        fi
    fi

    # 2. 翻译微服务（纯净版也复用 vLLM，无需独立 Qwen 服务）
    if is_pid_running "${TRANSLATE_PID}"; then
        log "翻译服务已在运行 (PID=$(cat ${TRANSLATE_PID}))"
    else
        log "启动翻译微服务..."
        cd "${SCRIPT_DIR}"
        env LLM_BASE_URL="${REMOTE_LLM_BASE_URL}" \
            nohup "${PYTHON_WEB}" "${TRANSLATE_SCRIPT}" >> "${LOG_DIR}/translate-service.log" 2>> "${LOG_DIR}/translate-service_err.log" &
        echo $! > "${TRANSLATE_PID}"
        sleep 3
        if is_pid_running "${TRANSLATE_PID}"; then
            log "翻译服务启动成功 ✓"
        else
            err "翻译服务启动失败！查看 ${LOG_DIR}/translate-service_err.log"
        fi
    fi

    # 3. 网站主服务
    if is_pid_running "${SERVER_PID}"; then
        log "主服务已在运行 (PID=$(cat ${SERVER_PID}))"
    else
        log "启动网站主服务..."
        cd "${SCRIPT_DIR}/backend"
        nohup "${PYTHON_WEB}" "${SERVER_SCRIPT}" >> "${LOG_DIR}/ky-ai.log" 2>> "${LOG_DIR}/ky-ai_err.log" &
        echo $! > "${SERVER_PID}"
        sleep 2
        if is_pid_running "${SERVER_PID}"; then
            log "主服务启动成功 ✓"
        else
            err "主服务启动失败！查看 ${LOG_DIR}/ky-ai_err.log"
        fi
    fi

    echo ""
    log "========== 启动完成 =========="
    do_status
}

stop_service() {
    local name="$1" pid_file="$2"
    if is_pid_running "${pid_file}"; then
        local pid=$(cat "${pid_file}")
        log "停止 ${name} (PID=${pid})..."
        kill -TERM "${pid}" 2>/dev/null || true
        local count=0
        while kill -0 "${pid}" 2>/dev/null && [ "${count}" -lt 15 ]; do
            sleep 1; count=$((count + 1))
        done
        if kill -0 "${pid}" 2>/dev/null; then
            kill -9 "${pid}" 2>/dev/null || true
        fi
        rm -f "${pid_file}"
        log "${name} 已停止"
    else
        rm -f "${pid_file}"
    fi
}

do_stop() {
    log "========== 停止所有服务 =========="
    stop_service "主服务" "${SERVER_PID}"
    stop_service "翻译服务" "${TRANSLATE_PID}"
    stop_service "vLLM 服务" "${VLLM_PID}"
    # 清理 vLLM 残留进程
    pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
    log "所有服务已停止"
}

do_status() {
    echo ""
    local all_ok=true
    for item in "主服务:${SERVER_PID}:5000" "翻译服务:${TRANSLATE_PID}:11009" "vLLM:${VLLM_PID}:8000"; do
        IFS=':' read -r name pidfile port <<< "${item}"
        if is_pid_running "${pidfile}"; then
            local pid=$(cat "${pidfile}")
            echo -e "  ${GREEN}●${NC} ${name}  PID=${pid}  端口=${port}"
        else
            echo -e "  ${RED}○${NC} ${name}  未运行  端口=${port}"
            all_ok=false
        fi
    done
    echo ""
    if [ "${all_ok}" = true ]; then
        log "所有服务运行正常，访问 http://localhost:5000"
    fi
}

# 主入口
CMD="${1:-start}"
case "${CMD}" in
    start)   do_start ;;
    stop)    do_stop ;;
    restart) do_stop; sleep 2; do_start ;;
    status)  do_status ;;
    *)
        echo "用法: $0 {start|stop|restart|status}"
        echo ""
        echo "  start    启动所有服务（默认）"
        echo "  stop     停止所有服务"
        echo "  restart  重启所有服务"
        echo "  status   查看运行状态"
        exit 1
        ;;
esac
