#!/bin/bash
#==============================================================================
# 矿业AI网站 - 服务管理脚本
# 功能：部署、启动、停止、查看日志、定时重启（带防递归延时）
# 用法：./ky-ai.sh {start|stop|restart|status|logs|logs-err|setup}
#==============================================================================

set -euo pipefail

# ---------- 配置 ----------
SERVICE_NAME="ky-ai"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_SCRIPT="${SCRIPT_DIR}/server.py"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
TRANSLATE_SCRIPT="${PROJECT_ROOT}/translate_service.py"
VLLM_SCRIPT="${SCRIPT_DIR}/start_vllm.sh"
LOG_DIR="${SCRIPT_DIR}/logs"
PID_FILE="${SCRIPT_DIR}/ky-ai.pid"
TRANSLATE_PID_FILE="${SCRIPT_DIR}/translate-service.pid"
VLLM_PID_FILE="${SCRIPT_DIR}/vllm-server.pid"
VLLM_HEALTH_URL="http://127.0.0.1:8000/v1/models"
VLLM_READY_TIMEOUT=300  # vLLM 加载 + CUDA graph 编译可能 60~120s，留 5min 余量
CRON_MARKER="${SCRIPT_DIR}/.last_restart_ts"

# 重启延时：每次重启后至少等待这么多秒才允许下次自动重启（防止崩溃循环）
MIN_RESTART_INTERVAL=60
# 定时重启间隔（秒），默认6小时
SCHEDULED_RESTART_INTERVAL=21600
# 最大连续失败次数，超过后停止自动重启并告警
MAX_CONSECUTIVE_FAILURES=10

# ---------- 颜色 ----------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'

# ---------- 工具函数 ----------
log()  { echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $*"; }
warn() { echo -e "${YELLOW}[$(date '+%Y-%m-%d %H:%M:%S')] WARN:${NC} $*" | tee -a "${LOG_DIR}/ky-ai.log"; }
err()  { echo -e "${RED}[$(date '+%Y-%m-%d %H:%M:%S')] ERROR:${NC} $*" | tee -a "${LOG_DIR}/ky-ai_err.log" >&2; }

# ---------- 前置检查 ----------
init() {
    mkdir -p "${LOG_DIR}"
    if [ ! -f "${SERVER_SCRIPT}" ]; then
        err "server.py not found at ${SERVER_SCRIPT}"
        exit 1
    fi
}

# ---------- PID管理 ----------
get_pid() {
    if [ -f "${PID_FILE}" ]; then
        cat "${PID_FILE}"
    fi
}

get_translate_pid() {
    if [ -f "${TRANSLATE_PID_FILE}" ]; then
        cat "${TRANSLATE_PID_FILE}"
    fi
}

get_vllm_pid() {
    if [ -f "${VLLM_PID_FILE}" ]; then
        cat "${VLLM_PID_FILE}"
    fi
}

is_running() {
    local pid
    pid=$(get_pid)
    [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

is_translate_running() {
    local pid
    pid=$(get_translate_pid)
    [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

is_vllm_running() {
    local pid
    pid=$(get_vllm_pid)
    [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null
}

# 等待 vLLM /v1/models 就绪；阻塞至多 VLLM_READY_TIMEOUT 秒
wait_vllm_ready() {
    local elapsed=0
    while [ "${elapsed}" -lt "${VLLM_READY_TIMEOUT}" ]; do
        if curl -fsS -m 2 "${VLLM_HEALTH_URL}" >/dev/null 2>&1; then
            return 0
        fi
        # 顺带探测进程是否还活着；如果挂了直接报错
        if ! is_vllm_running; then
            err "vLLM 进程已退出，请查看 ${LOG_DIR}/vllm-server_err.log"
            return 1
        fi
        sleep 3
        elapsed=$((elapsed + 3))
    done
    err "等待 vLLM 就绪超时（${VLLM_READY_TIMEOUT}s）"
    return 1
}

# ---------- 启动 ----------
do_start() {
    init
    if is_running; then
        local pid
        pid=$(get_pid)
        log "服务已在运行，PID=${pid}"
        return 0
    fi

    # 防递归检查：上次重启距现在是否太短
    if [ -f "${CRON_MARKER}" ]; then
        local last_ts now_ts diff
        last_ts=$(cat "${CRON_MARKER}")
        now_ts=$(date +%s)
        diff=$((now_ts - last_ts))
        if [ "${diff}" -lt "${MIN_RESTART_INTERVAL}" ]; then
            warn "距离上次重启仅 ${diff}s（需等待 ${MIN_RESTART_INTERVAL}s），跳过此次启动"
            return 0
        fi
    fi

    log "启动矿业AI服务..."
    cd "${PROJECT_ROOT}"

    # 0. 先启动 vLLM 推理服务（双卡 TP=2，加载 Hunyuan-MT-7B）
    if is_vllm_running; then
        log "vLLM 服务已在运行，PID=$(get_vllm_pid)"
    else
        log "启动 vLLM 服务（首次冷启动 60~120s）..."
        nohup bash "${VLLM_SCRIPT}" >> "${LOG_DIR}/vllm-server.log" 2>> "${LOG_DIR}/vllm-server_err.log" &
        local vllm_pid=$!
        echo "${vllm_pid}" > "${VLLM_PID_FILE}"
        if wait_vllm_ready; then
            log "vLLM 服务就绪，PID=${vllm_pid}"
        else
            warn "vLLM 未就绪，PDF 翻译功能将不可用（其他功能不受影响）"
        fi
    fi

    # 1. 启动翻译微服务（依赖 vLLM）
    if is_translate_running; then
        log "翻译服务已在运行，PID=$(get_translate_pid)"
    else
        log "启动翻译微服务..."
        nohup python3 "${TRANSLATE_SCRIPT}" >> "${LOG_DIR}/translate-service.log" 2>> "${LOG_DIR}/translate-service_err.log" &
        local translate_pid=$!
        echo "${translate_pid}" > "${TRANSLATE_PID_FILE}"
        sleep 3
        if kill -0 "${translate_pid}" 2>/dev/null; then
            log "翻译服务启动成功，PID=${translate_pid}"
        else
            warn "翻译服务启动失败，PDF翻译功能将不可用"
        fi
    fi

    # 启动主服务
    nohup python3 "${SERVER_SCRIPT}" >> "${LOG_DIR}/ky-ai.log" 2>> "${LOG_DIR}/ky-ai_err.log" &
    local new_pid=$!
    echo "${new_pid}" > "${PID_FILE}"
    sleep 1

    if kill -0 "${new_pid}" 2>/dev/null; then
        log "服务启动成功，PID=${new_pid}"
        echo "$(date +%s)" > "${CRON_MARKER}"
        log_access "=== 服务启动 === PID=${new_pid}"
    else
        err "服务启动失败，请检查 ${LOG_DIR}/ky-ai_err.log"
        return 1
    fi
}

# ---------- 停止 ----------
do_stop() {
    if ! is_running; then
        log "主服务未在运行"
        rm -f "${PID_FILE}"
    else
        local pid
        pid=$(get_pid)
        log "停止主服务，PID=${pid}..."
        kill -TERM "${pid}" 2>/dev/null || true
        local count=0
        while is_running && [ "${count}" -lt 30 ]; do
            sleep 1
            count=$((count + 1))
        done
        if is_running; then
            warn "主服务未响应，强制杀死..."
            kill -9 "${pid}" 2>/dev/null || true
        fi
        rm -f "${PID_FILE}"
        log "主服务已停止"
    fi

    # 停止翻译微服务
    if is_translate_running; then
        local tpid
        tpid=$(get_translate_pid)
        log "停止翻译服务，PID=${tpid}..."
        kill -TERM "${tpid}" 2>/dev/null || true
        sleep 2
        if kill -0 "${tpid}" 2>/dev/null; then
            kill -9 "${tpid}" 2>/dev/null || true
        fi
        rm -f "${TRANSLATE_PID_FILE}"
        log "翻译服务已停止"
    fi

    # 停止 vLLM 推理服务（含子进程组）
    if is_vllm_running; then
        local vpid
        vpid=$(get_vllm_pid)
        log "停止 vLLM 服务，PID=${vpid}..."
        # 先 TERM 整个进程组（vLLM 会派生 worker 子进程）
        kill -TERM -- "-${vpid}" 2>/dev/null || kill -TERM "${vpid}" 2>/dev/null || true
        local vcount=0
        while kill -0 "${vpid}" 2>/dev/null && [ "${vcount}" -lt 30 ]; do
            sleep 1
            vcount=$((vcount + 1))
        done
        if kill -0 "${vpid}" 2>/dev/null; then
            warn "vLLM 未响应 TERM，强制 KILL 整个进程组..."
            kill -9 -- "-${vpid}" 2>/dev/null || kill -9 "${vpid}" 2>/dev/null || true
        fi
        # 兜底：把所有 vllm 相关进程清理掉，避免 GPU 显存残留
        pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
        rm -f "${VLLM_PID_FILE}"
        log "vLLM 服务已停止"
    fi

    log_access "=== 服务停止 ==="
}

# ---------- 重启 ----------
do_restart() {
    do_stop
    sleep 2
    do_start
}

# ---------- 状态 ----------
do_status() {
    local rc=0
    if is_running; then
        local pid
        pid=$(get_pid)
        local uptime
        uptime=$(ps -o etime= -p "${pid}" 2>/dev/null || echo "unknown")
        echo -e "${GREEN}● 主服务运行中${NC}  PID=${pid}  运行时间=${uptime}"
    else
        echo -e "${RED}○ 主服务已停止${NC}"
        rc=1
    fi

    if is_translate_running; then
        local tpid
        tpid=$(get_translate_pid)
        local tup
        tup=$(ps -o etime= -p "${tpid}" 2>/dev/null || echo "unknown")
        echo -e "${GREEN}● 翻译服务运行中${NC}  PID=${tpid}  运行时间=${tup}"
    else
        echo -e "${YELLOW}○ 翻译服务已停止${NC}"
    fi

    if is_vllm_running; then
        local vpid
        vpid=$(get_vllm_pid)
        local vup
        vup=$(ps -o etime= -p "${vpid}" 2>/dev/null || echo "unknown")
        local ready="not ready"
        if curl -fsS -m 2 "${VLLM_HEALTH_URL}" >/dev/null 2>&1; then
            ready="ready"
        fi
        echo -e "${GREEN}● vLLM 运行中${NC}  PID=${vpid}  运行时间=${vup}  健康=${ready}"
    else
        echo -e "${YELLOW}○ vLLM 已停止${NC}"
    fi

    return ${rc}
}

# ---------- 日志 ----------
do_logs() {
    init
    if [ -t 1 ]; then
        # 交互式终端：显示最后50行并跟踪
        tail -n 50 -f "${LOG_DIR}/ky-ai.log"
    else
        # 非交互式：只显示内容
        cat "${LOG_DIR}/ky-ai.log"
    fi
}

do_logs_err() {
    init
    if [ -t 1 ]; then
        tail -n 50 -f "${LOG_DIR}/ky-ai_err.log"
    else
        cat "${LOG_DIR}/ky-ai_err.log"
    fi
}

log_access() {
    local msg="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${msg}" >> "${LOG_DIR}/ky-ai_access.log"
}

# ---------- 监控+自动重启（供 cron 调用） ----------
do_monitor() {
    init

    # 1. 定时重启（每次定时重启前先做一次监控）
    do_watchdog

    # 2. 定时重启逻辑
    local now_ts
    now_ts=$(date +%s)

    if [ ! -f "${CRON_MARKER}" ]; then
        echo "${now_ts}" > "${CRON_MARKER}"
    fi

    local last_ts diff
    last_ts=$(cat "${CRON_MARKER}")
    diff=$((now_ts - last_ts))

    if [ "${diff}" -ge "${SCHEDULED_RESTART_INTERVAL}" ]; then
        warn "定时重启触发（距离上次 ${diff}s >= ${SCHEDULED_RESTART_INTERVAL}s）"
        log_access "=== 定时重启触发 ==="
        do_restart
    fi
}

# ---------- 看门狗：检测崩溃并重启 ----------
FAIL_COUNT_FILE="${SCRIPT_DIR}/.fail_count"

do_watchdog() {
    if is_running; then
        # 服务在运行，失败计数归零
        rm -f "${FAIL_COUNT_FILE}"
        return 0
    fi

    # 服务已停止，读取失败计数
    local fail_count=0
    if [ -f "${FAIL_COUNT_FILE}" ]; then
        fail_count=$(cat "${FAIL_COUNT_FILE}")
    fi

    fail_count=$((fail_count + 1))

    if [ "${fail_count}" -gt "${MAX_CONSECUTIVE_FAILURES}" ]; then
        err "连续失败 ${fail_count} 次，停止自动重启。请人工检查！"
        log_access "=== 超过最大失败次数，停止自动重启 === fail_count=${fail_count}"
        echo "${fail_count}" > "${FAIL_COUNT_FILE}"
        return 1
    fi

    warn "服务检测到停止，第 ${fail_count}/${MAX_CONSECUTIVE_FAILURES} 次自动重启尝试"
    log_access "=== 崩溃重启尝试 #${fail_count} ==="

    echo "${fail_count}" > "${FAIL_COUNT_FILE}"
    do_start
}

# ---------- 设置定时任务 ----------
do_setup_cron() {
    init
    local cron_entry
    cron_entry="*/5 * * * * cd ${SCRIPT_DIR} && ${BASH_SOURCE[0]} monitor >> ${LOG_DIR}/ky-ai_cron.log 2>&1"
    (
        crontab -l 2>/dev/null | grep -v "ky-ai" || true
        echo "${cron_entry}"
    ) | crontab -
    log "定时任务已设置（每5分钟执行一次监控）"
    echo -e "  ${BLUE}监控任务：${NC} 每5分钟检查服务状态"
    echo -e "  ${BLUE}定时重启：${NC} 每${SCHEDULED_RESTART_INTERVAL}s（$((${SCHEDULED_RESTART_INTERVAL}/3600))小时）"
    echo -e "  ${BLUE}崩溃延时：${NC} 重启后需等待${MIN_RESTART_INTERVAL}s才允许再次重启"
    echo -e "  ${BLUE}最大连续失败：${NC} ${MAX_CONSECUTIVE_FAILURES}次后停止重启"
}

# ---------- 完整部署流程 ----------
do_setup() {
    init
    log "========== 矿业AI网站 - 部署流程 =========="

    # 1. 创建 www-data 用户（如不存在）
    if ! id "www-data" &>/dev/null; then
        log "创建 www-data 用户..."
        sudo useradd -r -s /usr/sbin/nologin www-data 2>/dev/null || warn "无法创建 www-data 用户，跳过"
    fi

    # 2. 设置目录权限
    log "设置目录权限..."
    sudo chown -R www-data:www-data "${SCRIPT_DIR}" 2>/dev/null || true
    sudo chown -R www-data:www-data "${PROJECT_ROOT}" 2>/dev/null || true

    # 3. 安装 cron
    log "确保 cron 已安装..."
    sudo apt-get update -qq && sudo apt-get install -y cron 2>/dev/null || true
    sudo service cron start 2>/dev/null || true

    # 4. 设置定时任务
    do_setup_cron

    # 5. 启动服务
    do_start

    log "========== 部署完成 =========="
    echo ""
    echo -e "管理命令："
    echo -e "  启动:   ${BLUE}./ky-ai.sh start${NC}"
    echo -e "  停止:   ${BLUE}./ky-ai.sh stop${NC}"
    echo -e "  重启:   ${BLUE}./ky-ai.sh restart${NC}"
    echo -e "  状态:   ${BLUE}./ky-ai.sh status${NC}"
    echo -e "  日志:   ${BLUE}./ky-ai.sh logs${NC}"
    echo -e "  错误日志: ${BLUE}./ky-ai.sh logs-err${NC}"
    echo -e "  重新设置定时任务: ${BLUE}./ky-ai.sh setup-cron${NC}"
    echo ""
    echo -e "日志文件："
    echo -e "  ${LOG_DIR}/ky-ai.log       (标准输出)"
    echo -e "  ${LOG_DIR}/ky-ai_err.log   (错误输出)"
    echo -e "  ${LOG_DIR}/ky-ai_access.log (访问事件)"
    echo -e "  ${LOG_DIR}/ky-ai_cron.log   (定时任务日志)"
}

# ---------- 主入口 ----------
CMD="${1:-usage}"
case "${CMD}" in
    start)       do_start ;;
    stop)        do_stop ;;
    restart)     do_restart ;;
    status)      do_status ;;
    logs)        do_logs ;;
    logs-err)    do_logs_err ;;
    monitor)     do_monitor ;;
    setup-cron)  do_setup_cron ;;
    setup)       do_setup ;;
    *)
        echo "用法: $0 {start|stop|restart|status|logs|logs-err|monitor|setup-cron|setup}"
        echo ""
        echo "  start       启动服务"
        echo "  stop        停止服务"
        echo "  restart     重启服务"
        echo "  status      查看运行状态"
        echo "  logs        实时查看主日志"
        echo "  logs-err    实时查看错误日志"
        echo "  monitor     监控并自动重启（crontab 调用）"
        echo "  setup-cron  设置定时重启任务"
        echo "  setup       一键部署（推荐首次使用）"
        exit 1
        ;;
esac
