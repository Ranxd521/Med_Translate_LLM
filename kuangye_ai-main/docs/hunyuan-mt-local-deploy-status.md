# Hunyuan-MT-7B 本地部署接入 PDF 翻译 — 实施状态

> 配套文档：[hunyuan-mt-local-deploy-plan.md](./hunyuan-mt-local-deploy-plan.md)（最初方案）
> 最后更新：2026-05-16

## 一、最终落地架构

实际架构比最初方案少一层。原计划在 vLLM 与 pdf2zh 之间加一个「Prompt 适配网关」，
实施时发现 `pdf2zh.translate_stream(prompt=Template)` 直接支持自定义 prompt 模板
（pdf2zh 内部 `BaseTranslator.prompt()` 用 `string.Template` 把 `${text}` 注入进去），
这个机制天然能产出 Hunyuan-MT 官方 prompt 格式，所以网关进程砍掉。

```
浏览器
  │
  ▼
Flask server.py (:5000)
  │  HTTP 转发
  ▼
translate_service.py (:11009)
  │  pdf2zh.translate_stream(prompt=<官方模板>)
  │  OpenAI 兼容协议
  ▼
vLLM OpenAI Server (:8000)         ← Python 3.12 / vllm-env
  │  TP=2
  ▼
GPU0 + GPU1（2 × RTX 3090）
```

## 二、环境与版本

| 项 | 取值 |
|---|---|
| 模型路径 | `/home/xczy/xs/Hunyuan-MT-7B`（bf16，14GB） |
| 模型架构 | `HunYuanDenseV1ForCausalLM`（vLLM 0.19.1 已注册） |
| 推理 env | `/home/xczy/miniconda3/envs/vllm-env`（Py 3.12，vLLM 0.19.1，torch 2.10） |
| 业务 env | `/home/xczy/miniconda3/envs/kuangye_ai_web`（Py 3.11，pdf2zh 1.9.11） |
| GPU | 2 × RTX 3090 24GB，driver 580.126.09，CC 8.6 |

## 三、新增 / 修改的文件

### 新增 `backend/start_vllm.sh`

启动 vLLM OpenAI 兼容服务。关键参数：

- `CUDA_VISIBLE_DEVICES=0,1`，`--tensor-parallel-size 2`
- `--dtype bfloat16`
- `--max-model-len 8192`（PDF 段落 < 2k token，留余量；32768 浪费 KV Cache）
- `--gpu-memory-utilization 0.85`
- `--trust-remote-code`
- `--host 127.0.0.1 --port 8000`

### 修改 `translate_service.py`

| 方面 | 改动 |
|---|---|
| 后端常量 | `DEEPSEEK_*` → `LLM_API_KEY='EMPTY'` / `LLM_BASE_URL='http://127.0.0.1:8000/v1'` / `LLM_MODEL='hunyuan-mt-7b'` |
| 新增函数 | `build_hunyuan_prompt(lang_in, lang_out) -> Template`，按官方模板：中文目标用「把下面的文本翻译成X，不要额外解释」；外语目标用 "Translate the following segment into X, without additional explanation"；附加占位符保护说明 |
| 并发 | `thread=4 → 16`（vLLM Continuous Batching 下 16 是稳定甜区） |
| 调用 | `translate_stream(..., prompt=prompt_tmpl)` 传入模板 |
| `LANG_NAMES` 字典 | 收录 Hunyuan-MT 支持的 33 个语种 |

### 修改 `backend/deploy.sh`

- 新增常量：`VLLM_SCRIPT`、`VLLM_PID_FILE`、`VLLM_HEALTH_URL`（`/v1/models`）、`VLLM_READY_TIMEOUT=300`
- 新增函数：`get_vllm_pid()`、`is_vllm_running()`、`wait_vllm_ready()`（轮询 `/v1/models`，进程退出立即报错，最多等 5min）
- `do_start()`：启动顺序 **vLLM → translate_service → server.py**（vLLM 未就绪时翻译会失败，但其它功能不受影响）
- `do_stop()`：停止顺序反向；vLLM 部分先 `kill -TERM` 整个进程组，30s 内不退则 KILL，最后 `pkill -9 -f vllm.entrypoints.openai.api_server` 兜底防显存残留
- `do_status()`：三服务齐报，vLLM 还会探一次 `/v1/models` 标 ready / not ready

## 四、Prompt 模板说明

pdf2zh 把每个 PDF 段落作为独立 `${text}` 注入模板。最终发给模型的消息形如：

中文目标：

```
把下面的文本翻译成中文，不要额外解释，保留形如 {{v数字}} 的占位符不变。

<段落原文>
```

外语目标：

```
Translate the following segment into <Target>, without additional explanation. Keep placeholders like {{v0}} unchanged.

<段落原文>
```

`{{v0}} {{v1}} ...` 是 pdf2zh 用来占位 PDF 中数学公式 / 富文本的标记，必须原样保留，
否则译文回填时会破坏排版。

## 五、实测验证（2026-05-16）

vLLM 起服后跑了三条 curl + 一条端到端测试：

| 测试 | 输入 | 输出 |
|---|---|---|
| EN→ZH 习语 | `It's on the house.` | `这顿饭由我们公司来买单。` |
| ZH→EN 矿业术语 | `采矿权延续登记需要在有效期届满的30日前提出申请。` | `An application for the renewal of mining rights must be submitted 30 days prior to the expiration of the valid period.` |
| 含公式占位符 | `The energy {{v0}} is calculated from mass {{v1}} using {{v2}}.` | `能量 {{v0}} 是根据质量 {{v1}} 通过公式 {{v2}} 计算得出的。` |
| pdf2zh 路径 | `The metallogenic prediction model {{v0}} indicates high-grade copper mineralization in the area.` | `该成矿预测模型（{{v0}}）表明该地区存在高品位的铜矿化现象。` |

观察：

- 译文准确，无多余解释、无前缀污染
- 占位符 `{{v数字}}` 完整保留
- 矿业术语（成矿预测、铜矿化、矿权延续）翻译到位

## 六、运行时数据

| 指标 | 实测值 |
|---|---|
| 冷启动耗时 | ~40s（fs cache 热的情况下） |
| 单卡显存占用 | ~21.7GB / 24GB |
| 推理时 GPU 利用率 | 100% / 100% |
| 单段翻译延迟 | < 1s（短句） |

冷启动 40s 比方案预估的 60~120s 快，systemd `TimeoutStartSec` 还是按 5min 留。

## 七、当前进程状态

写作此文档时，vLLM 仍在前台运行：

- PID 写到 `backend/vllm-server.pid`
- 监听 `127.0.0.1:8000`，`/v1/models` 返回 `hunyuan-mt-7b`
- 双卡占用 ~22GB 各
- `translate_service.py` 与 `server.py` 暂未启动

## 八、运维命令

```bash
# 完整启停（vLLM + 翻译 + 主服务）
cd /home/xczy/xs/kuangye_ai/kuangye_ai-main/backend
./deploy.sh start
./deploy.sh stop
./deploy.sh status     # 三服务一起看
./deploy.sh logs       # 主服务日志
tail -f logs/vllm-server.log    # vLLM 日志单独看

# 仅启 vLLM 调试
bash start_vllm.sh

# 健康检查
curl http://127.0.0.1:8000/v1/models
```

## 九、风险与待办

已消除的风险：

- ~~vLLM 是否支持 HunYuanDenseV1~~ → 已确认 0.19.1 原生注册
- ~~pdf2zh prompt 不兼容~~ → 用 `prompt=Template` 直接注入官方模板
- ~~占位符是否被破坏~~ → 实测保留完好

仍需关注：

- **首次跑真实 PDF 端到端**：单段 curl 已通过，但完整 PDF（多段并发 + 缓存 + 公式回填）还没跑，建议尽快用一份小 PDF（< 5 页）走一遍 `/api/translate`
- **systemd 集成**：`ky-ai.service` 当前只管 `server.py`，新增的 vLLM/翻译进程目前靠 `deploy.sh` 管。如要切 systemd，建议拆成 `ky-ai-vllm.service` + `ky-ai-translate.service` + `ky-ai-server.service` 三个，加 `After=` 串起来
- **NCCL 拓扑**：脚本里 `NCCL_P2P_DISABLE=0`、`NCCL_IB_DISABLE=1`，3090 双卡 PCIe 互联通常没问题；如以后换机器要复测
- **缓存目录**：pdf2zh 会在用户目录下建翻译缓存，模型切换后需手动清，否则旧 DeepSeek 译文会被复用

## 十、为什么少量多次请求 > 大批量请求

vLLM 的 Continuous Batching 是请求级动态拼批：100 个独立小请求等价于一个 batch=100 的大请求，但延迟、失败成本、流式渲染都更优。Hunyuan-MT 又是单段翻译模型，多段塞同一 prompt 容易串味漏译。所以 pdf2zh 默认的「按段并发」模式直接保留，把 `thread` 提到 16 就够。详情见 [方案文档第七节](./hunyuan-mt-local-deploy-plan.md#七并发与请求颗粒度)。
