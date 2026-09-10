# 本地 Hunyuan-MT-7B 双卡部署 + 接入 PDF 翻译方案

> 目标：把矿业网站 PDF 翻译板块从 DeepSeek 云端接口替换为本地 Hunyuan-MT-7B 模型，
> 双卡（2 × RTX 3090 24GB）协同部署，对外保持 OpenAI 兼容接口，业务侧改动最小。

## 一、现状摸底

- 模型本体：`/home/xczy/xs/Hunyuan-MT-7B`，bf16 全量权重 ~14GB
  （HunYuanDenseV1，32 层，max_position 32768）
- GPU：2 × RTX 3090 24GB，目前几乎全空
- 业务侧：`translate_service.py` 用 `pdf2zh.translate_stream()`，
  `service='openailiked'` 走 OpenAI 兼容接口，模型走 DeepSeek
- pdf2zh 调用模型时是「按段落小请求高并发」，不是一整篇 PDF 走一次，
  所以接口侧关键是 **吞吐 + 并发**，而不是单次延迟

## 二、整体架构

```
pdf2zh (translate_service.py)
        │  OpenAI 兼容 HTTP（/v1/chat/completions）
        ▼
[Prompt 适配网关]   端口 11010   ← 把 pdf2zh 拼的 "Translate xx to yy: ..."
        │                          重写成 Hunyuan-MT 官方 prompt 模板
        ▼
[vLLM OpenAI Server]  端口 8000  ← 双卡 TP=2 加载 Hunyuan-MT-7B
        │
        ▼
GPU0 + GPU1（tensor parallel）
```

为什么加一层「Prompt 适配网关」：

- Hunyuan-MT-7B 是 **翻译专用模型**，官方明确要求 prompt 是
  `Translate the following segment into <target_language>, without additional explanation.\n\n<source_text>`
  （中文目标语用「把下面的文本翻译成X，不要额外解释。」），系统提示词为空
- pdf2zh 内置 `openailiked` 的 prompt 不是这个格式，直接对接会让模型胡乱续写、
  加解释、漏译
- 网关层做的事：解析 pdf2zh 发来的 messages，拎出源文本和目标语种，
  按官方模板重写 user content，清空 system，再透传给 vLLM；
  返回结果做一次清洗（去掉模型可能输出的多余前后缀/特殊 token）

## 三、模型部署：vLLM + TP=2

选 vLLM 而非 transformers 裸跑的原因：原生 `/v1/chat/completions`、
Continuous Batching、Tensor Parallel 一行参数搞定，PDF 翻译那种
"几百段并发小请求" 是它的最佳场景。

启动命令（草案，正式上线再写成 systemd）：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python -m vllm.entrypoints.openai.api_server \
  --model /home/xczy/xs/Hunyuan-MT-7B \
  --served-model-name hunyuan-mt-7b \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --port 8000
```

- `tensor-parallel-size 2`：权重切两半，两张 3090 一起跑一次前向，
  KV Cache 也分半，显著扩大 batch
- `max-model-len 8192`：PDF 翻译一段普遍 < 2k token，留点余量；
  32768 会浪费 KV Cache，没必要
- `gpu-memory-utilization 0.85`：14GB 权重 + 富余 KV Cache，每卡稳在 ~20GB
- 资源占用预估：每卡 ~20GB / 24GB，留 ~4GB 给系统和其它进程

兼容性提醒：HunYuanDenseV1 是腾讯自定义架构，需要 `--trust-remote-code`，
且要求 vLLM 版本支持该模型（社区从 0.6.x 开始陆续支持）。
**先做的第一步是版本验证**：装好 vLLM 后用一个 1 token 的请求确认能起来；
如果不支持，备选是 SGLang 或退回 transformers + accelerate device_map
（吞吐会差一档，但功能能跑）。

## 四、Prompt 适配网关

最薄的一层 FastAPI/Flask，端口 11010，关键逻辑：

1. 接 `/v1/chat/completions`、`/v1/models`，其它路径透传或忽略
2. 取 `messages` 里最后一条 user content（pdf2zh 通常这样发），
   再从 `extra` 或 messages 头里取目标语言；拿不到就从 user prompt
   里正则提取（pdf2zh openailiked 的内置 prompt 形如
   "translate ... to Simplified Chinese ..."）
3. 重写为：
   - 中⇄外：`把下面的文本翻译成<target>，不要额外解释。\n\n<src>`
   - 外⇄外：`Translate the following segment into <target>, without additional explanation.\n\n<src>`
4. 调 vLLM `chat/completions`
   （temperature=0.7、top_p=0.6、top_k=20、repetition_penalty=1.05，按官方推荐）
5. 截掉模型输出里偶发的解释性前缀（"Sure, here is..."等防御性清洗）后返回

也有更省事的备选：pdf2zh 1.9 有自定义 prompt 入口（`prompt` 参数 / 环境变量），
如果跑通就能省掉网关。**做之前先 grep 一下 pdf2zh 源码确认**，
能省一层服务就省一层。

## 五、translate_service.py 改造

只动配置，不动业务逻辑：

```python
DEEPSEEK_API_KEY = 'EMPTY'                      # vLLM 默认不校验，给个占位
DEEPSEEK_BASE_URL = 'http://127.0.0.1:11010/v1' # 指向适配网关；若直连 vLLM 则 :8000/v1
DEEPSEEK_MODEL = 'hunyuan-mt-7b'
```

变量名后面可以一并改成 `LLM_*`，但首版为减少 diff 先只换值。
`thread=4` 可适当上调到 16~32 利用 vLLM 批处理（见第七节）。

## 六、落地步骤（建议顺序）

1. 装依赖：在隔离 venv 里 `pip install vllm`，跑一个 hello-world 推理验证
   HunYuanDenseV1 能加载
2. 起 vLLM 服务（前台），用 curl 验 `/v1/chat/completions` 走官方 prompt
   能否正确翻译
3. 写适配网关并联调；用一段中英对照样例验证质量
4. 切换 `translate_service.py` 配置，跑一份小 PDF 端到端
5. 包成 systemd（参考已有的 `ky-ai.service` 风格）：vLLM 一个 service、
   网关一个 service，开机自启

## 七、并发与请求颗粒度

结论：**少量多次的高并发请求更好**，前提是用 vLLM 这种支持
Continuous Batching 的推理框架。

vLLM 的 Continuous Batching 是「请求级动态拼批」——发 100 个独立的小请求过去，
它会自动在 GPU 上把还没解码完的那些请求拼成一个大 batch 跑前向，每一步都重新组队。
所以：

- **吞吐**：100 个并发小请求 ≈ 一个 batch=100 的大请求，GPU 利用率几乎一样
- **延迟**：小请求各自独立返回，第 1 个翻完就能拿到；大请求必须等最长那段
  译完才整体返回（木桶效应）
- **失败成本**：一段超时/截断只丢一段；一个大请求里某段出错，整批都要重试
- **流式**：小请求可以逐段渲染进度条；大请求得等到底
- **prompt 干扰**：Hunyuan-MT 是单段翻译模型，把多段塞一个 prompt 容易串味、漏译、
  加解释——它就不是为这个训练的

但「小请求」也别太小。单段 < 30 token 时，prompt 本身的开销
（system + 模板 + tokenize）占比高。合理颗粒：

- **一段 = 一个自然段或一个 PDF 文本块**（pdf2zh 默认就是这个粒度，别去改）
- 太短的相邻碎片可以合并到 ~200~500 token 再发，避免几十次请求只为翻一行
- 单请求别超过 max_model_len 的一半，留出输出空间

并发数怎么定，`translate_service.py` 里 `thread=4` 偏保守。
双卡 TP=2 + vLLM 的甜区大概是：

- 起步 `thread=16`，观察 GPU 利用率（`nvidia-smi dmon`）
- 利用率没跑满（< 80%）就加到 32
- 出现请求排队明显变慢就退回去

例外：只有 **离线批量任务、不在乎首字延迟**，并绕开 OpenAI 接口直接用 vLLM 的
offline `LLM.generate(prompts=[...])` 时，攒大批才有意义。
PDF 翻译是交互式场景，不属于这种情况。

## 八、主要风险点

- **vLLM 对 HunYuanDenseV1 的支持**：未验证前不打包票，第 1 步必须先验。
  失败的备选已在上面给出
- **prompt 模板一致性**：pdf2zh 默认 prompt 与 Hunyuan-MT 期望差异较大，
  必须用网关或自定义 prompt 解决，否则译文质量会比 DeepSeek 明显下降
- **吞吐预期**：双卡 TP=2 在 3090 上跑 7B bf16，单段翻译延迟 < 1s，
  并发 16 没压力；如果 PDF 很长（几百段），整体耗时仍取决于段数 × 平均延迟，
  不会比 DeepSeek 云端快多少，但好处是不限速、不花钱、数据不出本地
- **首次冷启动**：vLLM 加载 + 编译 CUDA graph 大约 60~120s，
  systemd 的 `TimeoutStartSec` 要放宽
