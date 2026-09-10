# Med_Translate_LLM

医学文献英译中翻译系统 — 模型训练、术语优化与生产应用。

## 项目结构

```
Med_Translate_LLM/
├── sft_medfull/            # 模型训练: HY-MT2-7B LoRA 微调 (med-full 配方)
├── sft_medfull_drug_v2/    # 药品术语优化: 术语库清洗 + 注入评估
└── kuangye_ai-main/        # 生产应用: 紫金云译 PDF 翻译 Web 服务
```

### 1. sft_medfull — 模型训练

在腾讯混元翻译大模型 HY-MT2-7B 上做 LoRA 监督微调，目标是医学文献英译中全文翻译。
- 训练配方: 95,089 条混合语料 (ParaMed + NEJM + PMC + 文献金译 + 通用保底)
- 核心结果: NEJM-50 人工金译 BLEU 50.92
- 产物: `merged_model/` (合并后完整模型，**未上传**，14GB)

### 2. sft_medfull_drug_v2 — 药品术语优化

针对专业术语(尤其药品名)翻译不准的问题，采用**推理时术语注入**方案。
- 从 InfoXmed 药品数据提取 5,613 条基础药名 (含 pembrolizumab 等现代肿瘤药)
- 清洗合并 5 个术语库 → `terms_all_cleaned.jsonl` (60,487 条，**未上传**)
- 三重优化匹配算法 (倒排索引+字符串包含+正则)，提速 2347x
- 结果: 药品准确度 57.9% → 92.1%，NEJM-50 BLEU +0.21

### 3. kuangye_ai-main — 紫金云译生产应用

PDF 医学文献翻译 Web 服务 (Flask + vLLM)。
- `translate_service.py`: PDF 翻译微服务 (端口 11009)
- `table_rebuild.py`: 表格翻译 + **术语注入** (方案1: 静态术语库优先，模型自译回退)
- `backend/`: Flask 后端 (端口 5000) + vLLM 启动脚本
- 加载模型: `sft_medfull/merged_model` (InfoMed-MT4)

## 未上传内容

以下因体积/隐私/安全原因未包含在本仓库:
- **模型权重**: `merged_model/`, `checkpoints/` (*.safetensors)
- **数据集**: `data/` (训练/验证/测试 jsonl), 术语库 `terms_all_cleaned.jsonl`
- **密钥凭证**: `.env` (API keys), `users.json` (用户认证)
- **运行时数据**: 翻译历史、上传缓存、日志

## 术语库依赖

`kuangye_ai-main/table_rebuild.py` 的术语注入需要 `terms_all_cleaned.jsonl`。
通过环境变量 `TERMS_GLOSSARY_PATH` 指定路径，或放置于:
- `<项目>/kuangye_ai-main/terminologies/terms_all_cleaned.jsonl`
- `/root/Med_translate/terminologies/terms_all_cleaned.jsonl`

术语库缺失时自动降级为纯模型翻译 (不报错)。
