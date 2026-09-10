# sft_medfull_drug_v2 — 药品术语增量微调 (PoC)

## 项目简介

在 **sft_medfull/merged_model**（已合并 med-full LoRA 的完整模型）基础上，做药品术语增量 LoRA 微调。
目标是提升模型对药品名称翻译的准确性，特别是中文 NMPA 官方药品名。

**PoC 规模**：500 个药名 × 4 种上下文句型 = 2,000 条药品 SFT 对 + 15% 旧数据正则化 = 2,352 条总训练数据。

## 目录结构

```
sft_medfull_drug_v2/
├── README.md                          # 本文件
├── run.sh                             # 一键流程: 训练 -> base 评估 -> LoRA 评估
│
├── configs/
│   └── lora_drug_poc.yaml             # PoC 训练配置
│
├── data/
│   ├── sft_drug_poc_train.jsonl       # 训练集 2,117 条
│   ├── sft_drug_poc_dev.jsonl         # 验证集 235 条
│   ├── gold_testset_60papers_drug_subset.jsonl  # 药名子集（7 块，覆盖率低）
│   └── drug_subset_summary.json       # 药名子集统计
│
├── train/
│   ├── build_drug_sft.py              # 数据构造脚本
│   └── sft_train.py                   # LoRA SFT 训练（从 sft_medfull 复制）
│
├── eval/
│   ├── build_drug_subset.py           # 药名子集构建脚本
│   └── eval_gold_testset.py           # 评估脚本（从 sft_medfull 复制）
│
├── checkpoints/                       # 训练产物（运行后生成）
│   └── hy-mt2-7b-lora-drug-poc/
│       ├── adapter/                   # 最终 LoRA adapter
│       └── checkpoint-*/              # 中间检查点
│
└── results/                           # 评估结果（运行后生成）
    ├── predictions/
    └── metrics/
```

## 数据源

### 药品术语
- **主表**: `data/processed/terminologies/terms_global_clean.jsonl` (16,717 条，已修复 O→0 OCR 错误)
- **补充**: `data/processed/terminologies/terms_llm_aligned.jsonl` (38,402 条，LLM 对齐过)
- **筛选**: `term_type=drug` 或 `domain=pharmacology`，去重后 26,407 条唯一药名
- **PoC 采样**: 500 条（70% NMPA 官方名 + 30% 其他来源）

### 上下文句型
每个药名生成 4 种句型：
1. 定义句: "X is a medication used in clinical practice."
2. 处方句: "The patient was prescribed X for treatment."
3. 文献句: "A randomized trial evaluated the efficacy of X."
4. 结果句: "X showed favorable outcomes in the study cohort."

### 正则化
混入 15% 旧 `sft_medfull/data/sft_med_full_train.jsonl` 采样（352 条），防止灾难性遗忘。

## 训练配置

| 项 | 值 | 说明 |
|---|---|---|
| 基座 | `sft_medfull/merged_model` | 已合并 med-full LoRA 的完整模型 |
| LoRA r/alpha | 32 / 64 | 比原 medfull (64/128) 减半，保守增量 |
| 学习率 | 5e-6 | 比原 medfull (1e-5) 减半 |
| Epoch | 2 | PoC 只跑 2 epoch |
| Batch | 4 × 梯度累积 4（有效 16） | 同原 medfull |
| 早停 | patience=3, threshold=0.01 | dev loss 连续 3 次无改善即停 |
| 硬件 | 单卡 48GB | 预计 1-2 小时 |

## 用法

```bash
# 一键流程（训练 + 评估）
bash sft_medfull_drug_v2/run.sh 0

# 只评估（跳过训练）
bash sft_medfull_drug_v2/run.sh 0 --skip-train

# 仅检查数据加载
bash sft_medfull_drug_v2/run.sh 0 --dry-run

# 单独训练
python sft_medfull_drug_v2/train/sft_train.py \
    --config sft_medfull_drug_v2/configs/lora_drug_poc.yaml --gpu 0

# 单独评估
python sft_medfull_drug_v2/eval/eval_gold_testset.py \
    --config sft_medfull_drug_v2/configs/lora_drug_poc.yaml \
    --adapter sft_medfull_drug_v2/checkpoints/hy-mt2-7b-lora-drug-poc/adapter \
    --tag lora-drug-poc --gpu 0
```

## 评估指标

### 整体评估
- **测试集**: `sft_medfull/data/gold_testset_60papers.jsonl` (641 块)
- **指标**: BLEU (zh char-level), chrF, exact-match rate, length ratio
- **通过标准**: 整体 BLEU 下降 ≤ 0.5 分（相比 base-medfull）

### 药名子集评估（当前覆盖率低）
- **测试集**: `data/gold_testset_60papers_drug_subset.jsonl` (7 块)
- **问题**: 评测集里的现代肿瘤药（pembrolizumab, bevacizumab 等）不在 NMPA 术语库中
- **临时方案**: 人工抽检含药名的块，对比 base vs LoRA 输出
- **全量版改进**: 从原始 InfoXmed_drugs JSON 挖掘更多现代药品名，或引入 UMLS/MeSH 补充

## 已知问题

1. **药名子集覆盖率低**: 60 篇评测集只有 7 块匹配到术语库药名（1.1%），因为：
   - 术语库主要是中文 NMPA 官方药品名（带剂型）
   - 评测集用的是国际通用名（pembrolizumab, bevacizumab 等）
   - 这些现代肿瘤药可能不在 NMPA 数据库中，或命名不同

2. **上下文句型单一**: PoC 只用 4 种固定句型，可能过拟合。全量版需要：
   - 从真实文献中 grep 含药名的段落
   - 或用 LLM 生成更多样化的上下文

3. **术语库质量**: `terms_global_clean.jsonl` 已修复 O→0 OCR 错误，但仍有少量数据质量问题（如 `---` 占位符）。全量版需要更严格的清洗。

## 下一步（PoC 通过后）

1. **扩大药名覆盖**: 从原始 `InfoXmed_drugs/` 三个 JSON 文件（700 万条）挖掘更多药名，目标 5-8 万条
2. **增加上下文多样性**: 从 NEJM/PMC 语料中 grep 含药名段落，或用 LLM 生成
3. **扩充训练集**: 目标 8-15 万条 SFT 对
4. **引入现代药品**: 补充 UMLS/MeSH 中的国际通用名（pembrolizumab 等）
5. **DPO 阶段**: 如果 SFT 后仍有"术语用法/搭配"错误，上 DPO 微调

## 相关文档

- `../sft_medfull/README.md`: 基座模型 med-full 配方的完整说明
- `../sft_medfull/merged_model/README.md`: 基座模型卡（评测数字、API 对比）
- `../data/processed/terminologies/`: 术语库文件说明
