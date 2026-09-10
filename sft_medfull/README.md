# sft_medfull — HY-MT2-7B 医学翻译 med-full 配方 LoRA 微调

## 项目简介

本项目在腾讯混元翻译大模型 **HY-MT2-7B** 上做 LoRA 监督微调，目标是**医学文献英译中全文翻译**。
"med-full 配方"指 95,089 条大规模混合训练语料：NEJM 专业人工译文（ParaMed）+ NEJM 全文块级语料 +
PMC 摘要 + 100 篇文献盲评金译 + UN/News 通用保底（~18%），兼顾医学专业度、全文段落形态与通用能力保持。

配套构建了 **60 篇 / 641 块无泄漏全文评测集**（282 块 API 共识金译 + 359 块 NEJM 专业人工金译），
并与 4 家商用 API（deepseek/qwen/kimi/zhipu）及姊妹配方 lora-literature 做统一口径对比。

**核心结果**（详见 `merged_model/README.md` 模型卡）：

| 口径 | 结果 |
|---|---|
| 60 篇全量（641 块） | BLEU 56.41（基座 40.49，**+39.3%**），COMET 0.8893，超 kimi/智谱、与 qwen/deepseek 差 ~1 分 |
| NEJM-50 人工金译（359 块） | BLEU **50.92 全场第一**，超全部 4 家 API 5+ 分 |
| 对比 lora-literature | 扩大评测集后全面反超（56.41 vs 55.70；人工金译子集 50.92 vs 48.34） |

## 目录结构

```
sft_medfull/
├── README.md                     # 本文件
├── run.sh                        # 一键流程: 训练 -> base 评估 -> LoRA 评估
├── merge_medfull.py              # 合并 LoRA adapter 到完整模型 -> merged_model/
│
├── configs/                      # 超参配置
│   ├── lora_medfull.yaml         #   训练 + 20 篇评估配置（实际训练用）
│   └── lora_medfull_60papers.yaml#   60 篇扩展评估集配置（仅评估）
│
├── data/                         # 训练/验证/测试数据
│   ├── sft_med_full_train.jsonl  #   训练集 95,089 条
│   ├── sft_med_full_dev.jsonl    #   验证集 10,565 条（早停依据）
│   ├── gold_testset_20papers.jsonl#  早期评测集: 20 篇 / 339 块
│   └── gold_testset_60papers.jsonl#  现行评测集: 60 篇 / 641 块（8-gram 审计零泄漏）
│
├── train/
│   └── sft_train.py              # LoRA SFT 训练（chat template 渲染 + prompt 段 loss 掩码 + 早停）
│
├── eval/                         # 评估脚本
│   ├── eval_gold_testset.py      #   单模型生成评估: BLEU/chrF/EM/长度比 + 分论文明细
│   ├── unified_comparison.py     #   7 系统统一对比（API + 3 模型, 支持 --subset all/nejm/loo5）
│   ├── comet_eval.py             #   COMET（全量测试集口径）
│   ├── comet_api_comparison.py   #   COMET（loo5 子集 API 对比口径）
│   └── translate_nejm_api.py     #   用 4 家 API 为测试论文补译（已译块自动跳过）
│
├── checkpoints/hy-mt2-7b-lora-medfull/
│   ├── adapter/                  # 最终 LoRA adapter（早停最优 checkpoint 回载后保存）
│   └── checkpoint-{13000,14000}/ # 训练中间检查点（save_total_limit=2）
│
├── merged_model/                 # LoRA 合并后的完整模型（~15GB, bf16 safetensors）
│   └── README.md                 #   ★ 模型卡: 完整评测结果/对比/快速开始
│
├── results/                      # 20 篇集（339 块）评估产物: predictions/ + metrics/
├── results_60papers/             # 60 篇集（641 块）评估产物
│   ├── predictions/              #   {base,lora-medfull,lora-literature}.jsonl 生成译文
│   └── metrics/                  #   unified_comparison{,_nejm}.json + 分论文明细
│
└── *.log                         # 各阶段运行日志（train_run / eval60_* / merge 等）
```

## 数据

- **训练/验证**：`data/sft_med_full_{train,dev}.jsonl`（95,089 / 10,565 条）
  - 配方：ParaMed 54,445 + NEJM 块级 12,481 + PMC 摘要 8,977 + 100 篇文献金译 1,796 + UN 8,682 + News 8,708
  - 构建脚本：`train/data_prep/build_sft_full.py`（仓库根目录下），完整分析见 `/workspace/Ranxd/数据集报告.md`
- **测试（现行）**：`data/gold_testset_60papers.jsonl`（60 篇 / 641 块）
  - 10 篇 loo5（API 共识金译，282 块）+ 50 篇 NEJM 医学前沿（专业人工金译，359 块）
  - 防泄漏：评测论文文档级排除于训练外（holdout 名单 50 DOI），新增 40 篇经块级 8-gram 审计（拦截 3 篇重叠）+ 全局复检零泄漏；构建脚本 `NEJM_crawl/build_60papers_testset.py`

## 用法

```bash
# 训练 + 评估一键流（20 篇集口径）
bash sft_medfull/run.sh 0                  # 训练 -> base 评估 -> LoRA 评估
bash sft_medfull/run.sh 0 --skip-train     # 只评估（复评/断点）
bash sft_medfull/run.sh 0 --resume         # 从最新 checkpoint 断点续训
bash sft_medfull/run.sh 0 --dry-run        # 仅检查数据加载

# 合并 adapter 为完整模型
python sft_medfull/merge_medfull.py

# 60 篇扩展评估（base 省略 --adapter）
python sft_medfull/eval/eval_gold_testset.py \
    --config sft_medfull/configs/lora_medfull_60papers.yaml \
    --adapter sft_medfull/checkpoints/hy-mt2-7b-lora-medfull/adapter \
    --tag lora-medfull --gpu 0

# 7 系统统一对比（4 API + base + 两个微调模型）
python sft_medfull/eval/unified_comparison.py \
    --testset sft_medfull/data/gold_testset_60papers.jsonl \
    --results-dir sft_medfull/results_60papers --subset all   # 或 --subset nejm

# 为新测试论文补 4 家 API 译文
python sft_medfull/eval/translate_nejm_api.py \
    --testset sft_medfull/data/gold_testset_60papers.jsonl
```

## 关键超参

| 项 | 值 |
|---|---|
| 微调方法 | LoRA r=64 alpha=128 dropout=0.05（q/k/v/o_proj，54.5M / 0.72%） |
| 学习率 | 1e-5，cosine，3% warmup |
| Batch | 4 × 梯度累积 4（有效 16），max_len 2048 |
| 训练策略 | 计划 5 epoch，dev loss 早停（patience=3），实际 2.36 epoch / 14,000 步收敛 |
| 精度 / 其他 | bf16，gradient checkpointing，prompt 段 loss 掩码 |
| 硬件 / 时长 | 单卡 48GB，约 5.8 小时 |

## 相关文档

- `merged_model/README.md`：**模型卡**（完整评测数字、API 对比、指标定义与解读、快速开始代码）
- `../sft_literature/`：姊妹配方（27,639 条语料）的训练与评估
- `../NEJM_crawl/`：NEJM 医学前沿双语语料爬取与评测集构建
