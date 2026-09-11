# 药品术语翻译优化 — 最终报告

**项目**: sft_medfull_drug_v2  
**时间**: 2026-09-08 ~ 2026-09-10  
**结论**: ✅ 术语注入方案成功，清洗后术语库已部署

---

## 一、问题背景

用户反馈 sft_medfull 模型（HY-MT2-7B LoRA 微调，NEJM-50 BLEU 50.92）在**专业术语特别是药品名翻译上不准确**。

### 初始诊断

1. **InfoXmed_drugs 数据未被使用**：`data/terminologies/InfoXmed_drugs/` 下 700 万条药品数据（infobank_pi_drug_name_info.json 59万条中英对照）从未进入训练或推理流程。
2. **glossary.py 路径失效**：术语注入模块引用的 `sft_v4_base_HY/data/terminologies/` 路径已不存在（死代码）。
3. **现代肿瘤药缺失**：评测集高频药名（pembrolizumab 97次、bevacizumab 87次、ibrutinib 68次）不在原术语库中。

---

## 二、方案探索历程

### 方案 B/C: LoRA 增量训练 (PoC) — ❌ 失败

- **数据**: 500 药名 × 4 上下文句型 = 2,000 条 + 15% 旧数据 = 2,352 条
- **配置**: 基座 merged_model, LoRA r=32 alpha=64, lr=5e-6, 2 epoch
- **结果** (641块): BLEU 56.43 → 56.14 (**-0.29**), chrF -1.03, EM -10%
- **失败原因**:
  1. 训练-测试不匹配（训练用 NMPA 中文名，测试用国际通用名）
  2. 合成上下文句型太假，与真实文献分布差距大
  3. 药名子集覆盖率仅 1.1%

### 方案 A: 推理时术语注入 — ✅ 成功

- **原理**: 推理时匹配源文术语，注入 prompt 强制模型使用指定译名
- **结果**: BLEU 提升，药名修复率 20.3%，零训练成本

---

## 三、术语库建设

### 数据源与清洗

| 源文件 | 原始条数 | 清洗后 | 说明 |
|---|---|---|---|
| terms_infoxmed_pi_drug | 5,613 | 5,581 | **新建**: 从 infobank_pi_drug_name_info.json 提取基础药名(去剂型) |
| terms_global_clean | 16,718 | 12,202 | NMPA 官方药名 (已修复 O→0 OCR 错误) |
| terms_llm_aligned | 38,402 | 37,745 | LLM 对齐术语 |
| terms_global_v2 | 59,282 | 2,172 | 大部分与前面重复 |
| umls_aligned | 89,680 | 2,787 | 95% 是 UMLS 原子术语(冒号格式)，已删除 |
| **合计** | **209,695** | **60,487** | 去重后 + EXTRACTED 文献术语 = **62,619** |

### 清洗规则 (clean_terminology.py)

1. **删除 deprecated 术语** (5,065 条)
2. **删除 UMLS 原子术语** (82,229 条，3+ 冒号格式如 `Viscosity:Visc:Pt:Bld:Qn`)
   - 保留合法科学记号 (如 `O157:H7`, `C22:0`, 沙门氏菌血清型)
3. **修复中文标点** (828 条，`，`→`,`)
4. **修复多余空格** (4,091 条)
5. **去重** (61,914 条，按文件优先级保留首次出现)

### 关键药名覆盖验证

| 药名 | 译名 | 评测集出现次数 |
|---|---|---|
| pembrolizumab | 帕博利珠单抗注射液 | 97 |
| bevacizumab | 贝伐珠单抗注射液 | 87 |
| ibrutinib | 伊布替尼胶囊 | 68 |
| crizotinib | 克唑替尼胶囊 | 56 |
| zanubrutinib | 泽布替尼胶囊 | 53 |
| nivolumab | 纳武利尤单抗注射液 | 9 |

---

## 四、算法优化

### match_terms() 三重优化 (提速 2347x)

| 阶段 | 耗时/块 | 641块总耗时 |
|---|---|---|
| 优化前 (逐个正则) | 7.094s | 75.8 分钟 |
| **优化后** | **0.003s** | **~2 秒** |

**优化手段**:
1. **倒排索引** (排除停用词 of/and/for/the): 149k → ~1-2k 候选
2. **字符串包含预过滤** (`term in text`): ~1-2k → ~10-50 候选
3. **正则验证**: 仅对 ~10-50 个最终候选做词边界正则

---

## 五、最终评估结果 (NEJM-50, 359块, 人工金译)

### 术语库规模对比 (相同算法，公平对比)

| 配置 | 术语数 | BLEU | chrF | len_ratio | vs Base |
|---|---|---|---|---|---|
| Base (无术语) | 0 | 50.85 | 47.77 | 0.988 | - |
| Glossary 60k 原始 | 59,913 | 50.99 | 48.12 | 1.005 | +0.14 |
| Glossary 149k 未清洗 | 149,652 | 51.22 | 48.20 | 1.001 | +0.37 |
| **Glossary 62k 清洗后** ✅ | **62,619** | **51.06** | **48.21** | **1.005** | **+0.21** |

### 清洗后 vs 未清洗 块级分析

- 259/359 块 (72%) 翻译发生变化
- **清洗后更好: 63 块** vs 149k 更好: 60 块 vs 相当: 136 块
- **结论**: 清洗后在更多块上获胜，BLEU 差异 (0.16) 在噪音范围内

### 术语准确度 — 两个口径（务必区分）

#### A. 生产版真实口径 ✅ (NEJM-50 359块 + 清洗版术语库) — **部署后实际效果**

| 指标 | Base | cleaned生产版 | 提升 |
|---|---|---|---|
| 术语召回率 | 71.0% | **72.6%** | +1.6% |
| 术语精确率 | 97.9% | **98.3%** | +0.4% |
| 术语 F1 | 0.823 | **0.835** | **+0.012** |
| **药品类准确度** | 77.4% (182/235) | **88.9% (209/235)** | **+11.5%** |
| 疾病类 | 70.3% | 70.3% | 0 |
| 检查类 | 46.4% | 51.8% | +5.4% |

> 数据源: `results/term_accuracy_nejm50_cleaned.json`，脚本 `eval/eval_term_accuracy_nejm50.py`

#### B. 历史口径 (641块 + 149k未清洗) — 仅参考，非生产版

| 指标 | Base | Glossary | 提升 |
|---|---|---|---|
| 术语召回率 | 49.4% | 54.7% | +5.3% |
| 术语 F1 | 0.641 | 0.689 | +0.048 |
| 药品类准确度 | 57.9% | 92.1% | +34.2% |

> **为什么两个口径数字不同**: ① 测试集不同 (NEJM-50专业人工金译 vs 641块含loo5) ② 术语库版本不同 (清洗版 vs 149k未清洗) ③ NEJM-50 的 base 基线本来就高 (药品77.4% vs 57.9%)，提升空间小。**生产真实效果以 A 口径为准。**

### 关键药名修复效果 (生产版 NEJM-50)

| 药名 | Base | cleaned生产版 |
|---|---|---|
| bevacizumab 贝伐珠单抗 | 7% (1/15) | **87% (13/15)** |
| zanubrutinib 泽布替尼 | 20% (2/10) | **100% (10/10)** |
| nivolumab 纳武利尤单抗 | 75% (3/4) | **100% (4/4)** |
| enoxaparin 依诺肝素 | 91% (10/11) | **100% (11/11)** |
| pembrolizumab/ibrutinib/crizotinib/propranolol | 100% | 100% |

---

## 六、重要经验教训

### 1. BLEU 不能准确反映术语准确度
- 149k 未清洗 BLEU 最高 (51.22)，但 60% 术语是垃圾
- 清洗后 chrF 更高、块级获胜更多，BLEU 略低
- **评估术语效果必须用专门的术语准确度指标** (召回率/精确率/F1)

### 2. 对比实验必须控制变量
- 早期 641 块对比中，60k 用旧算法、149k 用新算法，得出"149k 更差"的错误结论
- 统一算法后 NEJM-50 公平对比，结论反转
- **任何对比必须确保算法/配置完全一致**

### 3. 更多术语 ≠ 更好
- top_k 实验: 20 太差 (-0.50), 40 最优, 60 无增益 (饱和)
- 术语库实验: 149k 未清洗 vs 62k 清洗后基本等价
- **质量 > 数量，匹配算法的严格预过滤天然屏蔽了垃圾术语**

### 4. 训练不是万能的
- LoRA PoC 失败 (BLEU -0.29)，术语注入成功 (+0.21~+0.37)
- 术语对照问题用推理时注入解决，比训练更直接、更便宜、可回滚

---

## 七、最终生产配置

### glossary.py (当前生效)

```python
CURATED_FILES = [
    Path("/workspace/Ranxd/datasets/terminologies/terms_all_cleaned.jsonl"),
]
EXTRACTED = Path("/workspace/Ranxd/datasets/terminologies/terms_literature_extracted.merged.jsonl")
# top_k=40 (match_terms 默认参数)
# 算法: 倒排索引 + 字符串包含预过滤 + 正则验证
```

### 评测标准 (以后统一使用)

- **测试集**: `datasets/eval/gold_testset_nejm50.jsonl` (359 块, 50 篇 NEJM, 人工金译)
- **指标**: BLEU + chrF + 术语准确度 (eval_term_accuracy_nejm50.py)
- **基线**: Base BLEU 50.85 / 当前配置 BLEU 51.06

### 文件清单

| 文件 | 说明 |
|---|---|
| `translate/pipeline/glossary.py` | 术语注入模块 (已修复+优化, 指向 datasets/) |
| `kuangye_ai-main/table_rebuild.py` | 生产PDF翻译+方案1术语注入 (自包含) |
| `datasets/terminologies/terms_all_cleaned.jsonl` | 清洗后统一术语库 (60,487 条) ← 生产用 |
| `datasets/terminologies/terms_infoxmed_pi_drug.jsonl` | PI 基础药名 (5,613 条) |
| `datasets/terminologies/terms_literature_extracted.merged.jsonl` | 文献术语 (2,438 条) |
| `datasets/eval/gold_testset_nejm50.jsonl` | NEJM-50 评测集 (359 块) |
| `datasets/training/sft_med_full_{train,dev}.jsonl` | 训练/验证集 |
| `sft_medfull_drug_v2/train/clean_terminology.py` | 术语清洗脚本 |
| `sft_medfull_drug_v2/train/extract_pi_drug_terms.py` | PI 药名提取脚本 |
| `sft_medfull_drug_v2/eval/eval_with_glossary.py` | 术语注入评估 (支持 --top-k) |
| `sft_medfull_drug_v2/eval/eval_term_accuracy_nejm50.py` | 生产版术语准确度评估 (NEJM-50) |
| `sft_medfull_drug_v2/eval/collect_errors.py` | 错误案例收集 |
| `sft_medfull_drug_v2/FINAL_RESULTS_NEJM50.md` | NEJM-50 对比结果 |
| `sft_medfull_drug_v2/KNOWN_ISSUES.md` | 已知问题文档 |

---

## 七B、数据集整合 (datasets/ 统一目录)

实际用到的处理后数据已统一归拢到 `/workspace/Ranxd/datasets/`：

```
datasets/
├── terminologies/
│   ├── terms_all_cleaned.jsonl              60,487条 ← 运行时核心术语库(含药品)
│   ├── terms_infoxmed_pi_drug.jsonl          5,613条 ← 药物数据集(副本)
│   └── terms_literature_extracted.merged.jsonl 2,438条 ← 文献术语
├── eval/
│   └── gold_testset_nejm50.jsonl              359块 ← 评估集
└── training/
    ├── sft_med_full_train.jsonl            95,089条 ← 训练集
    └── sft_med_full_dev.jsonl              10,565条 ← 验证集
```

- 8 个代码/配置文件的引用已同步更新到新路径
- 术语源文件(5个)、原始InfoXmed数据、legacy测试集按约定未移动
- 全部验证通过: 6文件可读、生产模块加载正常、14/14配置路径有效

---

## 七C、生产部署 (cpod 服务器)

方案1 已部署到目标服务器 `cpod-1uputsfq1yna.podtcp.compshare.cn` 并验证生效。

### 部署内容

| 项 | cpod 路径 | 状态 |
|---|---|---|
| table_rebuild.py (含方案1) | `/root/Med_translate/kuangye_ai-main/` | ✅ md5一致 |
| terms_all_cleaned.jsonl | `/root/Med_translate/terminologies/` | ✅ 60,487条 |
| merged_model (模型) | `/root/Med_translate/merged_model/` | ✅ 原本就有 |

### 关键修复: start_vllm.sh 模型路径

cpod 服务原先起不来的根因: `start_vllm.sh` 的 `WORKSPACE="/workspace/Ranxd"` (本地路径)，
mt4 指向 `/workspace/Ranxd/sft_medfull/merged_model` (cpod 上不存在)。
已修复 mt4 → `/root/Med_translate/merged_model` (备份 `start_vllm.sh.bak.20260911_053224`)。

### 运行服务 (cpod, py312 环境)

| 服务 | 端口 | 状态 |
|---|---|---|
| vLLM 模型推理 | 8000 | ✅ hunyuan-mt-7b |
| 翻译微服务 | 11009 | ✅ |
| Flask 主服务 | 5000 | ✅ HTTP 200 |

### 生产端到端验证

真实PDF + 在线vLLM: `build_doc_glossary` 从静态库提取药名 (pembrolizumab/bevacizumab/ibrutinib 3/3)，
注入prompt后模型输出 "患者接受帕博利珠单抗和贝伐珠单抗治疗" — 药名按术语库正确翻译 ✅

### 回滚

```
cp /root/Med_translate/kuangye_ai-main/table_rebuild.py.bak.20260911_052637 → table_rebuild.py
cp /root/Med_translate/kuangye_ai-main/backend/start_vllm.sh.bak.20260911_053224 → start_vllm.sh
bash start_all.sh restart
```

---

## 八、后续可选优化

### 短期
1. 精清洗剩余 2,783 条 UMLS 原子术语 (当前 4.4%，影响小)
2. 在生产推理管线 (translate/pipeline) 中验证术语注入端到端效果

### 中期
1. 对齐 mesh/icd11/snomed 术语库 (102,127 条待对齐中英文)
2. 从真实文献 grep 含药名段落，构建更自然的训练数据
3. 若术语"用法/搭配"问题仍存在，用错误案例做 DPO (β=0.1, lr=5e-7, 混合 SFT loss)

### 长期
1. 向量检索式动态术语召回 (覆盖写法变体/缩写/单复数)
2. 跨文档术语一致性检查

---
**报告生成**: 2026-09-10 | **最后更新**: 2026-09-11 (补生产版NEJM-50真实指标 + datasets整合 + cpod部署)  
**状态**: ✅ 已生产部署 (cpod 服务器运行中)
