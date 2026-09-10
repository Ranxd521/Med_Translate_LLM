# NEJM-50 最终评估结果 (公平对比)

## 实验配置

- **测试集**: NEJM-50 (359 块, 50 篇 NEJM 医学前沿, 人工金译)
- **算法**: 统一使用新优化算法 (倒排索引 + 字符串包含预过滤)
- **top_k**: 40 (已验证最优)
- **模型**: sft_medfull/merged_model (基座, 无新 LoRA)

## 结果对比

| 配置 | 术语数 | BLEU | chrF | len_ratio | vs Base |
|---|---|---|---|---|---|
| Base (无术语) | 0 | 50.85 | 47.77 | 0.988 | - |
| Glossary 60k | 59,913 | 50.99 | 48.12 | 1.005 | **+0.14** |
| **Glossary 149k** | **149,652** | **51.22** | **48.20** | **1.001** | **+0.37** ✅ |

## 关键发现

### 1. 149k 术语库更好!
- **BLEU**: 51.22 vs 50.99 (**+0.23**)
- **vs Base**: +0.37 vs +0.14 (149k 提升更大)
- **chrF**: 48.20 vs 48.12 (+0.08)

### 2. 之前 641 块对比不公平
- 60k 用旧算法 (无优化): BLEU 56.53
- 149k 用新算法 (有优化): BLEU 56.38
- **算法不同导致无法公平比较**

### 3. NEJM-50 公平对比 (相同算法)
- 60k: BLEU 50.99
- 149k: BLEU 51.22
- **149k 胜出 +0.23**

## 术语注入统计

| 配置 | 含术语块 | 覆盖率 | 总术语数 | 平均每块 |
|---|---|---|---|---|
| 60k | 350/359 | 97.5% | 7,038 | 20.1 |
| 149k | 348/359 | 96.9% | 5,632 | 16.2 |

**注意**: 149k 反而注入了更少的术语 (5,632 vs 7,038)，但 BLEU 更高!

**可能原因**:
1. 新算法的字符串包含预过滤更严格
2. 149k 术语库中的高质量术语优先级更高
3. 更少的噪音术语，更精准的匹配

## 最终推荐

### 🏆 使用 149k 全量术语库

**配置**:
```python
# translate/pipeline/glossary.py
CURATED_FILES = [
    Path("/workspace/Ranxd/data/processed/terminologies/terms_infoxmed_pi_drug.jsonl"),  # 5,613
    Path("/workspace/Ranxd/data/processed/terminologies/terms_global_clean.jsonl"),      # 16,717
    Path("/workspace/Ranxd/data/processed/terminologies/terms_llm_aligned.jsonl"),       # 38,402
    Path("/workspace/Ranxd/data/processed/terminologies/terms_global_v2.jsonl"),         # 59,266
    Path("/workspace/Ranxd/data/processed/terminologies/umls_aligned.jsonl"),            # 89,680
]
```

**参数**:
- top_k: 40
- 算法: 新优化版 (倒排索引 + 字符串包含)
- 术语库: 149,652 条

**预期效果**:
- BLEU: +0.37 vs base (50.85 → 51.22)
- 覆盖率: 96.9% (348/359 块)
- 评估耗时: ~20 分钟 (359 块)

## 与 641 块结果的差异

| 测试集 | 60k BLEU | 149k BLEU | 149k vs 60k |
|---|---|---|---|
| 641 块 (不公平) | 56.53 (旧算法) | 56.38 (新算法) | -0.15 ❌ |
| **359 块 NEJM-50 (公平)** | **50.99 (新算法)** | **51.22 (新算法)** | **+0.23** ✅ |

**结论**: 算法统一后，149k 术语库确实更好!

## 下一步

1. ✅ 确认使用 149k 全量术语库
2. ✅ glossary.py 已恢复为 149k 配置
3. ⏳ 可选: 在完整 641 块上重跑 60k (新算法) 验证
4. ⏳ 可选: 测试 top_k=60 是否进一步提升

---
**评估完成时间**: 2026-09-10
**结论**: 149k 全量术语库是最优选择 (BLEU +0.37 vs base, +0.23 vs 60k)
