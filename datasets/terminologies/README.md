# 处理后的药品/医学术语数据集

推理时术语注入与规则音译所用的**处理后**术语库（原始 InfoXmed/UMLS/MeSH/SNOMED  dumps 不在仓库内）。
每行一个 JSON 对象，核心字段：`source_term`（英文，小写）、`target_term`（中文译名）。

| 文件 | 条数 | 大小 | 用途 |
|---|---|---|---|
| `terms_all_cleaned.jsonl` | 60,487 | 13M | **生产运行时核心术语库**（清洗去重后）。`table_rebuild.py` / `glossary.py` 默认加载它做术语注入。 |
| `terms_merged.jsonl` | 64,295 | 16M | 合并版（新药品文件 18,308 + 生产唯一 45,987）。**评测最优**（NEJM-50 BLEU 51.49），也是规则音译 `drug_transliteration_v3.py` 的挖掘语料。尚未上线。 |
| `terms_infoxmed_pi_drug.jsonl` | 5,613 | 2.2M | 从 InfoXmed PI 药名信息提取的**基础药名**（去剂型），合并时的药品优先来源。 |
| `terms_literature_extracted.merged.jsonl` | 2,438 | 176K | 从医学文献抽取并合并的术语，`glossary.py` 的 `EXTRACTED` 补充源。 |

## 清洗/构建脚本

- `sft_medfull_drug_v2/train/clean_terminology.py` — 清洗去重（删 deprecated、删 UMLS 原子术语、修标点/空格、按优先级去重）→ `terms_all_cleaned.jsonl`
- `sft_medfull_drug_v2/train/extract_pi_drug_terms.py` — 从 PI 药名提取基础药名 → `terms_infoxmed_pi_drug.jsonl`
- `sft_medfull_drug_v2/train/merge_terminology.py` — 合并新药品文件 + 生产库 → `terms_merged.jsonl`
- `sft_medfull_drug_v2/train/drug_transliteration_v3.py` — 从 `terms_merged.jsonl` 挖掘 INN 词干 + 音节表 → `results/transliteration/*_v3.json`

## 部署时的落位

生产服务器上，运行时术语库放在 `terminologies/terms_all_cleaned.jsonl`（与 `table_rebuild.py` 同级或按 `TERMS_GLOSSARY_PATH` 指定）；音译数据 `stem_rules_v3.json` / `syllable_table_v3.json` 同目录放置。
