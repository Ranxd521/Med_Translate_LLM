#!/usr/bin/env python3
"""Merge new drug-focused terminology with production broad terminology.

Strategy (方案A):
1. New file (data/terminologies/terminologies/terms_all_cleaned.jsonl, 18,308 drug terms)
   takes PRIORITY — base names more faithful, authoritative NMPA/CDE source.
2. Add production-unique terms (diseases/procedures/chemicals not in new file).
3. For overlap, new file's translation wins (base names).

Output: datasets/terminologies/terms_merged.jsonl

Usage:
    python sft_medfull_drug_v2/train/merge_terminology.py
"""
import json
from pathlib import Path

NEW = Path("/workspace/Ranxd/data/terminologies/terminologies/terms_all_cleaned.jsonl")
PROD = Path("/workspace/Ranxd/datasets/terminologies/terms_all_cleaned.jsonl")
OUTPUT = Path("/workspace/Ranxd/datasets/terminologies/terms_merged.jsonl")


def load(path):
    """Load as dict en_lower -> record (preserve first occurrence)."""
    g = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            en = (d.get('source_term') or '').strip()
            zh = (d.get('target_term') or '').strip()
            if not en or not zh:
                continue
            key = en.lower()
            if key not in g:
                g[key] = {'en': en, 'zh': zh, 'src': d.get('source_file', '?')}
    return g


def main():
    print("[1/3] 加载术语库...")
    new = load(NEW)
    prod = load(PROD)
    print(f"  新文件(药品): {len(new):,} 条")
    print(f"  生产文件(广覆盖): {len(prod):,} 条")

    print("\n[2/3] 合并 (新文件药名优先 + 生产独有补充)...")
    merged = {}
    # 1. 新文件全部加入 (最高优先级)
    for k, v in new.items():
        merged[k] = {**v, 'origin': 'new_drug'}
    # 2. 生产独有的加入 (新文件没有的)
    added_from_prod = 0
    for k, v in prod.items():
        if k not in merged:
            merged[k] = {**v, 'origin': 'prod_broad'}
            added_from_prod += 1
    overlap = len(new) + len(prod) - len(merged)
    print(f"  新文件贡献: {len(new):,} 条 (药名优先)")
    print(f"  生产独有补充: {added_from_prod:,} 条 (疾病/检查/化学等)")
    print(f"  重叠(用新文件译名): {overlap:,} 条")
    print(f"  合并总计: {len(merged):,} 条")

    print(f"\n[3/3] 写入 {OUTPUT}...")
    with OUTPUT.open('w', encoding='utf-8') as f:
        for i, (k, v) in enumerate(merged.items(), 1):
            record = {
                'term_id': f'MERGED-{i:07d}',
                'source_term': v['en'],
                'target_term': v['zh'],
                'source_lang': 'en',
                'target_lang': 'zh',
                'source_file': v['src'],
                'merge_origin': v['origin'],
                'status': 'merged',
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    print(f"  写入 {len(merged):,} 条, {OUTPUT.stat().st_size/1024/1024:.1f} MB")

    # 验证关键药名用基础名(新文件风格)
    print("\n== 关键药名验证 (应为基础名,无剂型后缀) ==")
    for drug in ['pembrolizumab', 'bevacizumab', 'osimertinib', 'imatinib', 'gefitinib']:
        if drug in merged:
            print(f"  ✓ {drug} → {merged[drug]['zh']} (来自 {merged[drug]['origin']})")
        else:
            print(f"  ✗ {drug} 缺失")


if __name__ == '__main__':
    main()
