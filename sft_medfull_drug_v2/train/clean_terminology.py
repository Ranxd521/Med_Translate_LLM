#!/usr/bin/env python3
"""Clean terminology files and build a unified cleaned glossary.

Cleaning rules:
1. Remove UMLS atomic terms (3+ colons, e.g., "Viscosity:Visc:Pt:Bld:Qn")
2. Remove deprecated terms
3. Fix Chinese punctuation in English terms (，→, 。→.)
4. Normalize whitespace (collapse multiple spaces)
5. Deduplicate (first occurrence wins, files in priority order)

Output: terms_all_cleaned.jsonl (single unified file)

Usage:
    python sft_medfull_drug_v2/train/clean_terminology.py
"""
import json
import re
from pathlib import Path

TERM_DIR = Path("/workspace/Ranxd/data/processed/terminologies")  # 源文件目录(保持不变)
OUTPUT = Path("/workspace/Ranxd/datasets/terminologies/terms_all_cleaned.jsonl")  # 输出到统一 datasets/

# Source files in priority order (earlier = higher priority for dedup)
SOURCE_FILES = [
    "terms_infoxmed_pi_drug.jsonl",   # 5,613 基础药名 (最高优先级)
    "terms_global_clean.jsonl",       # 16,717 NMPA 官方药名
    "terms_llm_aligned.jsonl",        # 38,402 LLM 对齐
    "terms_global_v2.jsonl",          # 59,266 更新版
    "umls_aligned.jsonl",             # 89,680 UMLS (大部分会被清洗掉)
]

# UMLS attribute codes that indicate atomic terms
UMLS_ATOMIC_RE = re.compile(r':[A-Za-z/+]{2,10}:')  # e.g., ":Visc:", ":Pt:", ":Qn"

def is_umls_atomic(en: str) -> bool:
    """Detect UMLS atomic terms like 'Viscosity:Visc:Pt:Bld:Qn'."""
    if en.count(':') < 3:
        return False
    # Check for UMLS attribute pattern (short codes between colons)
    parts = en.split(':')
    short_codes = sum(1 for p in parts if 1 <= len(p.strip()) <= 10 and p.strip().isalpha())
    return short_codes >= 2

def is_deprecated(en: str) -> bool:
    """Detect deprecated terms."""
    return en.lower().startswith('deprecated') or 'deprecated' in en.lower()[:20]

def fix_punctuation(en: str) -> str:
    """Fix Chinese punctuation in English terms."""
    en = en.replace('，', ', ').replace('。', '. ')
    en = en.replace('（', ' (').replace('）', ') ')
    return en

def normalize_whitespace(en: str) -> str:
    """Collapse multiple spaces into one, and strip literal escape sequences.

    修复: terms_llm_aligned 里有 4,319 条译名带字面 '\\n' (反斜杠+n 两个字符) 前缀,
    如 '\\n肝脏'。这不是真实换行符, re.sub(r'\\s+') 抓不到, 需先按字面文本替换掉。
    """
    # 先去掉字面转义序列 (反斜杠 + n/t/r), 用 chr(92) 避免源码歧义
    bs = chr(92)
    en = en.replace(bs + 'n', ' ').replace(bs + 't', ' ').replace(bs + 'r', ' ')
    # 再合并真实空白并去首尾
    return re.sub(r'\s+', ' ', en).strip()

def is_scientific_notation(en: str) -> bool:
    """Keep legitimate scientific notation with colons (e.g., 'O157:H7', 'C22:0', '1,4,[5],12:i:-')."""
    # Patterns like O157:H7 (E. coli serotype), C22:0 (fatty acid), vitamin B12:x
    if re.search(r'[A-Za-z]\d+:\d*[A-Za-z]?\d*', en):
        return True
    # Salmonella serotype notation
    if 'salmonella' in en.lower() and ':' in en:
        return True
    return False

def clean_term(en: str, zh: str) -> tuple[str, str] | None:
    """Clean a single term. Returns (cleaned_en, cleaned_zh) or None if should be removed."""
    if not en or not zh:
        return None
    
    # Rule 1: Remove deprecated
    if is_deprecated(en):
        return None
    
    # Rule 2: Remove UMLS atomic terms (but keep scientific notation)
    if is_umls_atomic(en) and not is_scientific_notation(en):
        return None
    
    # Rule 3: Fix punctuation
    en = fix_punctuation(en)
    
    # Rule 4: Normalize whitespace
    en = normalize_whitespace(en)
    zh = normalize_whitespace(zh)
    
    # Final validation
    if len(en) < 2 or len(zh) < 1:
        return None
    
    return en, zh

def main():
    print("=" * 80)
    print("术语库清洗")
    print("=" * 80)
    
    seen_en = {}  # en_lower -> (en, zh, source_file)
    stats = {
        'total_read': 0,
        'removed_deprecated': 0,
        'removed_umls_atomic': 0,
        'removed_invalid': 0,
        'fixed_punctuation': 0,
        'fixed_whitespace': 0,
        'duplicates': 0,
        'kept': 0,
    }
    per_file_stats = {}
    
    for fname in SOURCE_FILES:
        path = TERM_DIR / fname
        if not path.exists():
            print(f"\n⚠️ {fname}: 文件不存在，跳过")
            continue
        
        file_stats = {'read': 0, 'kept': 0, 'removed': 0}
        print(f"\n处理 {fname}...")
        
        with path.open(encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                en_raw = (d.get('source_term') or '').strip()
                zh_raw = (d.get('target_term') or '').strip()
                stats['total_read'] += 1
                file_stats['read'] += 1
                
                # Track fixes
                if '，' in en_raw or '。' in en_raw:
                    stats['fixed_punctuation'] += 1
                if '  ' in en_raw:
                    stats['fixed_whitespace'] += 1
                
                # Check removal reasons (for stats)
                if is_deprecated(en_raw):
                    stats['removed_deprecated'] += 1
                    file_stats['removed'] += 1
                    continue
                if is_umls_atomic(en_raw) and not is_scientific_notation(en_raw):
                    stats['removed_umls_atomic'] += 1
                    file_stats['removed'] += 1
                    continue
                
                # Clean
                cleaned = clean_term(en_raw, zh_raw)
                if cleaned is None:
                    stats['removed_invalid'] += 1
                    file_stats['removed'] += 1
                    continue
                
                en, zh = cleaned
                en_lower = en.lower()
                
                # Dedup (first occurrence wins)
                if en_lower in seen_en:
                    stats['duplicates'] += 1
                    file_stats['removed'] += 1
                    continue
                
                seen_en[en_lower] = (en, zh, fname)
                stats['kept'] += 1
                file_stats['kept'] += 1
        
        per_file_stats[fname] = file_stats
        print(f"  读取: {file_stats['read']:,} | 保留: {file_stats['kept']:,} | 移除: {file_stats['removed']:,}")
    
    # Write output
    print(f"\n写入 {OUTPUT}...")
    with OUTPUT.open('w', encoding='utf-8') as f:
        for i, (en_lower, (en, zh, src)) in enumerate(seen_en.items(), 1):
            record = {
                'term_id': f'CLEAN-{i:07d}',
                'source_term': en,
                'target_term': zh,
                'source_lang': 'en',
                'target_lang': 'zh',
                'source_file': src,
                'status': 'cleaned',
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    
    # Summary
    print("\n" + "=" * 80)
    print("清洗统计")
    print("=" * 80)
    print(f"读取总数:         {stats['total_read']:,}")
    print(f"移除 deprecated:  {stats['removed_deprecated']:,}")
    print(f"移除 UMLS 原子:   {stats['removed_umls_atomic']:,}")
    print(f"移除无效:         {stats['removed_invalid']:,}")
    print(f"去重:             {stats['duplicates']:,}")
    print(f"修复标点:         {stats['fixed_punctuation']:,}")
    print(f"修复空格:         {stats['fixed_whitespace']:,}")
    print(f"最终保留:         {stats['kept']:,}")
    print(f"\n输出: {OUTPUT}")
    print(f"大小: {OUTPUT.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Verify key drugs still present
    print("\n== 关键药名验证 ==")
    key_drugs = ['pembrolizumab', 'bevacizumab', 'ibrutinib', 'nivolumab', 'zanubrutinib', 'aspirin', 'metformin']
    for drug in key_drugs:
        if drug in seen_en:
            en, zh, src = seen_en[drug]
            print(f"  ✓ {drug} → {zh} (from {src})")
        else:
            print(f"  ✗ {drug} NOT FOUND")

if __name__ == '__main__':
    main()
