#!/usr/bin/env python3
"""Fair terminology-accuracy comparison across glossary variants on NEJM-50.

Uses a FIXED reference glossary (merged, most comprehensive) to extract terms
from source, then checks how correctly each variant translated them.
This ensures fair comparison (same reference terms, different outputs).

Usage:
    python sft_medfull_drug_v2/eval/compare_term_accuracy.py
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, '/workspace/Ranxd/translate/pipeline')

# Fixed reference glossary for term extraction (merged = most comprehensive)
REF_GLOSSARY = '/workspace/Ranxd/datasets/terminologies/terms_merged.jsonl'

PRED_DIR = Path('sft_medfull_drug_v2/results/predictions')
VARIANTS = {
    'base(无术语)': 'nejm50-base.jsonl',
    '生产(清洗62k)': 'nejm50-glossary-cleaned.jsonl',
    '新文件(药品20k)': 'nejm50-new-only.jsonl',
    '合并(66k)': 'nejm50-merged.jsonl',
}

KEY_DRUGS = ['pembrolizumab', 'bevacizumab', 'ibrutinib', 'nivolumab', 'crizotinib',
             'zanubrutinib', 'osimertinib', 'imatinib', 'gefitinib', 'alectinib',
             'enoxaparin', 'propranolol', 'rituximab', 'tocilizumab', 'lorlatinib']

FORM_SUFFIXES = ['注射液', '胶囊', '片', '颗粒', '口服液', '滴剂', '软膏', '乳膏', '栓', '滴眼液', '分散片', '缓释片']


def load_ref_glossary():
    """Load reference glossary + build matcher (reuse glossary.py logic via env)."""
    import os
    os.environ['TERMS_GLOSSARY_PATH'] = REF_GLOSSARY
    import importlib
    import glossary
    importlib.reload(glossary)
    return glossary


def load_preds(path):
    preds = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            key = (d['pmid'], d['chunk_id'])
            hyp = d.get('hyp') or d.get('pred', '')
            preds[key] = {'src': d['src'], 'gold': d['gold'], 'hyp': hyp}
    return preds


def term_correct(zh_expected, hyp_text):
    """Check if expected translation appears (with partial match for formulation suffix)."""
    if zh_expected in hyp_text:
        return True
    core = zh_expected
    for suf in FORM_SUFFIXES:
        if core.endswith(suf) and len(core) > len(suf):
            core = core[:-len(suf)]
            break
    return core and core != zh_expected and core in hyp_text


def categorize(zh):
    if any(w in zh for w in ['单抗', '替尼', '毒素', '霉素', '沙星', '普利', '地平', '胶囊', '注射液', '片', '颗粒']):
        return 'drug'
    if any(w in zh for w in ['炎', '癌', '瘤', '病', '症']):
        return 'disease'
    if any(w in zh for w in ['检查', '检测', '测定', '分析']):
        return 'procedure'
    return 'other'


def main():
    print("=" * 95)
    print("术语准确度公平对比 (统一参考术语库: merged 66k) — NEJM-50")
    print("=" * 95)

    glossary = load_ref_glossary()
    ref = glossary.load_glossary()
    print(f"\n参考术语库: {len(ref):,} 条 (用于从源文提取术语)")

    # Pre-extract reference terms per chunk (same for all variants)
    print("提取每块的参考术语...")
    base_preds = load_preds(PRED_DIR / VARIANTS['base(无术语)'])
    chunk_terms = {}
    for key, data in base_preds.items():
        matched = glossary.match_terms(data['src'], top_k=100)
        if matched:
            chunk_terms[key] = dict(matched)
    print(f"  {len(chunk_terms)} 块含参考术语")

    # Evaluate each variant
    results = {}
    for label, fname in VARIANTS.items():
        path = PRED_DIR / fname
        if not path.exists():
            print(f"  ⚠️ {label}: 预测文件缺失")
            continue
        preds = load_preds(path)
        total = correct = 0
        cat_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
        drug_hits = defaultdict(lambda: {'total': 0, 'correct': 0})

        for key, terms in chunk_terms.items():
            if key not in preds:
                continue
            hyp = preds[key]['hyp']
            for en, zh in terms.items():
                total += 1
                ok = term_correct(zh, hyp)
                correct += ok
                cat = categorize(zh)
                cat_stats[cat]['total'] += 1
                cat_stats[cat]['correct'] += ok
                # key drug tracking
                for kd in KEY_DRUGS:
                    if en == kd or en.startswith(kd + ' '):
                        drug_hits[kd]['total'] += 1
                        drug_hits[kd]['correct'] += ok

        results[label] = {
            'total': total, 'correct': correct,
            'recall': correct / total if total else 0,
            'cat_stats': dict(cat_stats), 'drug_hits': dict(drug_hits),
        }

    # Print comparison
    print(f"\n{'变体':<18}{'总术语':>9}{'正确':>9}{'召回率':>10}{'药品准确度':>14}{'疾病':>10}{'检查':>10}")
    print("-" * 95)
    for label, r in results.items():
        cs = r['cat_stats']
        drug = cs.get('drug', {'total': 0, 'correct': 0})
        dis = cs.get('disease', {'total': 0, 'correct': 0})
        proc = cs.get('procedure', {'total': 0, 'correct': 0})
        drug_acc = drug['correct'] / drug['total'] if drug['total'] else 0
        dis_acc = dis['correct'] / dis['total'] if dis['total'] else 0
        proc_acc = proc['correct'] / proc['total'] if proc['total'] else 0
        print(f"{label:<18}{r['total']:>9,}{r['correct']:>9,}{r['recall']:>9.1%}"
              f"{drug_acc:>13.1%}{dis_acc:>10.1%}{proc_acc:>10.1%}")

    # Key drug detail
    print(f"\n== 关键药名命中 (各变体) ==")
    print(f"{'药名':<16}", end="")
    for label in results:
        print(f"{label:>16}", end="")
    print()
    print("-" * 95)
    for kd in KEY_DRUGS:
        print(f"{kd:<16}", end="")
        for label, r in results.items():
            dh = r['drug_hits'].get(kd, {'total': 0, 'correct': 0})
            if dh['total']:
                print(f"{dh['correct']}/{dh['total']}".rjust(16), end="")
            else:
                print(f"{'—'.rjust(16)}", end="")
        print()

    # Save
    out = Path('sft_medfull_drug_v2/results/term_accuracy_variant_comparison.json')
    with out.open('w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[save] {out}")
    print("=" * 95)


if __name__ == '__main__':
    main()
