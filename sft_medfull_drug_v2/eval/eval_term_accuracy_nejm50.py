#!/usr/bin/env python3
"""Evaluate terminology accuracy for the CLEANED (production) glossary on NEJM-50.

Compares: base (no terms) vs cleaned生产版 (terms_all_cleaned.jsonl) on NEJM-50 (359 chunks).
Metrics: term recall/precision/F1, category accuracy (drug/disease/procedure), key drug names.

Usage:
    python sft_medfull_drug_v2/eval/eval_term_accuracy_nejm50.py
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, '/workspace/Ranxd/translate/pipeline')
from glossary import load_glossary, match_terms

PREDS = {
    'base (无术语)': Path('sft_medfull_drug_v2/results/predictions/nejm50-base.jsonl'),
    'cleaned生产版': Path('sft_medfull_drug_v2/results/predictions/nejm50-glossary-cleaned.jsonl'),
}

KEY_DRUGS_EN = ['pembrolizumab', 'bevacizumab', 'ibrutinib', 'nivolumab', 'crizotinib',
                'zanubrutinib', 'enoxaparin', 'propranolol', 'rituximab', 'tocilizumab']

FORM_SUFFIXES = ['注射液', '胶囊', '片', '颗粒', '口服液', '滴剂', '软膏', '乳膏', '滴眼液', '栓']


def load_preds(path):
    preds = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            key = (d['pmid'], d['chunk_id'])
            hyp = d.get('hyp') or d.get('pred', '')
            preds[key] = {'src': d['src'], 'gold': d['gold'], 'hyp': hyp}
    return preds


def check_terms(src_terms, hyp_text):
    """Check term translation accuracy with partial matching (strip formulation suffix)."""
    correct, wrong, missing = [], [], []
    for en, zh in src_terms.items():
        if zh in hyp_text:
            correct.append((en, zh))
        else:
            core = zh
            for suf in FORM_SUFFIXES:
                if core.endswith(suf) and len(core) > len(suf):
                    core = core[:-len(suf)]
                    break
            if core and core != zh and core in hyp_text:
                correct.append((en, zh))
            elif en.lower() in hyp_text.lower():
                wrong.append((en, zh, en))
            else:
                missing.append((en, zh))
    return correct, wrong, missing


def categorize(zh):
    if any(w in zh for w in ['单抗', '替尼', '毒素', '霉素', '沙星', '普利', '地平', '胶囊', '注射液', '片']):
        return 'drug'
    if any(w in zh for w in ['炎', '癌', '瘤', '病', '症']):
        return 'disease'
    if any(w in zh for w in ['检查', '检测', '测定', '分析']):
        return 'procedure'
    return 'other'


def evaluate(preds, glossary, label):
    total = correct_n = wrong_n = missing_n = 0
    drug_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    cat_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    chunks_with_terms = 0

    for key, data in preds.items():
        src_terms = {en: zh for en, zh in match_terms(data['src'], top_k=100)}
        if not src_terms:
            continue
        chunks_with_terms += 1
        total += len(src_terms)
        correct, wrong, missing = check_terms(src_terms, data['hyp'])
        correct_n += len(correct)
        wrong_n += len(wrong)
        missing_n += len(missing)

        correct_en = {c[0] for c in correct}
        for en in KEY_DRUGS_EN:
            if en in src_terms:
                drug_stats[en]['total'] += 1
                if en in correct_en:
                    drug_stats[en]['correct'] += 1
        for en, zh in src_terms.items():
            cat = categorize(zh)
            cat_stats[cat]['total'] += 1
            if en in correct_en:
                cat_stats[cat]['correct'] += 1

    recall = correct_n / total if total else 0
    precision = correct_n / (correct_n + wrong_n) if (correct_n + wrong_n) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return {'label': label, 'chunks_with_terms': chunks_with_terms, 'total': total,
            'correct': correct_n, 'wrong': wrong_n, 'missing': missing_n,
            'recall': recall, 'precision': precision, 'f1': f1,
            'drug_stats': dict(drug_stats), 'cat_stats': dict(cat_stats)}


def main():
    print("=" * 90)
    print("清洗版(生产) 术语准确度评估 — NEJM-50 (359块)")
    print("=" * 90)
    glossary = load_glossary()
    print(f"\n术语库: {len(glossary):,} 条 (cleaned生产版)")

    results = []
    for label, path in PREDS.items():
        if not path.exists():
            print(f"  ⚠️ {label}: 文件缺失 {path}")
            continue
        preds = load_preds(path)
        print(f"  评估 {label} ({len(preds)} 块)...")
        results.append(evaluate(preds, glossary, label))

    print(f"\n{'配置':<18}{'含术语块':>10}{'总术语':>9}{'正确':>9}{'召回率':>10}{'精确率':>10}{'F1':>9}")
    print("-" * 90)
    for r in results:
        print(f"{r['label']:<18}{r['chunks_with_terms']:>10}{r['total']:>9,}{r['correct']:>9,}"
              f"{r['recall']:>9.1%}{r['precision']:>9.1%}{r['f1']:>9.3f}")

    print(f"\n== 分类准确度 ==")
    print(f"{'类别':<12}", end="")
    for r in results:
        print(f"{r['label']:>18}", end="")
    print()
    print("-" * 90)
    for cat in ['drug', 'disease', 'procedure', 'other']:
        print(f"{cat:<12}", end="")
        for r in results:
            cs = r['cat_stats'].get(cat, {'total': 0, 'correct': 0})
            if cs['total']:
                print(f"{cs['correct']}/{cs['total']} ({cs['correct']/cs['total']:.1%})".rjust(18), end="")
            else:
                print(f"{'N/A':>18}", end="")
        print()

    print(f"\n== 关键药名准确度 ==")
    print(f"{'药名':<18}", end="")
    for r in results:
        print(f"{r['label']:>18}", end="")
    print()
    print("-" * 90)
    for drug in KEY_DRUGS_EN:
        print(f"{drug:<18}", end="")
        for r in results:
            ds = r['drug_stats'].get(drug, {'total': 0, 'correct': 0})
            if ds['total']:
                print(f"{ds['correct']}/{ds['total']}".rjust(18), end="")
            else:
                print(f"{'N/A':>18}", end="")
        print()

    # 保存
    out = Path('sft_medfull_drug_v2/results/term_accuracy_nejm50_cleaned.json')
    with out.open('w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[save] {out}")
    print("=" * 90)


if __name__ == '__main__':
    main()
