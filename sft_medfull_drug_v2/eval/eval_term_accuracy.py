#!/usr/bin/env python3
"""Evaluate terminology accuracy (not just BLEU).

Metrics:
1. Term Recall: % of terms in source that are correctly translated
2. Term Precision: % of translated terms that match glossary
3. Term F1: harmonic mean of recall and precision
4. Drug-specific accuracy: for key oncology drugs
5. Category breakdown: drugs, diseases, procedures, chemicals, etc.

Usage:
    python sft_medfull_drug_v2/eval/eval_term_accuracy.py
"""
import json
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, '/workspace/Ranxd/translate/pipeline')
from glossary import load_glossary, match_terms

# Prediction files to compare
PREDS = {
    'base': Path('sft_medfull_drug_v2/results/predictions/base-medfull.jsonl'),
    'glossary60k': Path('sft_medfull_drug_v2/results/predictions/base-with-glossary.jsonl'),
    'glossary149k': Path('sft_medfull_drug_v2/results/predictions/base-glossary-full.jsonl'),
}

# Key drugs to track specifically (extracted from glossary dynamically)
KEY_DRUGS_EN = [
    'pembrolizumab', 'bevacizumab', 'ibrutinib', 'nivolumab', 'crizotinib',
    'zanubrutinib', 'enoxaparin', 'propranolol', 'rituximab', 'tocilizumab',
]

def get_key_drug_mappings(glossary):
    """Get actual Chinese mappings for key drugs from glossary."""
    mappings = {}
    for en in KEY_DRUGS_EN:
        if en in glossary:
            mappings[en] = glossary[en]
    return mappings

def load_predictions(path):
    """Load predictions into dict keyed by (pmid, chunk_id)."""
    preds = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            key = (d['pmid'], d['chunk_id'])
            # Handle different field names (hyp vs pred)
            hyp = d.get('hyp') or d.get('pred', '')
            preds[key] = {
                'src': d['src'],
                'gold': d['gold'],
                'hyp': hyp,
            }
    return preds

def extract_terms_from_text(text, glossary):
    """Extract all glossary terms that appear in the text."""
    matched = match_terms(text, top_k=100)  # Get more terms for analysis
    return {en: zh for en, zh in matched}

def check_term_in_translation(src_terms, hyp_text):
    """Check how many source terms are correctly translated in hypothesis.
    
    Supports partial matching: if glossary maps "pembrolizumab" → "帕博利珠单抗注射液",
    we also accept "帕博利珠单抗" (without 注射液) as correct.
    
    Returns:
        correct: list of (en, zh) correctly translated
        wrong: list of (en, zh_expected, zh_found) incorrectly translated
        missing: list of (en, zh) not found in translation
    """
    correct = []
    wrong = []
    missing = []
    
    for en, zh_expected in src_terms.items():
        # Check if the expected Chinese translation appears in hypothesis
        if zh_expected in hyp_text:
            correct.append((en, zh_expected))
        else:
            # Try partial matching: check if core part of translation appears
            # e.g., "帕博利珠单抗注射液" → check if "帕博利珠单抗" is in text
            # Remove common formulation suffixes
            core_zh = zh_expected
            for suffix in ['注射液', '胶囊', '片', '颗粒', '口服液', '滴剂', '软膏', '乳膏']:
                if core_zh.endswith(suffix):
                    core_zh = core_zh[:-len(suffix)]
                    break
            
            if core_zh and core_zh != zh_expected and core_zh in hyp_text:
                correct.append((en, zh_expected))  # Partial match counts as correct
            elif en.lower() in hyp_text.lower():
                wrong.append((en, zh_expected, en))  # Left in English
            else:
                missing.append((en, zh_expected))  # Some other translation used
    
    return correct, wrong, missing

def evaluate_terminology_accuracy(preds, glossary, label):
    """Evaluate terminology accuracy for a set of predictions."""
    total_terms = 0
    correct_terms = 0
    wrong_terms = 0
    missing_terms = 0
    
    drug_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    category_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    
    chunks_with_terms = 0
    chunks_all_correct = 0
    
    # Get actual drug mappings from glossary
    key_drug_mappings = get_key_drug_mappings(glossary)
    
    for key, data in preds.items():
        src = data['src']
        hyp = data['hyp']
        
        # Extract terms from source
        src_terms = extract_terms_from_text(src, glossary)
        if not src_terms:
            continue
        
        chunks_with_terms += 1
        total_terms += len(src_terms)
        
        # Check translation accuracy
        correct, wrong, missing = check_term_in_translation(src_terms, hyp)
        
        correct_terms += len(correct)
        wrong_terms += len(wrong)
        missing_terms += len(missing)
        
        if len(correct) == len(src_terms):
            chunks_all_correct += 1
        
        # Track key drugs specifically (using actual glossary mappings)
        for en in key_drug_mappings:
            if en in src_terms:
                drug_stats[en]['total'] += 1
                if en in [c[0] for c in correct]:
                    drug_stats[en]['correct'] += 1
        
        # Track by category (from glossary metadata if available)
        # For now, use simple heuristic based on term content
        for en, zh in src_terms.items():
            # Categorize by Chinese translation patterns
            if any(word in zh for word in ['单抗', '替尼', '毒素', '霉素', '沙星', '普利', '地平']):
                cat = 'drug'
            elif any(word in zh for word in ['炎', '癌', '瘤', '病', '症']):
                cat = 'disease'
            elif any(word in zh for word in ['检查', '检测', '测定', '分析']):
                cat = 'procedure'
            else:
                cat = 'other'
            
            category_stats[cat]['total'] += 1
            if (en, zh) in correct:
                category_stats[cat]['correct'] += 1
    
    # Calculate metrics
    recall = correct_terms / total_terms if total_terms > 0 else 0
    precision = correct_terms / (correct_terms + wrong_terms) if (correct_terms + wrong_terms) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'label': label,
        'chunks_with_terms': chunks_with_terms,
        'chunks_all_correct': chunks_all_correct,
        'total_terms': total_terms,
        'correct_terms': correct_terms,
        'wrong_terms': wrong_terms,
        'missing_terms': missing_terms,
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'drug_stats': dict(drug_stats),
        'category_stats': dict(category_stats),
        'key_drug_mappings': key_drug_mappings,
    }

def main():
    print("=" * 90)
    print("术语准确度评估 (Terminology Accuracy Evaluation)")
    print("=" * 90)
    
    # Load glossary
    print("\n[1/3] 加载术语库...")
    glossary = load_glossary()
    print(f"  术语库: {len(glossary):,} 条")
    
    # Load predictions
    print("\n[2/3] 加载预测结果...")
    all_preds = {}
    for label, path in PREDS.items():
        if path.exists():
            all_preds[label] = load_predictions(path)
            print(f"  {label}: {len(all_preds[label])} 块")
        else:
            print(f"  {label}: 文件不存在，跳过")
    
    # Evaluate each
    print("\n[3/3] 评估术语准确度...")
    results = []
    for label, preds in all_preds.items():
        print(f"\n  评估 {label}...")
        result = evaluate_terminology_accuracy(preds, glossary, label)
        results.append(result)
    
    # Print comparison
    print("\n" + "=" * 90)
    print("术语准确度对比")
    print("=" * 90)
    
    print(f"\n{'配置':<15} {'含术语块':>10} {'总术语':>10} {'正确':>10} {'召回率':>10} {'精确率':>10} {'F1':>10}")
    print("-" * 90)
    for r in results:
        print(f"{r['label']:<15} {r['chunks_with_terms']:>10} {r['total_terms']:>10,} "
              f"{r['correct_terms']:>10,} {r['recall']:>9.1%} {r['precision']:>9.1%} {r['f1']:>9.3f}")
    
    # Drug-specific accuracy
    print(f"\n== 关键药名准确度 ==")
    # Get drug mappings from first result
    if results:
        key_drug_mappings = results[0].get('key_drug_mappings', {})
        print(f"{'药名':<20} {'Glossary映射':<25} {'Base':>12} {'Glossary60k':>12} {'Glossary149k':>12}")
        print("-" * 85)
        for drug_en in list(key_drug_mappings.keys())[:8]:
            drug_zh = key_drug_mappings[drug_en]
            row = [drug_en, drug_zh[:20]]
            for r in results:
                stats = r['drug_stats'].get(drug_en, {'total': 0, 'correct': 0})
                if stats['total'] > 0:
                    acc = stats['correct'] / stats['total']
                    row.append(f"{stats['correct']}/{stats['total']} ({acc:.0%})")
                else:
                    row.append("N/A")
            print(f"{row[0]:<20} {row[1]:<25} {row[2]:>12} {row[3]:>12} {row[4]:>12}")
    
    # Category breakdown
    print(f"\n== 分类准确度 ==")
    for r in results:
        print(f"\n{r['label']}:")
        for cat, stats in sorted(r['category_stats'].items()):
            if stats['total'] > 0:
                acc = stats['correct'] / stats['total']
                print(f"  {cat:<15} {stats['correct']:>5}/{stats['total']:<5} ({acc:>6.1%})")
    
    # Save results
    output_path = Path('sft_medfull_drug_v2/results/term_accuracy_comparison.json')
    with output_path.open('w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[save] {output_path}")
    
    print("\n" + "=" * 90)

if __name__ == '__main__':
    main()
