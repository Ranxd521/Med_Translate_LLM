#!/usr/bin/env python3
"""Collect and analyze translation error cases.

Compares base vs glossary predictions, identifies:
1. Chunks where glossary didn't help (BLEU decreased)
2. Chunks where drug names are still wrong
3. Chunks with low BLEU in both versions

Usage:
    python sft_medfull_drug_v2/eval/collect_errors.py
"""
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

BASE_PRED = Path("sft_medfull_drug_v2/results/predictions/base-medfull.jsonl")
GLOSSARY_PRED = Path("sft_medfull_drug_v2/results/predictions/base-with-glossary.jsonl")
OUTPUT_DIR = Path("sft_medfull_drug_v2/results/error_analysis")

# Key drug names to check
KEY_DRUGS = {
    'pembrolizumab': '帕博利珠单抗',
    'bevacizumab': '贝伐珠单抗',
    'ibrutinib': '伊布替尼',
    'nivolumab': '纳武利尤单抗',
    'crizotinib': '克唑替尼',
    'zanubrutinib': '泽布替尼',
    'enoxaparin': '依诺肝素',
    'propranolol': '普萘洛尔',
    'rituximab': '利妥昔单抗',
    'tocilizumab': '托珠单抗',
}

def load_predictions(path):
    """Load predictions into dict keyed by (pmid, chunk_id)."""
    preds = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            key = (d['pmid'], d['chunk_id'])
            preds[key] = d
    return preds

def calculate_chunk_bleu(hyp, ref):
    """Calculate simple char-level BLEU for one chunk."""
    import sacrebleu
    try:
        return sacrebleu.sentence_bleu(hyp, [ref], tokenize='zh').score
    except:
        return 0.0

def check_drug_names(text, src_text):
    """Check if key drug names in source are correctly translated."""
    src_lower = src_text.lower()
    results = []
    for en, zh in KEY_DRUGS.items():
        if en in src_lower:
            has_zh = zh in text
            results.append({
                'drug_en': en,
                'drug_zh': zh,
                'correct': has_zh,
            })
    return results

def main():
    print("[1/4] Loading predictions...")
    base_preds = load_predictions(BASE_PRED)
    glossary_preds = load_predictions(GLOSSARY_PRED)
    print(f"  base: {len(base_preds)} chunks")
    print(f"  glossary: {len(glossary_preds)} chunks")

    print("\n[2/4] Analyzing errors...")
    
    # Category 1: Glossary made it worse (BLEU decreased)
    worse_chunks = []
    # Category 2: Drug names still wrong in glossary
    drug_errors = []
    # Category 3: Both versions have low BLEU
    low_bleu_both = []
    # Category 4: Glossary improved significantly
    improved_chunks = []

    for key in base_preds:
        base = base_preds[key]
        glossary = glossary_preds.get(key)
        if not glossary:
            continue

        src = base['src']
        gold = base['gold']
        base_hyp = base.get('hyp', '')
        glossary_hyp = glossary.get('pred', '')

        # Calculate BLEU for both
        base_bleu = calculate_chunk_bleu(base_hyp, gold)
        glossary_bleu = calculate_chunk_bleu(glossary_hyp, gold)
        bleu_diff = glossary_bleu - base_bleu

        # Category 1: Glossary made it worse
        if bleu_diff < -5:  # BLEU dropped by more than 5 points
            worse_chunks.append({
                'pmid': key[0],
                'chunk_id': key[1],
                'src': src[:200],
                'gold': gold[:200],
                'base_hyp': base_hyp[:200],
                'glossary_hyp': glossary_hyp[:200],
                'base_bleu': base_bleu,
                'glossary_bleu': glossary_bleu,
                'bleu_diff': bleu_diff,
            })

        # Category 2: Drug names still wrong
        drug_checks = check_drug_names(glossary_hyp, src)
        wrong_drugs = [d for d in drug_checks if not d['correct']]
        if wrong_drugs:
            drug_errors.append({
                'pmid': key[0],
                'chunk_id': key[1],
                'src': src[:300],
                'gold': gold[:200],
                'glossary_hyp': glossary_hyp[:200],
                'wrong_drugs': wrong_drugs,
            })

        # Category 3: Both have low BLEU
        if base_bleu < 30 and glossary_bleu < 30:
            low_bleu_both.append({
                'pmid': key[0],
                'chunk_id': key[1],
                'src': src[:200],
                'gold': gold[:200],
                'base_hyp': base_hyp[:200],
                'glossary_hyp': glossary_hyp[:200],
                'base_bleu': base_bleu,
                'glossary_bleu': glossary_bleu,
            })

        # Category 4: Glossary improved significantly
        if bleu_diff > 5:
            improved_chunks.append({
                'pmid': key[0],
                'chunk_id': key[1],
                'bleu_diff': bleu_diff,
                'base_bleu': base_bleu,
                'glossary_bleu': glossary_bleu,
            })

    print(f"\n[3/4] Error statistics:")
    print(f"  Glossary made worse (BLEU -5+): {len(worse_chunks)} chunks")
    print(f"  Drug names still wrong: {len(drug_errors)} chunks")
    print(f"  Both low BLEU (<30): {len(low_bleu_both)} chunks")
    print(f"  Glossary improved (BLEU +5+): {len(improved_chunks)} chunks")

    # Drug error breakdown
    if drug_errors:
        print(f"\n  Drug error breakdown:")
        drug_counter = Counter()
        for err in drug_errors:
            for d in err['wrong_drugs']:
                drug_counter[d['drug_en']] += 1
        for drug, cnt in drug_counter.most_common(10):
            print(f"    {drug}: {cnt} chunks")

    print(f"\n[4/4] Saving error analysis to {OUTPUT_DIR}...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save each category
    with (OUTPUT_DIR / 'worse_chunks.jsonl').open('w', encoding='utf-8') as f:
        for item in worse_chunks:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with (OUTPUT_DIR / 'drug_errors.jsonl').open('w', encoding='utf-8') as f:
        for item in drug_errors:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with (OUTPUT_DIR / 'low_bleu_both.jsonl').open('w', encoding='utf-8') as f:
        for item in low_bleu_both:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with (OUTPUT_DIR / 'improved_chunks.jsonl').open('w', encoding='utf-8') as f:
        for item in improved_chunks:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # Save summary
    summary = {
        'total_chunks': len(base_preds),
        'worse_chunks': len(worse_chunks),
        'drug_errors': len(drug_errors),
        'low_bleu_both': len(low_bleu_both),
        'improved_chunks': len(improved_chunks),
        'drug_error_breakdown': dict(Counter(
            d['drug_en'] for err in drug_errors for d in err['wrong_drugs']
        ).most_common(20)),
    }
    with (OUTPUT_DIR / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"  ✓ worse_chunks.jsonl ({len(worse_chunks)} items)")
    print(f"  ✓ drug_errors.jsonl ({len(drug_errors)} items)")
    print(f"  ✓ low_bleu_both.jsonl ({len(low_bleu_both)} items)")
    print(f"  ✓ improved_chunks.jsonl ({len(improved_chunks)} items)")
    print(f"  ✓ summary.json")

    # Show examples
    if worse_chunks:
        print(f"\n== 示例: Glossary 让翻译变差的块 ==")
        for item in worse_chunks[:2]:
            print(f"\nPMID={item['pmid']} chunk={item['chunk_id']}")
            print(f"  BLEU: {item['base_bleu']:.1f} → {item['glossary_bleu']:.1f} ({item['bleu_diff']:+.1f})")
            print(f"  源文: {item['src'][:100]}...")
            print(f"  金译: {item['gold'][:100]}...")
            print(f"  Base: {item['base_hyp'][:100]}...")
            print(f"  Glossary: {item['glossary_hyp'][:100]}...")

    if drug_errors:
        print(f"\n== 示例: 药名仍然翻译错误的块 ==")
        for item in drug_errors[:2]:
            print(f"\nPMID={item['pmid']} chunk={item['chunk_id']}")
            print(f"  错误药名: {[d['drug_en'] for d in item['wrong_drugs']]}")
            print(f"  源文: {item['src'][:150]}...")
            print(f"  Glossary: {item['glossary_hyp'][:150]}...")

if __name__ == '__main__':
    main()
