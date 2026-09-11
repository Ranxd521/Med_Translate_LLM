#!/usr/bin/env python3
"""Build PoC SFT dataset for drug terminology fine-tuning.

Strategy:
1. Load drug terms from terms_global_clean.jsonl (16,717 rows, O→0 fixed)
2. Supplement from terms_llm_aligned.jsonl (38,402 rows, LLM-aligned)
3. Pick N high-quality terms (default 500 for PoC)
4. Generate 4 context sentence patterns per term
5. Mix in 15% from old sft_med_full_train.jsonl (regularization)
6. Output train/dev split

Usage:
    python sft_medfull_drug_v2/train/build_drug_sft.py --n-terms 500 --output-dir sft_medfull_drug_v2/data
"""
import argparse
import json
import random
import re
from pathlib import Path
from collections import Counter

# ── paths ──
TERMS_CLEAN = Path("/workspace/Ranxd/data/processed/terminologies/terms_global_clean.jsonl")
TERMS_LLM = Path("/workspace/Ranxd/data/processed/terminologies/terms_llm_aligned.jsonl")
OLD_TRAIN = Path("/workspace/Ranxd/datasets/training/sft_med_full_train.jsonl")

# ── filters ──
PLACEHOLDER = re.compile(r'^[-\s]*$|^(N/A|NA|null|None|nil|unknown)$', re.I)
BAD_O0 = re.compile(r'^0[a-z]')  # OCR error: O→0

def is_valid_term(d: dict) -> bool:
    """Check if term is valid for training."""
    src = (d.get('source_term') or '').strip()
    tgt = (d.get('target_term') or '').strip()
    if not src or not tgt:
        return False
    if PLACEHOLDER.match(src) or len(src) < 2:
        return False
    if BAD_O0.match(src):
        return False
    # Must be drug-related
    term_type = d.get('term_type', '')
    domain = d.get('domain', '')
    is_drug = (term_type == 'drug') or (domain == 'pharmacology')
    return is_drug

def load_drug_terms(path: Path, limit: int = None) -> list[dict]:
    """Load valid drug terms from jsonl file."""
    terms = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            d = json.loads(line)
            if is_valid_term(d):
                terms.append({
                    'en': d['source_term'].strip(),
                    'zh': d['target_term'].strip(),
                    'origin': d.get('origin', '?'),
                    'source_file': path.name,
                })
    return terms

# ── context sentence templates ──
# Each template: (en_pattern, zh_pattern)
# {en} = English drug name, {zh} = Chinese drug name
TEMPLATES = [
    # 1. Definition/introduction
    (
        "{en} is a medication used in clinical practice.",
        "{zh}是一种用于临床实践的药物。"
    ),
    # 2. Prescription/dosage
    (
        "The patient was prescribed {en} for treatment.",
        "患者被处方{zh}进行治疗。"
    ),
    # 3. Clinical trial/literature
    (
        "A randomized trial evaluated the efficacy of {en}.",
        "一项随机试验评估了{zh}的疗效。"
    ),
    # 4. Comparison/outcome
    (
        "{en} showed favorable outcomes in the study cohort.",
        "{zh}在研究队列中显示出良好的结果。"
    ),
]

def generate_context_pairs(term: dict) -> list[dict]:
    """Generate 4 SFT pairs for one drug term."""
    en, zh = term['en'], term['zh']
    pairs = []
    for en_tpl, zh_tpl in TEMPLATES:
        src = en_tpl.format(en=en)
        tgt = zh_tpl.format(zh=zh)
        pairs.append({
            'messages': [
                {'role': 'user', 'content': f"Translate the following segment from English to Chinese, without additional explanation.\n\nSegment: {src}\n\nChinese translation:"},
                {'role': 'assistant', 'content': tgt},
            ],
            'src': src,
            'tgt': tgt,
            'applied_terms': [f"{en}→{zh}"],
            'terms_available': True,
            'source': 'drug_terminology',
            'domain': 'pharmacology',
            'drug_en': en,
            'drug_zh': zh,
        })
    return pairs

def sample_old_train(path: Path, n: int, seed: int = 42) -> list[dict]:
    """Random sample from old training data for regularization."""
    rng = random.Random(seed)
    # Reservoir sampling to avoid loading all 95k rows
    samples = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < n:
                samples.append(json.loads(line))
            else:
                j = rng.randint(0, i)
                if j < n:
                    samples[j] = json.loads(line)
    return samples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-terms', type=int, default=500, help='number of drug terms to use')
    ap.add_argument('--old-ratio', type=float, default=0.15, help='ratio of old training data to mix in')
    ap.add_argument('--output-dir', type=str, default='sft_medfull_drug_v2/data')
    ap.add_argument('--dev-ratio', type=float, default=0.1, help='dev set ratio')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load drug terms
    print("[1/5] Loading drug terms...")
    terms_clean = load_drug_terms(TERMS_CLEAN)
    terms_llm = load_drug_terms(TERMS_LLM)
    print(f"  terms_global_clean: {len(terms_clean)} valid drug terms")
    print(f"  terms_llm_aligned: {len(terms_llm)} valid drug terms")

    # Deduplicate by English name (prefer clean over llm)
    seen_en = set()
    all_terms = []
    for t in terms_clean + terms_llm:
        en_lower = t['en'].lower()
        if en_lower not in seen_en:
            seen_en.add(en_lower)
            all_terms.append(t)
    print(f"  after dedup: {len(all_terms)} unique drug terms")

    # 2. Sample N terms
    print(f"\n[2/5] Sampling {args.n_terms} terms...")
    if len(all_terms) <= args.n_terms:
        selected = all_terms
    else:
        # Prefer terms with origin=nmpa (official approval names)
        nmpa_terms = [t for t in all_terms if t['origin'] == 'nmpa']
        other_terms = [t for t in all_terms if t['origin'] != 'nmpa']
        n_nmpa = min(len(nmpa_terms), int(args.n_terms * 0.7))
        n_other = args.n_terms - n_nmpa
        selected = rng.sample(nmpa_terms, n_nmpa) + rng.sample(other_terms, min(n_other, len(other_terms)))
        rng.shuffle(selected)
    print(f"  selected: {len(selected)} terms")
    origin_cnt = Counter(t['origin'] for t in selected)
    print(f"  origin distribution: {dict(origin_cnt)}")

    # 3. Generate context pairs
    print(f"\n[3/5] Generating context pairs ({len(TEMPLATES)} patterns per term)...")
    drug_pairs = []
    for t in selected:
        drug_pairs.extend(generate_context_pairs(t))
    print(f"  generated: {len(drug_pairs)} drug SFT pairs")

    # 4. Mix in old training data
    n_old = int(len(drug_pairs) * args.old_ratio / (1 - args.old_ratio))
    print(f"\n[4/5] Sampling {n_old} rows from old training data (ratio={args.old_ratio})...")
    old_samples = sample_old_train(OLD_TRAIN, n_old, seed=args.seed)
    print(f"  sampled: {len(old_samples)} old rows")

    # Combine and shuffle
    all_pairs = drug_pairs + old_samples
    rng.shuffle(all_pairs)
    print(f"  total: {len(all_pairs)} rows")

    # 5. Split train/dev
    print(f"\n[5/5] Splitting train/dev (dev_ratio={args.dev_ratio})...")
    n_dev = int(len(all_pairs) * args.dev_ratio)
    dev_pairs = all_pairs[:n_dev]
    train_pairs = all_pairs[n_dev:]
    print(f"  train: {len(train_pairs)} rows")
    print(f"  dev: {len(dev_pairs)} rows")

    # Write output
    train_path = out_dir / 'sft_drug_poc_train.jsonl'
    dev_path = out_dir / 'sft_drug_poc_dev.jsonl'
    with train_path.open('w', encoding='utf-8') as f:
        for p in train_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    with dev_path.open('w', encoding='utf-8') as f:
        for p in dev_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    print(f"\n[done] wrote {train_path} and {dev_path}")

    # Stats
    src_cnt = Counter(p.get('source', '?') for p in all_pairs)
    print(f"\n== source distribution ==")
    for k, v in src_cnt.most_common():
        print(f"  {k}: {v}")

if __name__ == '__main__':
    main()
