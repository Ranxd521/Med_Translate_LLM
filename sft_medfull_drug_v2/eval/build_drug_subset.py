#!/usr/bin/env python3
"""Build drug-name subset from gold_testset_60papers.jsonl (v2).

Extracts base drug names from terminology (strips formulation suffixes),
then matches against testset for accurate drug subset identification.

Usage:
    python sft_medfull_drug_v2/eval/build_drug_subset.py
"""
import json
import re
from pathlib import Path
from collections import Counter

GOLD_TESTSET = Path("/workspace/Ranxd/sft_medfull/data/gold_testset_60papers.jsonl")
TERMS_CLEAN = Path("/workspace/Ranxd/data/processed/terminologies/terms_global_clean.jsonl")
TERMS_LLM = Path("/workspace/Ranxd/data/processed/terminologies/terms_llm_aligned.jsonl")
OUTPUT = Path("/workspace/Ranxd/sft_medfull_drug_v2/data/gold_testset_60papers_drug_subset.jsonl")

PLACEHOLDER = re.compile(r'^[-\s]*$|^(N/A|NA|null|None|nil|unknown)$', re.I)
BAD_O0 = re.compile(r'^0[a-z]')

# Formulation suffixes to strip (English)
FORMULATION_SUFFIXES = [
    r'\s+for\s+injection$', r'\s+injection$', r'\s+tablets?$', r'\s+capsules?$',
    r'\s+oral\s+solution$', r'\s+syrup$', r'\s+ointment$', r'\s+cream$',
    r'\s+gel$', r'\s+patch(es)?$', r'\s+spray$', r'\s+inhaler$',
    r'\s+suspension$', r'\s+powder$', r'\s+granules?$', r'\s+drops?$',
    r'\s+suppositor(y|ies)$', r'\s+implant(s)?$', r'\s+insert(s)?$',
    r'\s+solution$', r'\s+emulsion$', r'\s+lotion$', r'\s+shampoo$',
    r'\s+soak$', r'\s+swab(s)?$', r'\s+wipe(s)?$', r'\s+strip(s)?$',
    r'\s+film$', r'\s+tape$', r'\s+bandage$', r'\s+dressing$',
    r'\s+device$', r'\s+system$', r'\s+kit$', r'\s+pack$',
]

def extract_base_drug_name(full_name: str) -> str:
    """Strip formulation suffixes to get base drug name.
    
    Examples:
        "Pembrolizumab Injection" -> "Pembrolizumab"
        "Ofloxacin Tablets" -> "Ofloxacin"
        "Gentamycin Sulfate for Injection" -> "Gentamycin Sulfate"
    """
    name = full_name.strip()
    for pattern in FORMULATION_SUFFIXES:
        name = re.sub(pattern, '', name, flags=re.IGNORECASE)
    return name.strip()

def load_drug_terms_with_base_names() -> tuple[set[str], dict[str, str]]:
    """Load drug terms and extract base names.
    
    Returns:
        base_names: set of lowercase base drug names
        base_to_full: mapping from base name to one full formulation name
    """
    base_names = set()
    base_to_full = {}
    
    for path in [TERMS_CLEAN, TERMS_LLM]:
        with path.open(encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                src = (d.get('source_term') or '').strip()
                term_type = d.get('term_type', '')
                domain = d.get('domain', '')
                is_drug = (term_type == 'drug') or (domain == 'pharmacology')
                
                if is_drug and src and not PLACEHOLDER.match(src) and not BAD_O0.match(src) and len(src) >= 3:
                    base = extract_base_drug_name(src)
                    if base and len(base) >= 3:
                        base_lower = base.lower()
                        base_names.add(base_lower)
                        if base_lower not in base_to_full:
                            base_to_full[base_lower] = src
    
    return base_names, base_to_full

def build_drug_pattern(base_names: set[str], max_terms: int = 8000) -> re.Pattern:
    """Build regex pattern from base drug names."""
    # Sort by length descending (longest first)
    sorted_names = sorted(base_names, key=len, reverse=True)[:max_terms]
    escaped = [re.escape(name) for name in sorted_names]
    pattern = r'\b(?:' + '|'.join(escaped) + r')\b'
    return re.compile(pattern, re.IGNORECASE)

def main():
    print("[1/4] Loading drug terminology and extracting base names...")
    base_names, base_to_full = load_drug_terms_with_base_names()
    print(f"  loaded {len(base_names)} unique base drug names")
    print(f"  examples: {list(base_names)[:5]}")

    print("\n[2/4] Building fast matching pattern...")
    drug_pattern = build_drug_pattern(base_names, max_terms=8000)
    print(f"  pattern built with top 8000 base names")

    print("\n[3/4] Filtering gold testset for drug-containing chunks...")
    all_chunks = []
    drug_chunks = []
    with GOLD_TESTSET.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            all_chunks.append(d)
            src = d.get('src', '')
            matches = drug_pattern.findall(src)
            if matches:
                # Deduplicate, normalize to lowercase, cap at 10
                unique_matches = list(dict.fromkeys(m.lower() for m in matches))[:10]
                d['matched_drugs'] = unique_matches
                d['matched_drugs_full'] = [base_to_full.get(m, m) for m in unique_matches]
                drug_chunks.append(d)

    print(f"  total chunks: {len(all_chunks)}")
    print(f"  drug-containing chunks: {len(drug_chunks)} ({len(drug_chunks)/len(all_chunks)*100:.1f}%)")

    # Stats
    drug_freq = Counter()
    for chunk in drug_chunks:
        for drug in chunk.get('matched_drugs', []):
            drug_freq[drug] += 1
    print(f"\n  top 15 drugs by frequency:")
    for drug, cnt in drug_freq.most_common(15):
        full = base_to_full.get(drug, drug)
        print(f"    {drug} ({cnt}次) <- {full}")

    print(f"\n[4/4] Writing subset to {OUTPUT}...")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf-8') as f:
        for chunk in drug_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
    print(f"  wrote {len(drug_chunks)} chunks")

    # Summary
    summary_path = OUTPUT.parent / 'drug_subset_summary.json'
    summary = {
        'total_chunks': len(all_chunks),
        'drug_chunks': len(drug_chunks),
        'drug_ratio': len(drug_chunks) / len(all_chunks),
        'unique_drugs_matched': len(drug_freq),
        'top_30_drugs': [(d, c, base_to_full.get(d, d)) for d, c in drug_freq.most_common(30)],
    }
    with summary_path.open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  wrote summary to {summary_path}")

if __name__ == '__main__':
    main()
