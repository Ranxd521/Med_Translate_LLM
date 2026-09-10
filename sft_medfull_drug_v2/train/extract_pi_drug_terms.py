#!/usr/bin/env python3
"""Extract base drug names from infobank_pi_drug_name_info.json.

Strips formulation suffixes to get base drug names for terminology matching.
Output: terms_infoxmed_pi_drug.jsonl

Usage:
    python sft_medfull_drug_v2/train/extract_pi_drug_terms.py
"""
import json
import re
from pathlib import Path

INPUT = Path("/workspace/Ranxd/data/terminologies/InfoXmed_drugs/infobank_pi_drug_name_info.json")
OUTPUT = Path("/workspace/Ranxd/data/processed/terminologies/terms_infoxmed_pi_drug.jsonl")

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

def extract_base_name(full_name: str) -> str:
    """Strip formulation suffixes to get base drug name."""
    name = full_name.strip()
    for pattern in FORMULATION_SUFFIXES:
        name = re.sub(pattern, '', name, flags=re.IGNORECASE)
    return name.strip()

def main():
    print("[1/3] Loading infobank_pi_drug_name_info.json...")
    with INPUT.open(encoding='utf-8') as f:
        data = json.load(f)
    print(f"  loaded {len(data)} records")

    print("\n[2/3] Extracting base drug names...")
    terms = {}
    for item in data:
        en_full = (item.get('english_name') or '').strip()
        zh = (item.get('drug_name') or '').strip()
        
        if not en_full or not zh:
            continue
        
        # Extract base name
        en_base = extract_base_name(en_full)
        if not en_base or len(en_base) < 3:
            continue
        
        # Deduplicate: prefer shorter base name
        en_lower = en_base.lower()
        if en_lower not in terms or len(en_base) < len(terms[en_lower]['en']):
            terms[en_lower] = {
                'en': en_base,
                'zh': zh,
                'en_full': en_full,
            }
    
    print(f"  extracted {len(terms)} unique base drug names")

    print(f"\n[3/3] Writing to {OUTPUT}...")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf-8') as f:
        for en_lower, item in terms.items():
            record = {
                'term_id': f'PI-DRUG-{len(terms)}',
                'source_term': item['en'],
                'target_term': item['zh'],
                'source_lang': 'en',
                'target_lang': 'zh',
                'domain': 'pharmacology',
                'term_type': 'drug',
                'synonyms': [item['en_full']] if item['en_full'] != item['en'] else [],
                'forbidden_translations': [],
                'priority': 60,  # Higher priority than NMPA (55)
                'source_db': 'InfoXmed',
                'origin': 'pi_drug_base',
                'approval_number': '',
                'status': 'aligned',
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    
    print(f"  wrote {len(terms)} terms")

    # Verify key drugs
    print("\n== 验证关键药名 ==")
    test_drugs = ['pembrolizumab', 'bevacizumab', 'ibrutinib', 'nivolumab', 'crizotinib']
    for drug in test_drugs:
        if drug in terms:
            print(f"  ✓ {drug} → {terms[drug]['zh']}")
        else:
            print(f"  ✗ {drug} NOT FOUND")

if __name__ == '__main__':
    main()
