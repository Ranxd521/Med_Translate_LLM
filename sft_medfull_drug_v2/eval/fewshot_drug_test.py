#!/usr/bin/env python3
"""办法3完整版: 模型 few-shot 类比音译未收录药名.

对每个未收录药:
1. 检测 INN 词干 (用已挖的 stem_rules.json)
2. 检索最相似的已知药 (同词干优先) 作为 few-shot 例子
3. 用模型训练过的 Terminology 块格式注入例子, 让模型类比音译
4. 对比标准译名

Usage:
    python sft_medfull_drug_v2/eval/fewshot_drug_test.py --gpu 0
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher

_ap = argparse.ArgumentParser()
_ap.add_argument("--gpu", type=str, default="0")
_args, _ = _ap.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/workspace/Ranxd/sft_medfull/merged_model"
STEM_RULES = Path("/workspace/Ranxd/sft_medfull_drug_v2/results/transliteration/stem_rules.json")
MERGED = Path("/workspace/Ranxd/datasets/terminologies/terms_merged.jsonl")
OUT = Path("/workspace/Ranxd/sft_medfull_drug_v2/results/transliteration/fewshot_drug_report.json")

BOS = "<|startoftext|>"
EXTRA0 = "<|extra_0|>"
EOS = "<|eos|>"

UNSEEN_TEST = [
    ('futibatinib', '富替巴替尼'), ('sotorasib', '索托拉西布'), ('adagrasib', '阿达格拉西布'),
    ('capivasertib', '卡匹色替'), ('elacestrant', '艾拉司群'), ('tivozanib', '替沃扎尼'),
    ('infigratinib', '英菲格拉替尼'), ('enasidenib', '艾纳尼布'), ('niraparib', '尼拉帕利'),
    ('rucaparib', '卢卡帕利'), ('talazoparib', '他拉唑帕利'), ('ribociclib', '瑞波西利'),
    ('tisotumab vedotin', '替索单抗维多汀'), ('datopotamab deruxtecan', '达托泊单抗德鲁替康'),
    ('fam-trastuzumab deruxtecan', '德曲妥珠单抗'),
]


def load_drug_pairs():
    """Load single-word drug pairs (en, zh) for similarity retrieval."""
    pairs = []
    with MERGED.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            en = (d.get('source_term') or '').strip().lower()
            zh = (d.get('target_term') or '').strip()
            if en and zh and re.match(r'^[a-z][a-z\-]+$', en) and len(en) >= 5:
                # strip zh formulation suffix for cleaner examples
                pairs.append((en, zh))
    return pairs


def find_stem(word, stem_rules):
    for stem in sorted(stem_rules.keys(), key=len, reverse=True):
        if word.endswith(stem) and len(word) > len(stem):
            return stem
    return None


def retrieve_similar(drug, pairs, stem_rules, top_k=6):
    """Retrieve similar known drugs as few-shot examples (same stem preferred)."""
    drug_first = drug.replace('-', ' ').split()[0]
    drug_stem = find_stem(drug_first, stem_rules)
    scored = []
    for en, zh in pairs:
        en_first = en.replace('-', ' ').split()[0]
        en_stem = find_stem(en_first, stem_rules)
        # Bonus for same stem
        sim = SequenceMatcher(None, drug_first, en_first).ratio()
        if drug_stem and en_stem == drug_stem:
            sim += 0.5  # strong bonus for same INN stem
        scored.append((sim, en, zh))
    scored.sort(reverse=True)
    # Dedup by zh, take top_k
    seen_zh = set()
    examples = []
    for sim, en, zh in scored:
        if zh in seen_zh:
            continue
        seen_zh.add(zh)
        examples.append((en, zh))
        if len(examples) >= top_k:
            break
    return examples


def build_prompt(examples, drug):
    """Build prompt in the model's trained format with few-shot terminology."""
    term_lines = '\n'.join(f'- {en} -> {zh}' for en, zh in examples)
    prompt = (
        "Translate the following segment from English to Chinese, "
        "without additional explanation.\n\n"
        f"Terminology (must use these translations):\n{term_lines}\n\n"
        f"Segment: {drug}\n\n"
        "Chinese translation:"
    )
    return BOS + prompt + EXTRA0


def main():
    print("=" * 80)
    print("办法3完整版: 模型 few-shot 类比音译")
    print("=" * 80)

    print("\n[1/4] 加载词干规则 + 药名对...")
    stem_rules = json.load(STEM_RULES.open(encoding='utf-8'))
    pairs = load_drug_pairs()
    print(f"  词干规则: {len(stem_rules)} 条, 药名对: {len(pairs):,} 条")

    print("\n[2/4] 加载模型...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = EOS
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  模型加载完成 ({device})")

    stop_ids = [t for t in [tok.convert_tokens_to_ids(EOS), tok.convert_tokens_to_ids(EXTRA0)] if t is not None]

    print("\n[3/4] few-shot 翻译 15 个未收录药...")
    print(f"\n{'英文药名':<26}{'标准':<13}{'模型few-shot':<15}{'判定'}")
    print("-" * 80)
    results = []
    correct = partial = wrong = 0
    for en, std in UNSEEN_TEST:
        examples = retrieve_similar(en, pairs, stem_rules, top_k=6)
        prompt = build_prompt(examples, en)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                max_new_tokens=30, do_sample=False, eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gen = re.sub(r'[\s。.]+$', '', gen)
        # Judge
        if gen == std:
            verdict = '✅完全对'; correct += 1
        elif std in gen or gen in std:
            verdict = '🔶部分'; partial += 1
        elif len(set(gen) & set(std)) >= max(2, len(std)//2):
            verdict = '🔶近似'; partial += 1
        else:
            verdict = '❌错'; wrong += 1
        print(f"{en:<26}{std:<13}{gen[:13]:<15}{verdict}")
        results.append({'en': en, 'standard': std, 'model_fewshot': gen, 'verdict': verdict,
                        'examples': examples})

    print("-" * 80)
    print(f"\n统计: 完全对 {correct}/15, 部分/近似 {partial}/15, 错 {wrong}/15")
    print(f"完全正确率: {correct/15*100:.0f}%, 可用率: {(correct+partial)/15*100:.0f}%")
    print(f"\n对比纯规则版(v2): 完全对 2/15(13%), 可用 73%")

    print("\n[4/4] 保存报告...")
    report = {'method': 'model_fewshot', 'results': results,
              'summary': {'correct': correct, 'partial': partial, 'wrong': wrong, 'total': 15}}
    with OUT.open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"  {OUT}")
    print("=" * 80)


if __name__ == '__main__':
    main()
