#!/usr/bin/env python3
"""办法3改进版: 药名放句子上下文中 + few-shot 类比.

假设: 模型对孤立词会照抄英文, 但在句子上下文中会正常翻译.
对比两种条件:
  A. 句子 + few-shot术语 (相似已知药)
  B. 句子 + 无few-shot (基线)
看 few-shot 在句子上下文中能否提升新药音译.

Usage:
    python sft_medfull_drug_v2/eval/fewshot_sentence_test.py --gpu 0
"""
import argparse
import json
import os
import re
from pathlib import Path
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
OUT = Path("/workspace/Ranxd/sft_medfull_drug_v2/results/transliteration/fewshot_sentence_report.json")

BOS, EXTRA0, EOS = "<|startoftext|>", "<|extra_0|>", "<|eos|>"

UNSEEN_TEST = [
    ('futibatinib', '富替巴替尼'), ('sotorasib', '索托拉西布'), ('adagrasib', '阿达格拉西布'),
    ('capivasertib', '卡匹色替'), ('elacestrant', '艾拉司群'), ('tivozanib', '替沃扎尼'),
    ('infigratinib', '英菲格拉替尼'), ('enasidenib', '艾纳尼布'), ('niraparib', '尼拉帕利'),
    ('rucaparib', '卢卡帕利'), ('talazoparib', '他拉唑帕利'), ('ribociclib', '瑞波西利'),
]

# 句子模板 (把药名嵌入真实上下文)
SENTENCE_TMPL = "Patients with advanced cancer were treated with {drug} in this trial."


def load_drug_pairs():
    pairs = []
    with MERGED.open(encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            en = (d.get('source_term') or '').strip().lower()
            zh = (d.get('target_term') or '').strip()
            if en and zh and re.match(r'^[a-z][a-z\-]+$', en) and len(en) >= 5:
                pairs.append((en, zh))
    return pairs


def find_stem(word, stem_rules):
    for stem in sorted(stem_rules.keys(), key=len, reverse=True):
        if word.endswith(stem) and len(word) > len(stem):
            return stem
    return None


def retrieve_similar(drug, pairs, stem_rules, top_k=5):
    drug_first = drug.replace('-', ' ').split()[0]
    drug_stem = find_stem(drug_first, stem_rules)
    scored = []
    for en, zh in pairs:
        en_first = en.replace('-', ' ').split()[0]
        sim = SequenceMatcher(None, drug_first, en_first).ratio()
        if drug_stem and find_stem(en_first, stem_rules) == drug_stem:
            sim += 0.5
        scored.append((sim, en, zh))
    scored.sort(reverse=True)
    seen, ex = set(), []
    for sim, en, zh in scored:
        if zh in seen:
            continue
        seen.add(zh)
        ex.append((en, zh))
        if len(ex) >= top_k:
            break
    return ex


def build_prompt(sentence, examples=None):
    term_block = ''
    if examples:
        lines = '\n'.join(f'- {en} -> {zh}' for en, zh in examples)
        term_block = f'Terminology (must use these translations):\n{lines}\n\n'
    prompt = ("Translate the following segment from English to Chinese, "
              "without additional explanation.\n\n" + term_block +
              f"Segment: {sentence}\n\nChinese translation:")
    return BOS + prompt + EXTRA0


def judge(gen_sentence, std_zh):
    """Check if the standard drug translation appears in the sentence output."""
    if std_zh in gen_sentence:
        return 'exact'
    # partial: core chars overlap
    core = std_zh[:-1] if len(std_zh) > 2 else std_zh
    if core in gen_sentence:
        return 'partial'
    overlap = len(set(gen_sentence) & set(std_zh))
    if overlap >= max(2, len(std_zh) // 2):
        return 'approx'
    return 'wrong'


def main():
    print("=" * 90)
    print("办法3改进: 药名放句子上下文 + few-shot (对比有无few-shot)")
    print("=" * 90)

    stem_rules = json.load(STEM_RULES.open(encoding='utf-8'))
    pairs = load_drug_pairs()
    print(f"\n词干规则 {len(stem_rules)}, 药名对 {len(pairs):,}")

    print("加载模型...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = EOS
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    stop_ids = [t for t in [tok.convert_tokens_to_ids(EOS), tok.convert_tokens_to_ids(EXTRA0)] if t is not None]
    print("模型就绪\n")

    def gen(prompt):
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out = model.generate(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                 max_new_tokens=60, do_sample=False, eos_token_id=stop_ids,
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    print(f"{'药名':<16}{'标准':<12}{'A:句+fewshot':<22}{'B:句无fewshot':<22}{'A判定':<8}{'B判定'}")
    print("-" * 100)
    results = []
    a_stat = {'exact': 0, 'partial': 0, 'approx': 0, 'wrong': 0}
    b_stat = {'exact': 0, 'partial': 0, 'approx': 0, 'wrong': 0}
    for en, std in UNSEEN_TEST:
        sentence = SENTENCE_TMPL.format(drug=en)
        examples = retrieve_similar(en, pairs, stem_rules, top_k=5)
        # A: with few-shot
        gen_a = gen(build_prompt(sentence, examples))
        # B: without few-shot
        gen_b = gen(build_prompt(sentence, None))
        ja, jb = judge(gen_a, std), judge(gen_b, std)
        a_stat[ja] += 1
        b_stat[jb] += 1
        print(f"{en:<16}{std:<12}{gen_a[:20]:<22}{gen_b[:20]:<22}{ja:<8}{jb}")
        results.append({'en': en, 'std': std, 'A_fewshot': gen_a, 'B_nofewshot': gen_b,
                        'A_verdict': ja, 'B_verdict': jb, 'examples': examples})

    print("-" * 100)
    def usable(s):
        return s['exact'] + s['partial'] + s['approx']
    print(f"\nA (句子+few-shot): 完全{a_stat['exact']} 部分{a_stat['partial']} 近似{a_stat['approx']} 错{a_stat['wrong']} → 可用率 {usable(a_stat)/12*100:.0f}%")
    print(f"B (句子无few-shot): 完全{b_stat['exact']} 部分{b_stat['partial']} 近似{b_stat['approx']} 错{b_stat['wrong']} → 可用率 {usable(b_stat)/12*100:.0f}%")
    print(f"\n对比孤立词few-shot(上次): 可用率 40%")
    print(f"对比纯规则v2: 可用率 73%")

    report = {'method': 'sentence_fewshot', 'results': results,
              'summary': {'A_fewshot': a_stat, 'B_nofewshot': b_stat}}
    with OUT.open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告: {OUT}")
    print("=" * 90)


if __name__ == '__main__':
    main()
