#!/usr/bin/env python3
"""Evaluate with terminology injection using glossary.py.

Compares base model (no terms) vs base model (with terms) to measure
terminology injection effectiveness.

Usage:
    python sft_medfull_drug_v2/eval/eval_with_glossary.py --gpu 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--gpu", type=str, default="0")
_ap.add_argument("--tag", type=str, default="base-with-glossary")
_ap.add_argument("--top-k", type=int, default=40, help="max terms to inject per chunk (default: 40)")
_args, _ = _ap.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

# Add glossary module to path
sys.path.insert(0, '/workspace/Ranxd/translate/pipeline')
from glossary import match_terms, glossary_prompt

import torch
import yaml
import sacrebleu
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG_PATH = Path("/workspace/Ranxd/sft_medfull_drug_v2/configs/lora_drug_poc.yaml")
CFG = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

BOS = "<|startoftext|>"
EXTRA0 = "<|extra_0|>"
EOS = "<|eos|>"

# Base prompt without terminology
PROMPT_BASE = ("Translate the following segment from English to Chinese, "
               "without additional explanation.\n\n"
               "Segment: {src}\n\n"
               "Chinese translation:")

# Prompt with terminology injection
PROMPT_WITH_TERMS = ("Translate the following segment from English to Chinese, "
                     "without additional explanation.\n\n"
                     "{terms}\n\n"
                     "Segment: {src}\n\n"
                     "Chinese translation:")


def bleu_zh(hyps: list[str], refs: list[str]) -> float:
    try:
        return sacrebleu.corpus_bleu(hyps, [[r for r in refs]], tokenize="zh").score
    except Exception:
        return sacrebleu.corpus_bleu(hyps, [[r for r in refs]]).score


def main():
    m_cfg, e_cfg = CFG["model"], CFG["eval"]
    tag = _args.tag
    results_dir = Path(e_cfg["results_dir"])
    pred_dir = results_dir / "predictions"
    metric_dir = results_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    test_rows = [json.loads(l) for l in Path(e_cfg["testset_file"]).open(encoding="utf-8") if l.strip()]
    print(f"[data] testset={len(test_rows)} chunks")

    # Load glossary
    print("[glossary] loading terminology...")
    from glossary import load_glossary
    gloss = load_glossary()
    print(f"[glossary] loaded {len(gloss)} terms")

    tok = AutoTokenizer.from_pretrained(m_cfg["model_dir"], trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = EOS
    tok.padding_side = "left"

    print(f"[load] model (base, no adapter)...")
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["model_dir"],
        torch_dtype=torch.bfloat16,
        attn_implementation=m_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=m_cfg.get("trust_remote_code", True),
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    stop_ids = [t for t in [tok.convert_tokens_to_ids(EOS), tok.convert_tokens_to_ids(EXTRA0)] if t is not None]
    batch_size, max_new = e_cfg.get("batch_size", 8), e_cfg.get("max_new_tokens", 1024)

    # Build prompts with terminology injection
    print(f"[gen] building prompts with terminology injection (top_k={_args.top_k})...")
    prompts = []
    term_stats = {'with_terms': 0, 'without_terms': 0, 'total_terms': 0}
    for r in test_rows:
        src = r["src"]
        matched = match_terms(src, top_k=_args.top_k)
        if matched:
            terms_str = glossary_prompt(matched)
            prompt = PROMPT_WITH_TERMS.format(terms=terms_str, src=src)
            term_stats['with_terms'] += 1
            term_stats['total_terms'] += len(matched)
        else:
            prompt = PROMPT_BASE.format(src=src)
            term_stats['without_terms'] += 1
        prompts.append(BOS + prompt + EXTRA0)
    
    print(f"[gen] terminology stats:")
    print(f"  chunks with terms: {term_stats['with_terms']} ({term_stats['with_terms']/len(test_rows)*100:.1f}%)")
    print(f"  chunks without terms: {term_stats['without_terms']}")
    print(f"  total terms injected: {term_stats['total_terms']}")
    print(f"  avg terms per chunk: {term_stats['total_terms']/max(term_stats['with_terms'],1):.1f}")

    # Generate translations
    preds, t0 = [], time.time()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=CFG["data"]["max_len"]).to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=tok.pad_token_id,
            )
        for j, ids in enumerate(out):
            hyp = tok.decode(ids[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds.append(hyp.strip())
        if (i // batch_size) % 10 == 0:
            print(f"  [gen] {min(i + batch_size, len(prompts))}/{len(prompts)} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # Calculate metrics
    refs = [r["gold"] for r in test_rows]
    bleu = bleu_zh(preds, refs)
    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    exact = sum(1 for h, r in zip(preds, refs) if h.strip() == r.strip()) / len(refs)
    len_ratio = sum(len(h) for h in preds) / max(sum(len(r) for r in refs), 1)

    print(f"\n[done] {tag}: BLEU={bleu:.2f} chrF={chrf:.2f} EM={exact:.3f} len_ratio={len_ratio:.3f}")

    # Save results
    metric_path = metric_dir / f"{tag}.json"
    pred_path = pred_dir / f"{tag}.jsonl"
    
    metrics = {
        'tag': tag,
        'adapter': None,
        'glossary': True,
        'top_k': _args.top_k,
        'n': len(test_rows),
        'bleu': bleu,
        'chrf': chrf,
        'exact_match': exact,
        'length_ratio': len_ratio,
        'term_stats': term_stats,
    }
    with metric_path.open('w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[save] {metric_path}")

    with pred_path.open('w', encoding='utf-8') as f:
        for r, hyp in zip(test_rows, preds):
            out = {**r, 'pred': hyp}
            f.write(json.dumps(out, ensure_ascii=False) + '\n')
    print(f"[save] {pred_path}")


if __name__ == "__main__":
    main()
