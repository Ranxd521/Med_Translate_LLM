#!/usr/bin/env python3
"""Evaluate HY-MT2-7B (base or LoRA) on the 20-paper gold testset (339 chunks).

Metrics: corpus BLEU (zh char-level), chrF, exact-match rate, length ratio,
plus per-paper breakdown. Writes predictions and metrics under
sft_medfull/results/{predictions,metrics}.

Run (base):
    python sft_medfull/eval/eval_gold_testset.py --config sft_medfull/configs/lora_medfull.yaml --tag base --gpu 0
Run (LoRA):
    python sft_medfull/eval/eval_gold_testset.py --config sft_medfull/configs/lora_medfull.yaml \
        --adapter sft_medfull/checkpoints/hy-mt2-7b-lora-medfull/adapter --tag lora-medfull --gpu 0
"""
import argparse
import json
import os
import time
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--config", type=str, default="sft_medfull/configs/lora_medfull.yaml")
_ap.add_argument("--adapter", type=str, default=None, help="LoRA adapter dir; omit for base")
_ap.add_argument("--tag", type=str, default=None, help="result tag (default: base or adapter name)")
_ap.add_argument("--gpu", type=str, default="0")
_args, _ = _ap.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

import torch
import yaml
import sacrebleu
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG = yaml.safe_load(Path(_args.config).read_text(encoding="utf-8"))

BOS = "<|startoftext|>"
EXTRA0 = "<|extra_0|>"
EOS = "<|eos|>"

PROMPT = ("Translate the following segment from English to Chinese, "
          "without additional explanation.\n\n"
          "Segment: {src}\n\n"
          "Chinese translation:")


def bleu_zh(hyps: list[str], refs: list[str]) -> float:
    try:
        return sacrebleu.corpus_bleu(hyps, [[r for r in refs]],
                                     tokenize="zh").score
    except Exception:
        return sacrebleu.corpus_bleu(hyps, [[r for r in refs]]).score


def main():
    m_cfg, e_cfg = CFG["model"], CFG["eval"]
    tag = _args.tag or (Path(_args.adapter).parent.name if _args.adapter else "base")
    results_dir = Path(e_cfg["results_dir"])
    pred_dir = results_dir / "predictions"
    metric_dir = results_dir / "metrics"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    test_rows = [json.loads(l) for l in Path(e_cfg["testset_file"]).open(encoding="utf-8")
                 if l.strip()]
    print(f"[data] testset={len(test_rows)} chunks")

    tok = AutoTokenizer.from_pretrained(m_cfg["model_dir"], trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = EOS
    tok.padding_side = "left"

    print(f"[load] model ({'adapter=' + _args.adapter if _args.adapter else 'base'})...")
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["model_dir"],
        torch_dtype=torch.bfloat16,
        attn_implementation=m_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=m_cfg.get("trust_remote_code", True),
    )
    if _args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, _args.adapter)
        model = model.merge_and_unload()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    stop_ids = [t for t in [tok.convert_tokens_to_ids(EOS),
                            tok.convert_tokens_to_ids(EXTRA0)] if t is not None]
    batch_size, max_new = e_cfg.get("batch_size", 8), e_cfg.get("max_new_tokens", 1024)

    preds, t0 = [], time.time()
    prompts = [BOS + PROMPT.format(src=r["src"]) + EXTRA0 for r in test_rows]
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

    refs = [r["gold"] for r in test_rows]
    bleu = bleu_zh(preds, refs)
    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    exact = sum(1 for h, r in zip(preds, refs) if h.strip() == r.strip()) / len(refs)
    len_ratio = sum(len(h) for h in preds) / max(sum(len(r) for r in refs), 1)

    per_paper = {}
    for pmid in sorted({str(r["pmid"]) for r in test_rows}):
        idx = [k for k, r in enumerate(test_rows) if str(r["pmid"]) == pmid]
        h = [preds[k] for k in idx]
        rf = [refs[k] for k in idx]
        per_paper[pmid] = {
            "chunks": len(idx),
            "bleu": round(bleu_zh(h, rf), 2),
            "chrf": round(sacrebleu.corpus_chrf(h, [rf]).score, 2),
        }

    metrics = {
        "tag": tag,
        "adapter": _args.adapter,
        "n": len(refs),
        "bleu": round(bleu, 2),
        "chrf": round(chrf, 2),
        "exact_match": round(exact, 4),
        "length_ratio": round(len_ratio, 3),
        "per_paper": per_paper,
    }
    mpath = metric_dir / f"{tag}.json"
    ppath = pred_dir / f"{tag}.jsonl"
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with ppath.open("w", encoding="utf-8") as f:
        for r, h in zip(test_rows, preds):
            f.write(json.dumps({"pmid": r["pmid"], "chunk_id": r["chunk_id"],
                                "src": r["src"], "gold": r["gold"], "hyp": h},
                               ensure_ascii=False) + "\n")
    print(f"[done] {tag}: BLEU={bleu:.2f} chrF={chrf:.2f} EM={exact:.3f} "
          f"len_ratio={len_ratio:.3f}")
    print(f"[save] {mpath}\n[save] {ppath}")


if __name__ == "__main__":
    main()
