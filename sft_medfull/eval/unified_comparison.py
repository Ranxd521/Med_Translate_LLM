#!/usr/bin/env python3
"""Unified comparison of API systems and local models on the FULL 20-paper
testset (339 chunks): BLEU / chrF / exact-match / length-ratio / COMET.

API translations: translate/pipeline/work/api/{provider}/*.jsonl
Model predictions: sft_medfull/results/predictions/{tag}.jsonl

Run:
    python sft_medfull/eval/unified_comparison.py \
        --model-tags base lora-medfull lora-literature
"""
import argparse
import json
from pathlib import Path

import sacrebleu

ROOT = Path("/workspace/Ranxd")
DEFAULT_RESULTS = ROOT / "sft_medfull/results"
API_DIR = ROOT / "translate/pipeline/work/api"
DEFAULT_TESTSET = ROOT / "sft_medfull/data/gold_testset_20papers.jsonl"


def bleu_zh(hyps, refs):
    try:
        return sacrebleu.corpus_bleu(hyps, [refs], tokenize="zh").score
    except Exception:
        return sacrebleu.corpus_bleu(hyps, [refs]).score


def load_system_hyps(keys):
    """Return {system_name: [hyp aligned to keys]} for API systems with full coverage."""
    systems = {}
    for sys_dir in sorted(API_DIR.iterdir()):
        if not sys_dir.is_dir() or "disabled" in sys_dir.name:
            continue
        d = {}
        for f in sys_dir.glob("*.jsonl"):
            for l in f.open(encoding="utf-8"):
                if not l.strip():
                    continue
                a = json.loads(l)
                d[(str(a["pmid"]), a["chunk_id"])] = a["hyp"]
        if all(k in d for k in keys):
            systems[sys_dir.name] = [d[k] for k in keys]
        else:
            missing = len(keys) - sum(1 for k in keys if k in d)
            print(f"[skip] {sys_dir.name}: missing {missing} chunks")
    return systems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tags", nargs="+",
                    default=["base", "lora-medfull", "lora-literature"])
    ap.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--subset", choices=["all", "nejm", "loo5"], default="all",
                    help="nejm = human-gold papers only, loo5 = API-consensus papers only")
    ap.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = ap.parse_args()

    results = args.results_dir
    rows = [json.loads(l) for l in args.testset.open(encoding="utf-8") if l.strip()]
    if args.subset == "nejm":
        rows = [r for r in rows if r.get("source") != "literature_loo5"]
    elif args.subset == "loo5":
        rows = [r for r in rows if r.get("source") == "literature_loo5"]
    keys = [(str(r["pmid"]), r["chunk_id"]) for r in rows]
    refs = [r["gold"] for r in rows]
    print(f"[data] subset={args.subset} testset={len(rows)} chunks")

    hyps = load_system_hyps(keys)
    for tag in args.model_tags:
        ppath = results / "predictions" / f"{tag}.jsonl"
        if not ppath.exists():
            print(f"[skip] {tag}: predictions missing")
            continue
        d = {}
        for l in ppath.open(encoding="utf-8"):
            r = json.loads(l)
            d[(str(r["pmid"]), r["chunk_id"])] = r["hyp"]
        hyps[tag] = [d[k] for k in keys]
    print(f"[systems] {list(hyps)}")

    out = {}
    for name, mt in hyps.items():
        out[name] = {
            "bleu": round(bleu_zh(mt, refs), 2),
            "chrf": round(sacrebleu.corpus_chrf(mt, [refs]).score, 2),
            "exact_match": round(sum(1 for h, r in zip(mt, refs)
                                     if h.strip() == r.strip()) / len(refs), 4),
            "length_ratio": round(sum(len(h) for h in mt) / sum(len(r) for r in refs), 3),
        }
        print(f"[lexical] {name}: {out[name]}", flush=True)

    if not args.no_comet:
        from comet import download_model, load_from_checkpoint
        model = load_from_checkpoint(download_model(args.comet_model))
        for name, mt in hyps.items():
            data = [{"src": r["src"], "mt": h, "ref": r["gold"]}
                    for r, h in zip(rows, mt)]
            score = model.predict(data, batch_size=8, gpus=1).system_score
            out[name]["comet"] = round(score, 4)
            print(f"[comet] {name}: {score:.4f}", flush=True)

    result = {
        "testset": f"gold_testset_20papers.jsonl subset={args.subset} ({len(rows)} chunks)",
        "reference": "LOO consensus gold (10 papers) + human gold (10 NEJM papers)",
        "metrics": dict(sorted(out.items(),
                               key=lambda kv: -(kv[1].get("comet", kv[1]["bleu"])))),
    }
    suffix = "" if args.subset == "all" else f"_{args.subset}"
    mpath = results / "metrics" / f"unified_comparison{suffix}.json"
    mpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {mpath}")


if __name__ == "__main__":
    main()
