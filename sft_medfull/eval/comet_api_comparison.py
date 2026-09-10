#!/usr/bin/env python3
"""COMET comparison on the 282-chunk LOO5 subset of the 20-paper testset:
API systems (translate/pipeline/work/api/*) vs base / LoRA models,
mirroring sft_literature/results/metrics/comet_comparison.json.

Run:
    python sft_medfull/eval/comet_api_comparison.py --model-tags base lora-medfull [lora-literature]
"""
import argparse
import json
from pathlib import Path

from comet import download_model, load_from_checkpoint

ROOT = Path("/workspace/Ranxd")
RESULTS = ROOT / "sft_medfull/results"
API_DIR = ROOT / "translate/pipeline/work/api"
TESTSET = ROOT / "sft_medfull/data/gold_testset_20papers.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tags", nargs="+", default=["base", "lora-medfull"])
    ap.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    args = ap.parse_args()

    rows = [json.loads(l) for l in TESTSET.open(encoding="utf-8") if l.strip()]
    subset = [r for r in rows if r.get("source") == "literature_loo5"]
    keys = [(str(r["pmid"]), r["chunk_id"]) for r in subset]
    print(f"[data] loo5 subset={len(subset)} chunks")

    hyps = {}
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
            hyps[sys_dir.name] = [d[k] for k in keys]
            print(f"[api] {sys_dir.name}: {len(keys)} hyps")
        else:
            print(f"[api] {sys_dir.name}: skipped (missing chunks)")

    for tag in args.model_tags:
        ppath = RESULTS / "predictions" / f"{tag}.jsonl"
        if not ppath.exists():
            print(f"[model] {tag}: predictions missing, skipped")
            continue
        d = {}
        for l in ppath.open(encoding="utf-8"):
            r = json.loads(l)
            d[(str(r["pmid"]), r["chunk_id"])] = r["hyp"]
        hyps[tag] = [d[k] for k in keys]
        print(f"[model] {tag}: {len(keys)} hyps")

    ckpt = download_model(args.comet_model)
    model = load_from_checkpoint(ckpt)
    scores = {}
    for name, mt in hyps.items():
        data = [{"src": r["src"], "mt": h, "ref": r["gold"]}
                for r, h in zip(subset, mt)]
        out = model.predict(data, batch_size=8, gpus=1)
        scores[name] = out.system_score
        print(f"[done] {name}: COMET={out.system_score:.4f}", flush=True)

    result = {
        "metric": f"COMET ({args.comet_model})",
        "testset": "gold_testset_20papers.jsonl LOO5 subset (10 papers, 282 chunks)",
        "reference": "LOO consensus gold",
        "scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])),
    }
    mpath = RESULTS / "metrics" / "comet_comparison.json"
    mpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {mpath}")


if __name__ == "__main__":
    main()
