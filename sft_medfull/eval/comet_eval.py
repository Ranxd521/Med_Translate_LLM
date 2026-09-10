#!/usr/bin/env python3
"""Compute COMET (Unbabel/wmt22-comet-da) for saved predictions, mirroring
sft_literature/results/metrics/comet_comparison.json.

Run:
    python sft_medfull/eval/comet_eval.py --tags base lora-medfull
"""
import argparse
import json
from pathlib import Path

from comet import download_model, load_from_checkpoint

RESULTS_DIR = Path("/workspace/Ranxd/sft_medfull/results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["base", "lora-medfull"])
    ap.add_argument("--model", default="Unbabel/wmt22-comet-da")
    args = ap.parse_args()

    ckpt = download_model(args.model)
    model = load_from_checkpoint(ckpt)

    scores = {}
    n = None
    for tag in args.tags:
        ppath = RESULTS_DIR / "predictions" / f"{tag}.jsonl"
        rows = [json.loads(l) for l in ppath.open(encoding="utf-8") if l.strip()]
        data = [{"src": r["src"], "mt": r["hyp"], "ref": r["gold"]} for r in rows]
        out = model.predict(data, batch_size=8, gpus=1)
        scores[tag] = out.system_score
        n = len(data)
        print(f"[done] {tag}: COMET={out.system_score:.4f} (n={n})", flush=True)

    result = {
        "metric": f"COMET ({args.model})",
        "testset": "gold_testset_20papers.jsonl (20 papers, 339 chunks)",
        "reference": "gold translation",
        "scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])),
    }
    mpath = RESULTS_DIR / "metrics" / "comet_full_testset.json"
    mpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {mpath}")


if __name__ == "__main__":
    main()
