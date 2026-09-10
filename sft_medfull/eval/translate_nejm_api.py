#!/usr/bin/env python3
"""Translate the 10 NEJM papers (57 chunks) of the 20-paper testset with the
4 API providers, reusing the pipeline's translate_paper() so prompt/glossary
format matches the existing loo5 API translations.

Outputs: translate/pipeline/work/api/{provider}/{pmid-sanitized}.jsonl
Run:     python sft_medfull/eval/translate_nejm_api.py [--providers deepseek,qwen,kimi,zhipu]
"""
import argparse
import json
import sys
from pathlib import Path

PIPE = Path("/workspace/Ranxd/translate/pipeline")
sys.path.insert(0, str(PIPE))
from config import API_DIR, active_providers, load_env  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("translate_api", PIPE / "scripts/03_translate_api.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
translate_paper = _mod.translate_paper

DEFAULT_TESTSET = Path("/workspace/Ranxd/sft_medfull/data/gold_testset_20papers.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", default="deepseek,qwen,kimi,zhipu")
    ap.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    args = ap.parse_args()

    load_env()
    want = [p.strip() for p in args.providers.split(",")]
    providers = {k: v for k, v in active_providers().items() if k in want}
    missing = set(want) - set(providers)
    if missing:
        print(f"[error] providers not active (missing keys?): {missing}", file=sys.stderr)
        sys.exit(1)
    print("[providers]", list(providers))

    rows = [json.loads(l) for l in args.testset.open(encoding="utf-8") if l.strip()]
    nejm = [r for r in rows if r.get("source") != "literature_loo5"]
    print(f"[data] {args.testset.name}: NEJM chunks to check: {len(nejm)} "
          f"(已译块自动跳过)")

    from openai import OpenAI
    for name, cfg in providers.items():
        client = OpenAI(base_url=cfg["base_url"], api_key=__import__("os").environ[cfg["env"]])
        by_pmid = {}
        for r in nejm:
            by_pmid.setdefault(str(r["pmid"]), []).append(
                {"pmid": str(r["pmid"]), "chunk_id": r["chunk_id"], "src": r["src"]})
        for pmid, chunks in by_pmid.items():
            safe = pmid.replace("/", "_")
            out_path = API_DIR / name / f"{safe}.jsonl"
            translate_paper(name, cfg, client, chunks, out_path)
        print(f"[done] {name}", flush=True)


if __name__ == "__main__":
    main()
