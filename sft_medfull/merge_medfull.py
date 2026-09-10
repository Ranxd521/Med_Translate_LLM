"""Merge base HY-MT2-7B + medfull LoRA adapter into sft_medfull/merged_model."""
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "/workspace/Ranxd/model/HY-MT2-7B"
ADAPTER = "/workspace/Ranxd/sft_medfull/checkpoints/hy-mt2-7b-lora-medfull/adapter"
OUT = Path("/workspace/Ranxd/sft_medfull/merged_model")

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()

OUT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)

# chat template jinja 不随 save_pretrained 落盘时手动补齐
src_jinja = Path(BASE) / "chat_template.jinja"
if src_jinja.exists() and not (OUT / "chat_template.jinja").exists():
    (OUT / "chat_template.jinja").write_text(src_jinja.read_text(encoding="utf-8"), encoding="utf-8")

total = sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())
print(f"merged saved to {OUT} ({total / 1e9:.2f} GB)")
