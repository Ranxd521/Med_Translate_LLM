#!/usr/bin/env python3
"""LoRA SFT for HY-MT2-7B, yaml-driven. Trains on the med-full corpus (93,272 rows).

Run:
    python sft_medfull/train/sft_train.py --config sft_medfull/configs/lora_medfull.yaml --gpu 0
    python sft_medfull/train/sft_train.py --config sft_medfull/configs/lora_medfull.yaml --gpu 0 --resume
"""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--config", type=str, default="sft_medfull/configs/lora_medfull.yaml")
_ap.add_argument("--gpu", type=str, default="0")
_ap.add_argument("--resume", action="store_true", help="resume from latest checkpoint")
_ap.add_argument("--dry-run", action="store_true", help="load data only, no training")
_args, _ = _ap.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _args.gpu

import torch
import yaml
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model

CFG = yaml.safe_load(Path(_args.config).read_text(encoding="utf-8"))

BOS = "<|startoftext|>"
EXTRA0 = "<|extra_0|>"
EOS = "<|eos|>"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class SftDataset(Dataset):
    """Renders messages -> chat template, masks prompt portion with -100."""

    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        user_msg = next(m["content"] for m in r["messages"] if m["role"] == "user")
        asst_msg = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        # chat_template.jinja: <|startoftext|>{user}<|extra_0|>{asst}<|eos|>
        prompt = f"{BOS}{user_msg}{EXTRA0}"
        full = prompt + f"{asst_msg}{EOS}"

        full_ids = self.tok(full, add_special_tokens=False, truncation=True,
                            max_length=self.max_len)["input_ids"]
        prompt_ids = self.tok(prompt, add_special_tokens=False, truncation=True,
                              max_length=self.max_len)["input_ids"]
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels = list(full_ids)
        for i in range(n_prompt):
            labels[i] = -100
        if len(full_ids) <= n_prompt:  # target fully truncated -> empty sample
            full_ids = full_ids[:n_prompt]
            labels = []
        return {"input_ids": full_ids, "labels": labels,
                "attention_mask": [1] * len(full_ids)}


@dataclass
class Collator:
    pad_id: int

    def __call__(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append(b["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def precompute_lengths(rows: list[dict], tok) -> list[int]:
    texts = []
    for r in rows:
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        asst = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        texts.append(f"{BOS}{user}{EXTRA0}{asst}{EOS}")
    lens, bs = [], 512
    for i in range(0, len(texts), bs):
        out = tok(texts[i:i + bs], add_special_tokens=False, return_length=True)
        lens.extend(out["length"])
    return lens


class BucketBatchSampler:
    """Batches of similar-length samples (less padding); batch order shuffled."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42):
        idx = sorted(range(len(lengths)), key=lengths.__getitem__)
        self.batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
        self.rng = __import__("random").Random(seed)

    def __iter__(self):
        batches = list(self.batches)
        self.rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return len(self.batches)


class BucketTrainer(Trainer):
    def __init__(self, bucket_sampler=None, **kwargs):
        super().__init__(**kwargs)
        self.bucket_sampler = bucket_sampler

    def get_train_dataloader(self):
        from torch.utils.data import DataLoader
        dl = DataLoader(
            self.train_dataset,
            batch_sampler=self.bucket_sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
        )
        return self.accelerator.prepare(dl)


def main():
    d_cfg, m_cfg, l_cfg, t_cfg = CFG["data"], CFG["model"], CFG["lora"], CFG["training"]
    out_dir = Path(t_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(m_cfg["model_dir"], trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = EOS

    train_rows = load_jsonl(d_cfg["train_file"])
    dev_rows = load_jsonl(d_cfg["dev_file"])
    print(f"[data] train={len(train_rows)} dev={len(dev_rows)}")
    max_dev = t_cfg.get("dev_eval_samples")
    if max_dev and max_dev < len(dev_rows):
        import random
        dev_rows = random.Random(42).sample(dev_rows, max_dev)
        print(f"[data] dev 评估抽样 {max_dev} 条 (固定种子 42)")
    train_ds = SftDataset(train_rows, tok, d_cfg["max_len"])
    dev_ds = SftDataset(dev_rows, tok, d_cfg["max_len"])

    if _args.dry_run:
        print("[dry-run] data loaded OK, exiting")
        return

    print("[bucket] precomputing lengths ...")
    lens = precompute_lengths(train_rows, tok)
    sampler = BucketBatchSampler(lens, t_cfg["per_device_train_batch_size"])
    print(f"[bucket] {len(sampler)} batches (avg len {sum(lens)/len(lens):.0f} tok)")

    print("[load] model...")
    model = AutoModelForCausalLM.from_pretrained(
        m_cfg["model_dir"],
        torch_dtype=torch.bfloat16,
        attn_implementation=m_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=m_cfg.get("trust_remote_code", True),
    )
    model.config.use_cache = False
    if t_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=l_cfg["r"],
        lora_alpha=l_cfg["alpha"],
        lora_dropout=l_cfg["dropout"],
        target_modules=l_cfg["target_modules"],
    ))
    model.print_trainable_parameters()

    es_patience = t_cfg.get("early_stopping_patience", 0)
    es_threshold = t_cfg.get("early_stopping_threshold", 0.0)
    use_es = es_patience and es_patience > 0

    # transformers 5.x: warmup_ratio deprecated, use warmup_steps
    # Calculate total steps: (train_samples / batch_size / grad_accum) * epochs
    n_train = len(train_rows)
    effective_batch = t_cfg["per_device_train_batch_size"] * t_cfg["gradient_accumulation_steps"]
    steps_per_epoch = n_train // effective_batch
    total_steps = steps_per_epoch * t_cfg["num_epochs"]
    warmup_ratio = float(t_cfg.get("warmup_ratio", 0.0))
    warmup_steps = int(total_steps * warmup_ratio)
    print(f"[warmup] total_steps={total_steps} warmup_ratio={warmup_ratio} warmup_steps={warmup_steps}")

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=t_cfg["num_epochs"],
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=t_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        learning_rate=float(t_cfg["learning_rate"]),  # yaml 里 1e-5 会被解析成字符串
        lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        logging_steps=t_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=t_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=t_cfg["save_steps"],
        save_total_limit=t_cfg["save_total_limit"],
        bf16=t_cfg.get("bf16", True),
        report_to="none",
        load_best_model_at_end=bool(use_es),
        metric_for_best_model="eval_loss" if use_es else None,
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=t_cfg.get("dataloader_num_workers", 2),
    )

    callbacks = []
    if use_es:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=es_patience,
            early_stopping_threshold=es_threshold,
        ))
        print(f"[early-stop] patience={es_patience} threshold={es_threshold} "
              f"(每 {t_cfg['eval_steps']} 步评一次 dev loss, 连续 {es_patience} 次无改善即停, 保留最优 checkpoint)")

    trainer = BucketTrainer(
        bucket_sampler=sampler,
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=Collator(tok.pad_token_id),
        callbacks=callbacks,
    )
    resume = None
    if _args.resume or t_cfg.get("resume_from_checkpoint"):
        resume = t_cfg.get("resume_from_checkpoint") or True
    trainer.train(resume_from_checkpoint=resume)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print(f"[done] adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
