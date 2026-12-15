"""Reasoning distillation on a controllable checkpoint, with or without its control heads frozen.

Olmo-3's Instruct-SFT and Think-SFT are siblings trained from one base, and Think-SFT complies far less
(32B: 0.71 vs 0.42 over 12 rules). This fine-tunes the Instruct-SFT checkpoint (LoRA) on the reasoning
traces its Think sibling was trained on (Dolci-Think-SFT), saving the adapter every --save-steps; with
--head-set, those heads keep their Q/K/V/O weights throughout. The 12-rule suite on each saved adapter
(exp_general_heads.py --part steer --adapter) then gives compliance and accuracy along training per arm.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT / "core"), str(Path(__file__).parent)]
from common import load_hf, log  # noqa: E402
from exp7_8_rlvr import freeze_head_lora_grads  # noqa: E402


def distill_rows(tok, data_dir: str, n: int, max_len: int, seed: int):
    """Prompt/completion pairs from Dolci-Think-SFT conversations: the prompt is the chat up to the last
    assistant turn in the start model's own template; the completion is that turn (reasoning and answer)."""
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{data_dir}/**/*.parquet", recursive=True))])
    convs = [list(m) for m in df["messages"]]
    random.Random(seed).shuffle(convs)
    rows = []
    for msgs in convs:
        if msgs[-1]["role"] != "assistant":
            continue
        msgs = [dict(m) for m in msgs]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)  # the template's own end-of-turn marks
        if not full.startswith(prompt):
            continue
        completion = full[len(prompt):]
        if len(tok(full, add_special_tokens=False)["input_ids"]) <= max_len:
            rows.append({"prompt": prompt, "completion": completion})
        if len(rows) == n:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmo3-7b-inst-sft")
    ap.add_argument("--data", required=True, help="folder of Dolci-Think-SFT parquet shards")
    ap.add_argument("--sel-json", default="", help="atptr_sets.json holding --head-set")
    ap.add_argument("--head-set", default="", help="heads to freeze, e.g. atptr_mean_b4_32 (empty: plain distillation)")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-acc", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                    help="projections that get LoRA; the rest stay frozen (e.g. q_proj,k_proj,v_proj,o_proj: MLPs frozen)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/distill_freeze")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the output folder")
    args = ap.parse_args()

    arm = f"frz_{args.head_set}" if args.head_set else "std"
    if args.modules != ap.get_default("modules"):
        arm += "_only_" + args.modules.replace(",", "+")
    out = Path(args.out) / args.model / f"{arm}_s{args.seed}"
    tok, model = load_hf(args.model)
    model.enable_input_require_grads()  # gradient checkpointing with a frozen embedding
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=args.modules.split(",")))
    if args.head_set:
        heads = json.load(open(args.sel_json))["sets"][args.head_set]
        freeze_head_lora_grads(model, heads)
        log(f"[distill {arm}] froze {len(heads)} heads")

    rows = distill_rows(tok, args.data, args.n_train, args.max_len, args.seed)
    log(f"[distill {arm}] {len(rows)} traces, {args.steps} steps x {args.bs * args.grad_acc} sequences")
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list(rows),
        args=SFTConfig(
            output_dir=str(out), max_steps=args.steps, save_steps=args.save_steps, save_strategy="steps",
            per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_acc,
            learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=10,
            bf16=True, gradient_checkpointing=True, max_length=args.max_len, completion_only_loss=True,
            logging_steps=10, report_to="none", seed=args.seed,
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume and any(out.glob("checkpoint-*")))
    log(f"[distill {arm}] done -> {out}")


if __name__ == "__main__":
    main()
