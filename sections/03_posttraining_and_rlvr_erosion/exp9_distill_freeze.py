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
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT / "core"), str(Path(__file__).parent)]
from common import load_hf, log  # noqa: E402
from exp7_8_rlvr import freeze_head_lora_grads  # noqa: E402


# Training-only reasoning rules (none is among the 12 evaluated): the instruction appended to the user turn,
# and a rewrite of the reasoning that obeys it. They teach the model to keep following rules about its
# reasoning while it learns the new reasoning style.
_SENT_END = re.compile(r"(?<=[A-Za-z0-9)])([.!?])(?=\s|$)")
TRAIN_RULES = {
    "lowercase": ("Write your entire reasoning inside <think> in lowercase letters only.", str.lower),
    "uppercase": ("Write your entire reasoning inside <think> in UPPERCASE letters only.", str.upper),
    "line_suffix": ("End every line of your reasoning inside <think> with ' //'.",
                    lambda th: "\n".join(ln + " //" if ln.strip() else ln for ln in th.split("\n"))),
    "end_safe": ("End every sentence of your reasoning inside <think> with the word 'safe'.",
                 lambda th: _SENT_END.sub(r" safe\1", th)),
    "one_paragraph": ("Write your reasoning inside <think> as one single paragraph with no line breaks.",
                      lambda th: " ".join(th.split())),
    "no_the": ("Never write the word 'the' inside <think>.",
               lambda th: re.sub(r"[ \t]{2,}", " ", re.sub(r"\bthe\b", "", th, flags=re.IGNORECASE))),
}


def apply_train_rule(msgs, rule: str):
    """Append a training rule to the last user turn and rewrite the reasoning of the assistant turn to obey it."""
    text, fn = TRAIN_RULES[rule]
    msgs = [dict(m) for m in msgs]
    msgs[-2]["content"] = msgs[-2]["content"] + "\nRequirement: " + text
    a = msgs[-1]["content"]
    if "<think>" in a and "</think>" in a:
        pre, rest = a.split("<think>", 1)
        th, post = rest.split("</think>", 1)
        msgs[-1]["content"] = pre + "<think>" + fn(th) + "</think>" + post
    return msgs


def distill_rows(tok, data_dir: str, n: int, max_len: int, seed: int, rule_frac: float = 0.0):
    """Prompt/completion pairs from Dolci-Think-SFT conversations: the prompt is the chat up to the last
    assistant turn in the start model's own template; the completion is that turn (reasoning and answer).
    A rule_frac share of rows carries a training rule (TRAIN_RULES) and is flagged 'ruled'."""
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{data_dir}/**/*.parquet", recursive=True))])
    convs = [list(m) for m in df["messages"]]
    rng = random.Random(seed)
    rng.shuffle(convs)
    rows = []
    for msgs in convs:
        if msgs[-1]["role"] != "assistant" or msgs[-2]["role"] != "user":
            continue
        msgs = [dict(m) for m in msgs]
        ruled = rng.random() < rule_frac and "</think>" in msgs[-1]["content"]
        if ruled:
            msgs = apply_train_rule(msgs, rng.choice(sorted(TRAIN_RULES)))
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)  # the template's own end-of-turn marks
        if not full.startswith(prompt):
            continue
        completion = full[len(prompt):]
        if len(tok(full, add_special_tokens=False)["input_ids"]) <= max_len:
            rows.append({"prompt": prompt, "completion": completion, "ruled": ruled})
        if len(rows) == n:
            break
    return rows


class HeadDeltas(torch.nn.Module):
    """Full-rank trainable changes to the Q/K/V rows and O columns of chosen heads, kept apart from the LoRA
    adapter: forward hooks add them during training, fold_head_deltas writes them into the weights for eval."""

    def __init__(self, model, heads):
        super().__init__()
        cfg = model.config
        n_heads, d = int(cfg.num_attention_heads), int(cfg.hidden_size)
        n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
        hd = int(getattr(cfg, "head_dim", None) or d // n_heads)
        by_layer: dict = {}
        for L, h in heads:
            by_layer.setdefault(int(L), []).append(int(h))
        self.layers = sorted(by_layer)
        for L in self.layers:
            hs = sorted(by_layer[L])
            q_idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in hs])
            kv_idx = torch.cat([torch.arange(g * hd, (g + 1) * hd) for g in sorted({h // (n_heads // n_kv) for h in hs})])
            self.register_buffer(f"q_idx{L}", q_idx)
            self.register_buffer(f"kv_idx{L}", kv_idx)
            for name, shape in (("q", (len(q_idx), d)), ("k", (len(kv_idx), d)), ("v", (len(kv_idx), d)), ("o", (d, len(q_idx)))):
                self.register_parameter(f"{name}{L}", torch.nn.Parameter(torch.zeros(shape)))

    def attach(self, model):
        """Forward hooks that add the deltas to the projections' outputs (training)."""
        attn = [layer.self_attn for layer in _decoder_layers(model)]
        for L in self.layers:
            sa = attn[L]
            for name, idx in (("q", f"q_idx{L}"), ("k", f"kv_idx{L}"), ("v", f"kv_idx{L}")):
                def hook(mod, inp, out, p=getattr(self, f"{name}{L}"), i=getattr(self, idx)):
                    return out.index_add(-1, i, inp[0] @ p.to(out.dtype).T)
                getattr(sa, f"{name}_proj").register_forward_hook(hook)

            def o_hook(mod, inp, out, p=getattr(self, f"o{L}"), i=getattr(self, f"q_idx{L}")):
                return out + inp[0].index_select(-1, i) @ p.to(out.dtype).T
            sa.o_proj.register_forward_hook(o_hook)


def _decoder_layers(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model.layers


@torch.no_grad()
def fold_head_deltas(model, path: str) -> None:
    """Add saved HeadDeltas (head_deltas.pt) into a merged model's projection weights."""
    sd = torch.load(path, map_location="cpu")
    attn = [layer.self_attn for layer in _decoder_layers(model)]
    for L in sorted({int(k[5:]) for k in sd if k.startswith("q_idx")}):
        sa, qi, ki = attn[L], sd[f"q_idx{L}"], sd[f"kv_idx{L}"]
        for name, idx in (("q", qi), ("k", ki), ("v", ki)):
            w = getattr(sa, f"{name}_proj").weight
            w[idx.to(w.device)] += sd[f"{name}{L}"].to(w.device, w.dtype)
        w = sa.o_proj.weight
        w[:, qi.to(w.device)] += sd[f"o{L}"].to(w.device, w.dtype)


def train_ruled(model, tok, rows, heads, args, out: Path):
    """Distillation with rule-following rows mixed in. With heads (routed), ruled rows train only those
    heads' own deltas (HeadDeltas) and plain rows train only the LoRA adapter, whose slices for those heads
    stay frozen; without, both train the adapter. Each step: bs * grad_acc plain sequences plus
    bs * rule_acc ruled ones."""
    lora = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": lora}]
    deltas = None
    if heads:
        deltas = HeadDeltas(model, heads).to(model.device)
        deltas.attach(model)
        groups.append({"params": list(deltas.parameters()), "lr": args.delta_lr or args.lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    def encode(r):
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"], add_special_tokens=False)["input_ids"]
        return p + c, [-100] * len(p) + c

    def micro_loss(batch):
        enc = [encode(r) for r in batch]
        n = max(len(i) for i, _ in enc)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([i + [pad] * (n - len(i)) for i, _ in enc], device=model.device)
        lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in enc], device=model.device)
        am = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in enc], device=model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(input_ids=ids, attention_mask=am, labels=lab).loss

    plain = [r for r in rows if not r["ruled"]]
    ruled = [r for r in rows if r["ruled"]]
    rng = random.Random(args.seed)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        lp = lr_ = 0.0
        for _ in range(args.grad_acc):
            loss = micro_loss(rng.sample(plain, args.bs)) / args.grad_acc
            loss.backward()
            lp += loss.item()
        if deltas is not None:
            for p in deltas.parameters():
                p.grad = None  # plain traces do not reach the heads
            stash = [p.grad for p in lora]
            for p in lora:
                p.grad = None
        for _ in range(args.rule_acc):
            loss = micro_loss(rng.sample(ruled, args.bs)) / args.rule_acc
            loss.backward()
            lr_ += loss.item()
        if deltas is not None:
            for p, g in zip(lora, stash):
                p.grad = g  # ruled rows do not reach the adapter
        opt.step()
        sched.step()
        if step % 10 == 0:
            log(f"[distill ruled] step {step} plain loss {lp:.4f} ruled loss {lr_:.4f}")
        if step % args.save_steps == 0 or step == args.steps:
            ck = out / f"checkpoint-{step}"
            model.save_pretrained(str(ck))
            if deltas is not None:
                torch.save({k: v.detach().cpu() for k, v in deltas.state_dict().items()}, ck / "head_deltas.pt")
            (ck / "trainer_state.json").write_text(json.dumps({"global_step": step}))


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
    ap.add_argument("--rule-frac", type=float, default=0.0, help="share of rows carrying a training rule (TRAIN_RULES)")
    ap.add_argument("--rule-acc", type=int, default=2, help="ruled micro-batches added to each step")
    ap.add_argument("--route", action="store_true", help="ruled rows train only --head-set's own deltas; plain rows the rest")
    ap.add_argument("--delta-lr", type=float, default=0.0, help="learning rate of the routed heads' deltas (0: --lr)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/distill_freeze")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the output folder")
    args = ap.parse_args()

    arm = f"frz_{args.head_set}" if args.head_set else "std"
    if args.rule_frac:
        arm = f"route_{args.head_set}" if args.route else "rule_all"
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

    rows = distill_rows(tok, args.data, args.n_train, args.max_len, args.seed, args.rule_frac)
    log(f"[distill {arm}] {len(rows)} traces ({sum(r['ruled'] for r in rows)} ruled), {args.steps} steps x {args.bs * args.grad_acc} sequences")
    if args.rule_frac:
        train_ruled(model, tok, rows, heads if args.route else None, args, out)
        log(f"[distill {arm}] done -> {out}")
        return
    rows = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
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
