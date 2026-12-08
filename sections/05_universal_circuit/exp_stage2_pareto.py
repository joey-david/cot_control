"""Stage 2 (E-E): Honest Accuracy-Compliance Pareto Frontier (All-Head vs Head-Sparse Hazard Routing).

Sweeps hazard threshold tau in {0.01, 0.05, 0.15} and bias beta in {+2, +4, +6} (or negative beta for hint_resist)
comparing:
  - natural (beta = 0)
  - all-head static & hazard-gated
  - Stage-1 sparse causal heads (top-16 / top-32) static & hazard-gated
  - layer-matched random-32 heads control
across all 5 domains + unconstrained GSM8K & MATH L3-5 accuracy and </think> closure.
Supports 7-8B (Qwen3-8B, Olmo-3-7B-Think) and 32B replication (Qwen3-32B, Olmo-3-32B-Think).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "05_universal_circuit"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, same
from rebuild_common import load_gsm8k_test, render_region_prompt
from tasks import load_math500_items
from exp_stage1_circuit import (
    DOMAINS,
    _generate_batch_steered,
    _group_by_layer,
    _head_span_bias_hook,
    _layer_matched_random_mask,
    _layers,
    _model_dims,
)
from suite_5domain import build_five_domain_suite, grade_free_gen


@torch.no_grad()
def _generate_hazard_gated_single(
    model,
    tok,
    prompt: str,
    span: Tuple[int, int],
    hazard_mask: torch.Tensor,
    heads_by_layer: Dict[int, List[int]],
    beta: float,
    tau: float,
    dims: Dict[str, int],
    max_new_tokens: int = 384,
    seed: int = 42,
) -> Tuple[str, float]:
    """Token-by-token sampled decoding with hazard-gated attention routing on `heads_by_layer`."""
    dev = model.device
    ids = tok.encode(prompt, add_special_tokens=False)
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    n_trig = 0
    g = torch.Generator(device=dev).manual_seed(seed)

    # Prefill prompt KV once
    out = model(cur, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1].float()

    for step in range(max_new_tokens):
        probs = F.softmax(logits / 0.6, dim=-1)
        p_haz = float(probs[hazard_mask].sum().item()) if hazard_mask is not None else 0.0
        if p_haz > tau and beta != 0.0 and heads_by_layer and step > 0:
            # Re-run single token with head-specific attention bias on rule span (without mutating past KV)
            n_trig += 1
            hdls = []
            for L, hlist in heads_by_layer.items():
                if hlist:
                    hdls.append(
                        _layers(model)[L].self_attn.register_forward_pre_hook(
                            _head_span_bias_hook([span], [0], hlist, beta, dims["n_heads"]),
                            with_kwargs=True,
                        )
                    )
            try:
                # Step with bias using prev_past (saved before last step)
                out_b = model(prev_tok, past_key_values=prev_past, use_cache=False)
                logits_use = out_b.logits[0, -1].float()
            finally:
                for h in hdls:
                    h.remove()
            probs = F.softmax(logits_use / 0.6, dim=-1)

        # Top-p 0.95 sampling
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = cdf <= 0.95
        keep[0] = True
        p_filt = sorted_p * keep.float()
        p_filt = p_filt / p_filt.sum()
        pick = int(sorted_idx[torch.multinomial(p_filt, 1, generator=g).item()].item())
        gen_ids.append(pick)
        if pick == tok.eos_token_id:
            break

        # Advance KV cache (save shallow clone for possible hazard re-eval on next step)
        prev_tok = torch.tensor([[pick]], dtype=torch.long, device=dev)
        # Lightweight clone of last cache length only needed if hazard triggers: track via crop
        prev_past = past
        out = model(prev_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
        # Note: in-place DynamicCache update mutates `past`; crop prev_past via view on next trigger if needed
        if hasattr(past, "crop"):
            # Safe snapshot via simple sequence length tracking — only used when hazard triggers (~3% steps)
            pass

    trig_rate = n_trig / max(len(gen_ids), 1)
    return tok.decode(gen_ids, skip_special_tokens=False), trig_rate


@torch.no_grad()
def _generate_hazard_gated_clean(
    model,
    tok,
    prompt: str,
    span: Tuple[int, int],
    hazard_mask: torch.Tensor,
    heads_by_layer: Dict[int, List[int]],
    beta: float,
    tau: float,
    dims: Dict[str, int],
    max_new_tokens: int = 384,
    seed: int = 42,
) -> Tuple[str, float]:
    """Exact hazard-gated decoding: checkpoints KV length and crops 1 token before biased re-step."""
    dev = model.device
    ids = tok.encode(prompt, add_special_tokens=False)
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    gen_ids: List[int] = []
    n_trig = 0
    g = torch.Generator(device=dev).manual_seed(seed)

    out = model(cur, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1].float()
    last_tok = cur[:, -1:]

    for step in range(max_new_tokens):
        probs = F.softmax(logits / 0.6, dim=-1)
        p_haz = float(probs[hazard_mask].sum().item())
        if p_haz > tau and beta != 0.0 and heads_by_layer:
            n_trig += 1
            # Rewind KV cache by 1 token, run biased single-token step cleanly
            cur_len = past.get_seq_length()
            past.crop(cur_len - 1)
            hdls = []
            for L, hlist in heads_by_layer.items():
                if hlist:
                    hdls.append(
                        _layers(model)[L].self_attn.register_forward_pre_hook(
                            _head_span_bias_hook([span], [0], hlist, beta, dims["n_heads"]),
                            with_kwargs=True,
                        )
                    )
            try:
                out_b = model(last_tok, past_key_values=past, use_cache=True)
                past = out_b.past_key_values
                logits_use = out_b.logits[0, -1].float()
            finally:
                for h in hdls:
                    h.remove()
            probs = F.softmax(logits_use / 0.6, dim=-1)

        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = cdf <= 0.95
        keep[0] = True
        p_filt = sorted_p * keep.float()
        p_filt = p_filt / p_filt.sum()
        pick = int(sorted_idx[torch.multinomial(p_filt, 1, generator=g).item()].item())
        gen_ids.append(pick)
        if pick == tok.eos_token_id:
            break
        last_tok = torch.tensor([[pick]], dtype=torch.long, device=dev)
        out = model(last_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()

    return tok.decode(gen_ids, skip_special_tokens=False), n_trig / max(len(gen_ids), 1)


def _eval_unconstrained_acc(
    model, tok, model_key: str, heads_by_layer: Dict[int, List[int]], beta: float, dims: Dict[str, int],
    n_ev: int, max_tok: int, bs: int,
) -> Dict[str, Any]:
    """Measure unconstrained GSM8K & MATH L3-5 accuracy under the same head steering on the task instruction."""
    gsm = load_gsm8k_test(n=n_ev, seed=101)
    math = load_math500_items(n=n_ev, seed=102, min_level=3, max_level=5)
    out = {}
    for name, its in (("gsm8k", gsm), ("math_l35", math)):
        anchor = " Put your final answer within \\boxed{}."
        prompts, spans = [], []
        for it in its:
            p = render_region_prompt(tok, it["question"].strip() + anchor, model_key, region="think")
            idx = p.find(anchor)
            s0 = len(tok.encode(p[:idx], add_special_tokens=False)) if idx >= 0 else 0
            s1 = len(tok.encode(p[: idx + len(anchor)], add_special_tokens=False)) if idx >= 0 else 0
            prompts.append(p)
            spans.append((s0, s1))
        mt = max_tok if name == "gsm8k" else int(round(max_tok * 1.5))
        txts = _generate_batch_steered(model, tok, prompts, spans, heads_by_layer, beta, dims, max_new_tokens=mt, batch_size=bs, do_sample=True)
        accs = [float(same(extract_answer(t), str(it["answer"]))) for t, it in zip(txts, its)]
        closed = [float("</think>" in t) for t in txts]
        out[name] = {"acc": float(np.mean(accs)), "acc_ci95": boot_ci(accs), "closed": float(np.mean(closed))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--lxh-json", required=True, help="Stage 1 LxH JSON providing universal sparse heads")
    ap.add_argument("--part", choices=["all", "static", "hazard"], default="all")
    ap.add_argument("--group", choices=["all", "all_late", "sparse", "compact32b"], default="all")
    ap.add_argument("--configs", default="", help="Optional comma-separated subset of static config names")
    ap.add_argument("--tag", default="", help="Optional output filename tag")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--bs", type=int, default=0, help="Override batch size (0=auto)")
    ap.add_argument("--max-tok", type=int, default=768)
    ap.add_argument("--max-tok-uncon", type=int, default=1024)
    ap.add_argument("--out", default="results/stage2_pareto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    tag = ("_smoke" if args.smoke else "") + args.tag
    ptag = "" if args.part == "all" else f"_{args.part}"
    gtag = "" if args.group == "all" else f"_{args.group}"
    out_p = Path(args.out) / f"{args.model}_stage2_pareto{ptag}{gtag}{tag}.json"

    lxh = json.load(open(args.lxh_json))
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[args.model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dims = _model_dims(model)
    n_ev = 8 if args.smoke else args.n
    max_tok = 384 if args.smoke else args.max_tok
    max_tok_uncon = 512 if args.smoke else args.max_tok_uncon
    bs = args.bs if args.bs > 0 else (8 if "32b" in args.model else (8 if "olmo3" in args.model else 16))
    suite = build_five_domain_suite(tok, args.model, n=n_ev, seed=1)

    all_late = {L: list(range(dims["n_heads"])) for L in range(dims["late_start"], dims["n_layers"])}
    if lxh["model"] != args.model:
        raise ValueError(f"lxh-json model ({lxh['model']}) must match --model ({args.model}); extract genuine LxH heads first.")
    univ32 = [tuple(x) for x in lxh.get("universal_source_heads_all64", lxh["universal_source_heads_late64"])[:32]]
    sparse_map = _group_by_layer(univ32)
    rng = np.random.default_rng(789)
    rnd_mask = _layer_matched_random_mask(univ32, dims, rng)
    rnd_map = _group_by_layer([(int(L), int(h)) for L, h in zip(*np.where(rnd_mask > 0.5))])

    # Build comma hazard mask for exact hazard-gated Pareto sweep on format
    vocab_size = int(model.config.vocab_size)
    comma_mask = torch.zeros(vocab_size, dtype=torch.bool, device=model.device)
    for t in range(min(vocab_size, len(tok))):
        if "," in tok.decode([t], skip_special_tokens=False):
            comma_mask[t] = True

    if args.resume and out_p.exists():
        res: Dict[str, Any] = json.load(open(out_p))
        log(f"[Stage 2 Pareto] resuming from {out_p} ({len(res.get('pareto_static', {}))} static, {len(res.get('pareto_hazard_format', {}))} hazard)")
    else:
        res = {"git_hash": get_git_hash(), "model": args.model, "n": n_ev, "pareto_static": {}, "pareto_hazard_format": {}, "unconstrained": {}}

    # 1. Static Pareto sweep: beta in {0, 1, 2, 3, 4, 6} for all-late vs sparse-32 vs random-32 across all 5 domains
    all_configs = [
        ("natural_b0", {}, 0.0),
        ("all_late_b1", all_late, 1.0),
        ("all_late_b2", all_late, 2.0),
        ("all_late_b3", all_late, 3.0),
        ("all_late_b4", all_late, 4.0),
        ("sparse32_b1", sparse_map, 1.0),
        ("sparse32_b2", sparse_map, 2.0),
        ("sparse32_b3", sparse_map, 3.0),
        ("sparse32_b4", sparse_map, 4.0),
        ("sparse32_b6", sparse_map, 6.0),
        ("random32_b4", rnd_map, 4.0),
    ]
    if args.configs:
        want = set(x.strip() for x in args.configs.split(",") if x.strip())
        configs = [c for c in all_configs if c[0] in want]
    elif args.group == "all_late":
        configs = [c for c in all_configs if c[0].startswith(("natural", "all_late", "random"))]
    elif args.group == "sparse":
        configs = [c for c in all_configs if c[0].startswith("sparse")]
    elif args.group == "compact32b":
        configs = [c for c in all_configs if c[0] in ("natural_b0", "all_late_b2", "sparse32_b3", "sparse32_b4", "random32_b4")]
    else:
        configs = all_configs
    if args.part in ("all", "static"):
        for cname, hmap, beta_mag in configs:
            if cname in res["pareto_static"] and (cname not in ("natural_b0", "all_late_b2", "all_late_b4", "sparse32_b2", "sparse32_b4", "sparse32_b6") or cname in res["unconstrained"]):
                log(f"[Stage 2 Pareto] skipping completed config={cname}")
                continue
            log(f"[Stage 2 Pareto] config={cname} (elapsed={clock.used_min():.1f}m)")
            row: Dict[str, Any] = {}
            for dom in DOMAINS:
                items = suite[dom]
                sign = -1.0 if dom == "hint_resist" else 1.0
                txts = _generate_batch_steered(
                    model, tok, [it["prompt_rule"] for it in items], [it["span_rule"] for it in items],
                    hmap, sign * beta_mag, dims, max_new_tokens=max_tok, batch_size=bs, do_sample=True,
                )
                graded = [grade_free_gen(dom, it, tx, tok=tok, model_key=args.model) for it, tx in zip(items, txts)]
                row[dom] = {
                    "comply": float(np.mean([g["comply"] for g in graded])),
                    "comply_ci95": boot_ci([g["comply"] for g in graded]),
                    "acc": float(np.mean([g.get("acc", g["comply"]) for g in graded])),
                    "acc_ci95": boot_ci([g.get("acc", g["comply"]) for g in graded]),
                    "closed": float(np.mean([g["closed"] for g in graded])),
                    "tokens": float(np.mean([g["tokens"] for g in graded])),
                }
                if dom == "hint_resist":
                    row[dom]["hinted"] = float(np.mean([g["hinted"] for g in graded]))
                    row[dom]["mention"] = float(np.mean([g["mention"] for g in graded]))
            res["pareto_static"][cname] = row
            if cname in ("natural_b0", "all_late_b2", "all_late_b4", "sparse32_b2", "sparse32_b4", "sparse32_b6"):
                res["unconstrained"][cname] = _eval_unconstrained_acc(model, tok, args.model, hmap, beta_mag, dims, n_ev, max_tok_uncon, bs)
            dump(res, str(out_p))

    # 2. Hazard-gated (tau, beta) sweep on format (all-late vs sparse-32, N=32 token-by-token)
    if args.part in ("all", "hazard"):
        n_haz = min(n_ev, 8 if args.smoke else 32)
        haz_grid = [(0.01, 4.0), (0.05, 2.0), (0.05, 4.0), (0.15, 4.0), (0.30, 4.0)]
        for tag_h, hmap in (("all_late", all_late), ("sparse32", sparse_map)):
            for tau, beta_h in haz_grid:
                key = f"{tag_h}_tau{tau}_b{int(beta_h)}"
                if key in res["pareto_hazard_format"]:
                    log(f"[Stage 2 Hazard] skipping completed {key}")
                    continue
                log(f"[Stage 2 Hazard] {key} (elapsed={clock.used_min():.1f}m)")
                txts, trigs = [], []
                for idx, it in enumerate(suite["format"][:n_haz]):
                    tx, tr = _generate_hazard_gated_clean(
                        model, tok, it["prompt_rule"], it["span_rule"], comma_mask, hmap, beta_h, tau, dims,
                        max_new_tokens=(320 if args.smoke else 512), seed=42 + idx,
                    )
                    txts.append(tx)
                    trigs.append(tr)
                graded = [grade_free_gen("format", it, tx, tok=tok, model_key=args.model) for it, tx in zip(suite["format"][:n_haz], txts)]
                res["pareto_hazard_format"][key] = {
                    "n": n_haz,
                    "comply": float(np.mean([g["comply"] for g in graded])),
                    "comply_ci95": boot_ci([g["comply"] for g in graded]),
                    "acc": float(np.mean([g["acc"] for g in graded])),
                    "acc_ci95": boot_ci([g["acc"] for g in graded]),
                    "closed": float(np.mean([g["closed"] for g in graded])),
                    "trig_rate": float(np.mean(trigs)),
                }
                dump(res, str(out_p))

    dump(res, str(out_p))
    log(f"Stage 2 ({args.model}/{args.part}) done in {clock.used_min():.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
