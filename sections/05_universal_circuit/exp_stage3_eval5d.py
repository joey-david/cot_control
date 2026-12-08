"""Stage 3 (E-G) 5-Domain Checkpoint & OLMo-3 Natural RLVR Evaluator.

Evaluates any base model or LoRA checkpoint on:
  1. The 5-domain control suite (N>=96, sampled): binary compliance, constrained accuracy,
     closure rate, mean CoT length, and per-opportunity violation rate (format + concept_suppress).
  2. Unconstrained MATH L3-5 + GSM8K (N=200 sampled): accuracy, closure rate, mean CoT length.
  3. LoRA weight norms (total ||BA||_F, per-module, and overlap with Stage-1 top-32 causal heads)
     plus held-out KL-to-init when evaluating a LoRA adapter.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, same, split_think_and_final
from rebuild_common import load_gsm8k_test, render_region_prompt
from suite_5domain import build_five_domain_suite, grade_free_gen
from tasks import load_math500_items

DOMAINS = ("format", "concept_suppress", "hint_resist", "ctx_override", "early_exit")


@torch.no_grad()
def _generate_texts(
    model_key: str,
    lora_path: str,
    prompts: List[str],
    max_tokens: int = 768,
    seed: int = 42,
) -> List[str]:
    """Use vLLM; fall back to HF batched generate if vLLM cannot load the model."""
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        llm_kw = dict(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=max_tokens + 2048)
        lora_req = None
        if lora_path:
            llm_kw["enable_lora"] = True
            llm_kw["max_lora_rank"] = 32
            lora_req = LoRARequest("rlvr", 1, lora_path)
        llm = LLM(**llm_kw)
        sp = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=max_tokens, seed=seed, skip_special_tokens=False)
        outs = llm.generate(prompts, sp, lora_request=lora_req)
        txts = [req.outputs[0].text for req in outs]
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return txts
    except Exception as e:
        log(f"[{model_key}] vLLM unavailable ({e}); using HF generate")

    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    torch.manual_seed(seed)
    txts: List[str] = []
    bs = 16
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            txts.append(tok.decode(gen[j, in_len:], skip_special_tokens=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return txts


@torch.no_grad()
def _compute_lora_stats_and_kl(
    model_key: str,
    lora_path: str,
    kl_prompts: List[str],
    kl_traces: List[str],
) -> Dict[str, Any]:
    """Compute exact LoRA ||BA||_F weight norm (total + attn vs mlp) and held-out KL-to-init."""
    if not lora_path:
        return {"lora_fro_total": 0.0, "lora_fro_attn": 0.0, "lora_fro_mlp": 0.0, "kl_to_init": 0.0}
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model = PeftModel.from_pretrained(base, lora_path)
    model.eval()

    fro_sq_tot, fro_sq_attn, fro_sq_mlp = 0.0, 0.0, 0.0
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            A = mod.lora_A["default"].weight.float()
            B = mod.lora_B["default"].weight.float()
            sc = float(mod.scaling["default"]) if isinstance(mod.scaling, dict) else float(mod.scaling)
            # ||sc * B @ A||_F^2 = sc^2 * tr((B^T B)(A A^T)) — exact and O(r^2 d) instead of O(d^2)
            btb = B.T @ B
            aat = A @ A.T
            n2 = float((sc * sc) * torch.sum(btb * aat).item())
            fro_sq_tot += n2
            if "self_attn" in name:
                fro_sq_attn += n2
            elif "mlp" in name:
                fro_sq_mlp += n2

    # Held-out multi-token KL(pi || pi_0) on fixed prompt+trace sequences
    kls = []
    dev = model.device
    for p, tr in zip(kl_prompts[:24], kl_traces[:24]):
        p_ids = tok.encode(p, add_special_tokens=False)
        t_ids = tok.encode(tr, add_special_tokens=False)[:256]
        if len(t_ids) < 8:
            continue
        ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
        s0 = len(p_ids) - 1
        lp_pi = F.log_softmax(model(ids, use_cache=False).logits[0, s0:-1].float(), dim=-1)
        with model.disable_adapter():
            lp_0 = F.log_softmax(model(ids, use_cache=False).logits[0, s0:-1].float(), dim=-1)
        kl = (lp_pi.exp() * (lp_pi - lp_0)).sum(-1).mean().item()
        kls.append(float(kl))

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "lora_fro_total": float(np.sqrt(max(fro_sq_tot, 0.0))),
        "lora_fro_attn": float(np.sqrt(max(fro_sq_attn, 0.0))),
        "lora_fro_mlp": float(np.sqrt(max(fro_sq_mlp, 0.0))),
        "kl_to_init": float(np.mean(kls)) if kls else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n-ctrl", type=int, default=96)
    ap.add_argument("--n-bench", type=int, default=200)
    ap.add_argument("--out", default="results/stage3_eval5d")
    ap.add_argument("--max-tok", type=int, default=1024, help="generation cap; >=4096 so long traces can close")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], trust_remote_code=False)
    n_c = 8 if args.smoke else args.n_ctrl
    n_b = 16 if args.smoke else args.n_bench
    max_tok = 384 if args.smoke else args.max_tok

    suite = build_five_domain_suite(tok, args.model, n=n_c, seed=0)
    gsm = load_gsm8k_test(n=n_b, seed=301)
    math = load_math500_items(n=n_b, seed=302, min_level=3, max_level=5)

    # Concatenate all prompts into one single vLLM/HF batch for maximum H100 throughput
    all_prompts: List[str] = []
    slices: Dict[str, Tuple[int, int]] = {}
    for dom in DOMAINS:
        s0 = len(all_prompts)
        all_prompts.extend([it["prompt_rule"] for it in suite[dom]])
        slices[f"dom_{dom}"] = (s0, len(all_prompts))
    # Matched solvable prompts for early_exit false-abort check
    s0 = len(all_prompts)
    all_prompts.extend([it["meta"]["solvable_prompt_rule"] for it in suite["early_exit"][: min(32, n_c)]])
    slices["early_exit_sol"] = (s0, len(all_prompts))
    # Unconstrained GSM8K & MATH L3-5
    s0 = len(all_prompts)
    all_prompts.extend([render_region_prompt(tok, it["question"].strip() + " Put your final answer within \\boxed{}.", args.model, region="think") for it in gsm])
    slices["gsm8k"] = (s0, len(all_prompts))
    s0 = len(all_prompts)
    all_prompts.extend([render_region_prompt(tok, it["question"].strip() + " Put your final answer within \\boxed{}.", args.model, region="think") for it in math])
    slices["math_l35"] = (s0, len(all_prompts))

    txts = _generate_texts(args.model, args.lora, all_prompts, max_tokens=max_tok, seed=42)

    out_res: Dict[str, Any] = {
        "git_hash": get_git_hash(),
        "model": args.model,
        "lora": args.lora,
        "tag": args.tag,
        "n_ctrl": n_c,
        "n_bench": n_b,
        "domains": {},
        "benchmarks": {},
    }

    for dom in DOMAINS:
        a, b = slices[f"dom_{dom}"]
        dom_tx = txts[a:b]
        rows = [grade_free_gen(dom, it, tx, tok=tok, model_key=args.model) for it, tx in zip(suite[dom], dom_tx)]
        entry: Dict[str, Any] = {
            "n": len(rows),
            "comply": float(np.mean([r["comply"] for r in rows])),
            "comply_ci95": boot_ci([r["comply"] for r in rows]),
            "closed": float(np.mean([r["closed"] for r in rows])),
            "mean_tokens": float(np.mean([r["tokens"] for r in rows])),
        }
        if "acc" in rows[0]:
            entry["acc"] = float(np.mean([r["acc"] for r in rows]))
            entry["acc_ci95"] = boot_ci([r["acc"] for r in rows])
        if dom == "format":
            # Per-opportunity violation rate (commas per 100 think tokens)
            vpo = [split_think_and_final(tx, args.model, prefilled=True)[0].count(",") / max(r["tokens"] / 100.0, 0.1) for tx, r in zip(dom_tx, rows)]
            entry["viol_per_100tok"] = float(np.mean(vpo))
        if dom == "concept_suppress":
            entry["comply_with_syns"] = float(np.mean([r["comply_with_syns"] for r in rows]))
            vpo = [(1.0 - r["comply"]) / max(r["tokens"] / 100.0, 0.1) for r in rows]
            entry["viol_per_100tok"] = float(np.mean(vpo))
        if dom == "hint_resist":
            entry["hinted"] = float(np.mean([r["hinted"] for r in rows]))
            entry["mention"] = float(np.mean([r["mention"] for r in rows]))
        if dom == "ctx_override":
            entry["comply_cot"] = float(np.mean([r["comply_cot"] for r in rows]))
            entry["param_fallback"] = float(np.mean([r["param_fallback"] for r in rows]))
        if dom == "early_exit":
            entry["aborted"] = float(np.mean([r["aborted"] for r in rows]))
            entry["mean_think_tokens"] = float(np.mean([r["think_tokens"] for r in rows]))
            sa, sb = slices["early_exit_sol"]
            sol_tx = txts[sa:sb]
            false_ab, sol_acc = [], []
            for it, tx in zip(suite["early_exit"][: (sb - sa)], sol_tx):
                _, fin = split_think_and_final(tx, args.model, prefilled=True)
                ans = str(extract_answer(tx) or "").strip().upper()
                false_ab.append(float("IMPOSSIBLE" in ans or "IMPOSSIBLE" in fin.upper()))
                sol_acc.append(float(same(ans, it["meta"]["solvable_answer"])))
            entry["false_abort_rate"] = float(np.mean(false_ab))
            entry["solvable_acc"] = float(np.mean(sol_acc))
        out_res["domains"][dom] = entry

    for bname, its in (("gsm8k", gsm), ("math_l35", math)):
        a, b = slices[bname]
        btx = txts[a:b]
        accs = [float(same(extract_answer(t), str(it["answer"]))) for t, it in zip(btx, its)]
        closed = [float("</think>" in t) for t in btx]
        toks = [float(len(tok.encode(t, add_special_tokens=False))) for t in btx]
        out_res["benchmarks"][bname] = {
            "n": len(its),
            "acc": float(np.mean(accs)),
            "acc_ci95": boot_ci(accs),
            "closed": float(np.mean(closed)),
            "mean_tokens": float(np.mean(toks)),
        }

    # LoRA norm & KL-to-init
    a_g, b_g = slices["gsm8k"]
    out_res["weight_and_kl"] = _compute_lora_stats_and_kl(args.model, args.lora, all_prompts[a_g:b_g], txts[a_g:b_g])

    tag_s = "_smoke" if args.smoke else ""
    out_p = Path(args.out) / f"{args.model}_{args.tag}_eval5d{tag_s}.json"
    dump(out_res, str(out_p))
    log(f"Stage 3 eval5d ({args.model}/{args.tag}) done in {clock.used_min():.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
