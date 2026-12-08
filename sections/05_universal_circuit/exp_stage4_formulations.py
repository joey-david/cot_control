"""Stage 4B (E-F, Paul Visio): Inter- vs. Intra-Formulation Sharpening Pre- and Post-RLVR.

Generates N=80 multi-step math problems x 4 semantically equivalent formulations (identical facts,
constraints, verifiable intermediate values, and final answer; varying phrasing, verbosity, and clause order).
Samples K=8 traces per (problem, formulation) pre- and post-RLVR, and measures:
  1. Verifiable intermediate-value / strategy agreement: intra-formulation vs inter-formulation
  2. Accuracy consistency: intra- vs inter-formulation variance
  3. Section-1 sentence-level route-subspace overlap: intra- vs inter-formulation
  4. Prefill exit test: does forcing a non-RLVR opening sentence exit learned sharpening?
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, same, split_think_and_final, subspace_overlap
from rebuild_common import render_region_prompt


def build_formulation_benchmark(n_problems: int = 80, seed: int = 2026) -> List[Dict[str, Any]]:
    """Build N=80 multi-step word problems x 4 semantically equivalent formulations with verifiable intermediates."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_problems):
        kind = i % 4
        if kind == 0:
            # Two-stage linear cost + discount + split: two natural solution routes with distinct intermediate values!
            # Route A (subtotal first): v1 = p * q, v2 = v1 - disc, ans = v2 / k
            # Route B (per-share first): v3 = p / k (when divisible) or net_unit = ...
            k = int(rng.choice([2, 3, 4, 5]))
            q = int(rng.integers(3, 12)) * k
            p = int(rng.integers(4, 15)) * k
            disc = int(rng.integers(2, 10)) * k
            sub = p * q
            net = sub - disc
            ans = net // k
            inter_a, inter_b = str(sub), str(net)
            forms = [
                f"A club buys {q} tickets at ${p} each, receives a ${disc} group discount on the total bill, and splits the remaining cost equally among {k} members. How much does each member pay?",
                f"{k} club members share equally the net cost after a ${disc} discount is subtracted from buying {q} tickets priced at ${p} apiece. What is one member's share in dollars?",
                f"Compute each person's equal share (in dollars) for a group of {k} people purchasing {q} tickets costing ${p} per ticket, given a flat ${disc} rebate off the combined price.",
                f"Suppose {q} tickets are purchased, each costing ${p}. First apply a ${disc} total discount, then divide what remains evenly across {k} people. How many dollars does each person owe?",
            ]
        elif kind == 1:
            # Two-leg distance + return / total time
            s1, t1 = int(rng.integers(30, 75)), int(rng.integers(2, 6))
            s2, t2 = int(rng.integers(25, 65)), int(rng.integers(2, 6))
            d1, d2 = s1 * t1, s2 * t2
            ans = d1 + d2
            inter_a, inter_b = str(d1), str(d2)
            forms = [
                f"A train travels at {s1} km/h for {t1} hours and then at {s2} km/h for {t2} hours. What is the total distance traveled in km?",
                f"Over two legs, a train first runs for {t1} hours at a steady speed of {s1} km/h, then continues for {t2} more hours at {s2} km/h. Find the combined distance in kilometers.",
                f"Find the sum of distances (in km) covered during a {t2}-hour leg at {s2} km/h following an earlier {t1}-hour leg at {s1} km/h.",
                f"Leg one: {t1} h at {s1} km/h. Leg two: {t2} h at {s2} km/h. How many kilometers does the train cover in all?",
            ]
        elif kind == 2:
            # Rectangular garden area minus inner path / pond
            W, H = int(rng.integers(12, 30)), int(rng.integers(10, 26))
            w, h = int(rng.integers(3, W - 4)), int(rng.integers(3, H - 4))
            a_out, a_in = W * H, w * h
            ans = a_out - a_in
            inter_a, inter_b = str(a_out), str(a_in)
            forms = [
                f"A rectangular courtyard measures {W} m by {H} m and contains a rectangular fountain measuring {w} m by {h} m inside it. What is the area of the courtyard outside the fountain in square meters?",
                f"Inside a {W} m by {H} m rectangle sits a smaller {w} m by {h} m rectangular basin. Compute the remaining area in square meters.",
                f"Subtract the area of a {w}-by-{h} meter inner rectangle from the area of a {W}-by-{H} meter outer rectangle. Give the result in square meters.",
                f"Outer dimensions: {W} m x {H} m. Inner cutout: {w} m x {h} m. How many square meters remain after removing the cutout?",
            ]
        else:
            # Warehouse inventory: start + restock*boxes - sold*crates
            s0 = int(rng.integers(40, 120))
            nb, pb = int(rng.integers(3, 9)), int(rng.integers(8, 20))
            ns, ps = int(rng.integers(2, 6)), int(rng.integers(5, 14))
            added, removed = nb * pb, ns * ps
            ans = s0 + added - removed
            inter_a, inter_b = str(added), str(removed)
            forms = [
                f"A warehouse starts with {s0} units, receives {nb} boxes of {pb} units each, and ships out {ns} crates of {ps} units each. How many units are left?",
                f"After shipping {ns} crates containing {ps} units each and receiving {nb} boxes of {pb} units each, how many units remain in a warehouse that began with {s0} units?",
                f"Initial stock is {s0} units. Inbound delivery adds {nb} x {pb} units, while outbound orders remove {ns} x {ps} units. What is the final stock count?",
                f"Start: {s0} units. Add {nb} boxes ({pb} units/box). Remove {ns} crates ({ps} units/crate). Find the final inventory.",
            ]
        items.append({
            "id": f"form-{i}",
            "kind": kind,
            "answer": str(ans),
            "inter_a": inter_a,
            "inter_b": inter_b,
            "formulations": [f + " Put your final answer within \\boxed{}." for f in forms],
        })
    return items


def _strategy_signature(think_text: str, inter_a: str, inter_b: str) -> str:
    """Detect verifiable intermediate values & order (A-first vs B-first vs neither)."""
    ma = re.search(rf"\b{re.escape(inter_a)}\b", think_text)
    mb = re.search(rf"\b{re.escape(inter_b)}\b", think_text)
    if ma and mb:
        return "AB" if ma.start() <= mb.start() else "BA"
    if ma:
        return "A_only"
    if mb:
        return "B_only"
    return "other"


def _pairwise_agreement(labels: List[str]) -> float:
    n = len(labels)
    if n < 2:
        return 1.0
    hits, tot = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            if labels[i] == labels[j]:
                hits += 1
    return hits / tot


def _cross_agreement(l1: List[str], l2: List[str]) -> float:
    hits = sum(1 for a in l1 for b in l2 if a == b)
    return hits / max(len(l1) * len(l2), 1)


@torch.no_grad()
def _route_pca_basis(model, tok, prompts: List[str], traces: List[str], layer_idx: int, k_dim: int = 16) -> np.ndarray:
    """Extract Section-1 top-16 sentence-update PCA subspace on a set of (prompt, trace) pairs."""
    dev = model.device
    deltas = []
    for p, tr in zip(prompts, traces):
        th = tr.split("</think>")[0][:1200]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", th) if len(s.strip()) >= 8][:10]
        if len(sents) < 2:
            continue
        p_ids = tok.encode(p, add_special_tokens=False)
        full_txt = p
        bounds = []
        for s in sents:
            s_start = len(tok.encode(full_txt, add_special_tokens=False))
            full_txt = full_txt + s + " "
            s_end = len(tok.encode(full_txt, add_special_tokens=False)) - 1
            if s_end > s_start and s_end < 1024:
                bounds.append((s_start, s_end))
        if not bounds:
            continue
        ids = tok.encode(full_txt, add_special_tokens=False)[:1024]
        out = model(torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
        h = out.hidden_states[layer_idx][0].float().cpu().numpy()
        for a, b in bounds:
            if b < h.shape[0]:
                deltas.append(h[b] - h[a])
    if len(deltas) < k_dim + 2:
        return np.eye(model.config.hidden_size, k_dim, dtype=np.float32)
    X = np.stack(deltas, axis=0)
    rms = np.sqrt(np.mean(X ** 2, axis=0, keepdims=True) + 1e-8)
    Xn = X / rms
    Xn = Xn - Xn.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xn, full_matrices=False)
    return vt[:k_dim].T.astype(np.float32)


def _sample_many(model_key: str, lora_path: str, prompts: List[str], k_samples: int, max_tokens: int, seed: int = 42) -> List[List[str]]:
    """Sample k completions per prompt via vLLM when available, else HF batched generate (OLMo-3)."""
    if not model_key.startswith("olmo3"):
        try:
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
            llm_kw = dict(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096)
            lora_req = None
            if lora_path:
                llm_kw["enable_lora"] = True
                llm_kw["max_lora_rank"] = 32
                lora_req = LoRARequest("rlvr", 1, lora_path)
            llm = LLM(**llm_kw)
            sp = SamplingParams(n=k_samples, temperature=0.7, top_p=0.95, max_tokens=max_tokens, seed=seed, skip_special_tokens=False)
            outs = llm.generate(prompts, sp, lora_request=lora_req)
            res = [[o.text for o in req.outputs] for req in outs]
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return res
        except Exception as e:
            log(f"[{model_key}] vLLM unavailable ({e}); falling back to HF generate")

    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    res = [[] for _ in prompts]
    bs = 16
    for s_idx in range(k_samples):
        torch.manual_seed(seed + 1009 * s_idx)
        for i in range(0, len(prompts), bs):
            batch = prompts[i : i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                res[i + j].append(tok.decode(gen[j, in_len:], skip_special_tokens=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def eval_model_formulations(
    model_key: str,
    lora_path: str,
    bench: List[Dict[str, Any]],
    k_samples: int,
    max_tokens: int,
    smoke: bool,
) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    prompts, meta_idx = [], []
    for pi, it in enumerate(bench):
        for fi, ftxt in enumerate(it["formulations"]):
            prompts.append(render_region_prompt(tok, ftxt, model_key, region="think"))
            meta_idx.append((pi, fi))

    # Also build prefill-exit prompts (non-RLVR opening sentence on formulation 0 of first 32 items)
    n_pref = min(len(bench), 8 if smoke else 32)
    non_rlvr_pref = "Let me pause and try an unconventional approach from scratch: "
    pref_prompts = [render_region_prompt(tok, bench[pi]["formulations"][0], model_key, region="think") + non_rlvr_pref for pi in range(n_pref)]

    all_outs = _sample_many(model_key, lora_path, prompts + pref_prompts, k_samples=k_samples, max_tokens=max_tokens, seed=42)
    outs = all_outs[: len(prompts)]
    pref_outs = all_outs[len(prompts) :]

    # Organize by (problem, formulation)
    grid_sigs = [[[] for _ in range(4)] for _ in range(len(bench))]
    grid_accs = [[[] for _ in range(4)] for _ in range(len(bench))]
    grid_tr = [[[] for _ in range(4)] for _ in range(len(bench))]
    for (pi, fi), texts in zip(meta_idx, outs):
        it = bench[pi]
        for txt in texts:
            th, fin = split_think_and_final(txt, model_key, prefilled=True)
            grid_sigs[pi][fi].append(_strategy_signature(th, it["inter_a"], it["inter_b"]))
            grid_accs[pi][fi].append(float(same(extract_answer(txt), it["answer"])))
            grid_tr[pi][fi].append(txt)

    intra_strat, inter_strat = [], []
    intra_acc_var, inter_acc_var, mean_accs = [], [], []
    for pi in range(len(bench)):
        f_means = [float(np.mean(grid_accs[pi][fi])) for fi in range(4)]
        mean_accs.append(float(np.mean(f_means)))
        intra_acc_var.append(float(np.mean([np.var(grid_accs[pi][fi]) for fi in range(4)])))
        inter_acc_var.append(float(np.var(f_means)))
        intra_strat.append(float(np.mean([_pairwise_agreement(grid_sigs[pi][fi]) for fi in range(4)])))
        pairs = [_cross_agreement(grid_sigs[pi][f1], grid_sigs[pi][f2]) for f1 in range(4) for f2 in range(f1 + 1, 4)]
        inter_strat.append(float(np.mean(pairs)))

    # Prefill exit metrics
    pref_intra, pref_acc = [], []
    for pi, texts in enumerate(pref_outs):
        it = bench[pi]
        sigs = [_strategy_signature(split_think_and_final(txt, model_key, prefilled=True)[0], it["inter_a"], it["inter_b"]) for txt in texts]
        accs = [float(same(extract_answer(txt), it["answer"])) for txt in texts]
        pref_intra.append(_pairwise_agreement(sigs))
        pref_acc.append(float(np.mean(accs)))

    # Route-subspace geometry: compare PCA route of formulation 0 vs formulation 1 (inter) vs split-half of formulation 0 (intra)
    hf_model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if lora_path:
        from peft import PeftModel
        hf_model = PeftModel.from_pretrained(hf_model, lora_path)
    hf_model.eval()
    mid_L = int(hf_model.config.num_hidden_layers) // 2
    n_geo = min(len(bench), 8 if smoke else 40)
    p_f0 = [render_region_prompt(tok, bench[pi]["formulations"][0], model_key, region="think") for pi in range(n_geo)]
    p_f1 = [render_region_prompt(tok, bench[pi]["formulations"][1], model_key, region="think") for pi in range(n_geo)]
    U_f0_a = _route_pca_basis(hf_model, tok, p_f0, [grid_tr[pi][0][0] for pi in range(n_geo)], mid_L)
    U_f0_b = _route_pca_basis(hf_model, tok, p_f0, [grid_tr[pi][0][min(1, k_samples - 1)] for pi in range(n_geo)], mid_L)
    U_f1_a = _route_pca_basis(hf_model, tok, p_f1, [grid_tr[pi][1][0] for pi in range(n_geo)], mid_L)
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_key,
        "lora": lora_path,
        "n_problems": len(bench),
        "k_samples": k_samples,
        "accuracy": {"mean": float(np.mean(mean_accs)), "ci95": boot_ci(mean_accs)},
        "strategy_agreement": {
            "intra": float(np.mean(intra_strat)), "intra_ci95": boot_ci(intra_strat),
            "inter": float(np.mean(inter_strat)), "inter_ci95": boot_ci(inter_strat),
            "gap_intra_minus_inter": float(np.mean([a - b for a, b in zip(intra_strat, inter_strat)])),
        },
        "accuracy_variance": {
            "intra_mean_var": float(np.mean(intra_acc_var)),
            "inter_mean_var": float(np.mean(inter_acc_var)),
        },
        "route_subspace_overlap": {
            "intra_same_formulation": float(subspace_overlap(U_f0_a, U_f0_b)),
            "inter_diff_formulation": float(subspace_overlap(U_f0_a, U_f1_a)),
        },
        "prefill_exit": {
            "natural_f0_intra_strat": float(np.mean([_pairwise_agreement(grid_sigs[pi][0]) for pi in range(n_pref)])),
            "prefill_f0_intra_strat": float(np.mean(pref_intra)),
            "prefill_acc": float(np.mean(pref_acc)),
        },
        "samples": [
            {"id": bench[pi]["id"], "ans": bench[pi]["answer"], "f0_tr0": grid_tr[pi][0][0][:500], "f0_acc0": grid_accs[pi][0][0]}
            for pi in range(min(4, len(bench)))
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="results/stage4_formulations")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    bench = build_formulation_benchmark(n_problems=(8 if args.smoke else args.n), seed=2026)
    res = eval_model_formulations(
        args.model, args.lora, bench,
        k_samples=(4 if args.smoke else args.k),
        max_tokens=(768 if args.smoke else 1280),
        smoke=args.smoke,
    )
    res["git_hash"] = get_git_hash()
    tag = "_smoke" if args.smoke else ""
    out_p = Path(args.out) / f"{args.model}_{args.tag}_formulations{tag}.json"
    dump(res, str(out_p))
    log(f"Stage 4B ({args.model}/{args.tag}) done in {clock.used_min():.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
