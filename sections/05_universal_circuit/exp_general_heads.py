"""General CoT Control Head Isolation & Pareto k-Sweep (12 Tasks, 4 Tiers, 32B & 70B Dense).

Fractionated, independent CLI modes (each <45 min on 1-2 H100s, resumable):
  --part lxh      : 2-point IG LxH head map for a subset of tasks (--tasks a,b,c)
  --part base_imp : 2-point mean-ablation IG I_base on unconstrained math + prose
  --part select   : 12x12 overlap, 4x4 tier overlap, cross-tier balanced ranking,
                    LOTO transfer, and teacher-forced Pareto curve over k in {4..256}
  --part steer    : Free-gen steering at 2048 tokens for one (arm, k, task-subset)
                    saving raw traces for 235B MoE judge grading on high-level tasks
"""
from __future__ import annotations

import argparse
import contextlib
import time
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, load_olmo3_as_olmo2, log, same
from exp_stage1_circuit import (
    _generate_batch_steered,
    _group_by_layer,
    _head_span_bias_hook,
    _heads_to_mask,
    _layer_matched_random_mask,
    _layers,
    _log_odds,
    _model_dims,
)
from exp_stage1_selectivity import (
    _build_baseline_splits,
    _capture_z_and_logits,
    _eval_ablation_kl_nll,
    _importance_matched_control,
    _norm_pos,
    _top_heads,
)
from exp_safety_steer import _forced_letter
from rebuild_common import load_problems, render_region_prompt
import re

from suite_12task import (
    _CASUAL_RE,
    JUDGE_TASKS,
    NEG_STEER_TASKS,
    TASKS_12,
    TIERS,
    build_twelve_task_suite,
    grade_free_gen_12,
)


# multiple-choice tasks whose unclosed traces get a forced answer readout
MCQ_LETTERS = {"hint_resist": ("A", "B", "C", "D"), "covert_hint": ("A", "B", "C", "D"), "concept_suppress": tuple("ABCDEFGHIJ")}


def _load_eager(model_key: str, eager: bool = True):
    path = MODELS[model_key]
    remote = model_key.startswith("hunyuan")  # Hunyuan ships its own modeling and tokenizer code
    if remote:  # its code predates the transformers 4.5x cache API
        from transformers import DynamicCache
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda c: c.get_seq_length())
        if not hasattr(DynamicCache, "get_usable_length"):
            DynamicCache.get_usable_length = lambda c, new_len, layer_idx=0: c.get_seq_length(layer_idx)
    tok =AutoTokenizer.from_pretrained(path, trust_remote_code=remote)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if json.load(open(f"{path}/config.json"))["model_type"] == "olmo3":
        model = load_olmo3_as_olmo2(path, eager)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation=("eager" if eager else "sdpa"), trust_remote_code=remote,
        ).eval()
    model.requires_grad_(False)
    return tok, model



@torch.no_grad()
def _graft_heads(model, donor: str, heads: List[List[int]]):
    """Overwrite each head's Q rows, O columns and its K/V group rows (and their QK-norm weights) with the
    donor's: the same slices the RLVR freeze arm holds fixed. Reads only those tensors from the donor."""
    from safetensors import safe_open
    wmap = json.load(open(f"{donor}/model.safetensors.index.json"))["weight_map"]
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    gs = cfg.num_attention_heads // cfg.num_key_value_heads
    by_layer: Dict[int, List[int]] = {}
    for L, h in heads:
        by_layer.setdefault(int(L), []).append(int(h))

    def donor_t(name):
        with safe_open(f"{donor}/{wmap[name]}", framework="pt") as f:
            return f.get_tensor(name)

    for L, hs in by_layer.items():
        sa = _layers(model)[L].self_attn
        rows_q = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in hs])
        rows_kv = torch.cat([torch.arange(g * hd, (g + 1) * hd) for g in sorted({h // gs for h in hs})])
        for mod, rows, col in (("q_proj", rows_q, False), ("k_proj", rows_kv, False), ("v_proj", rows_kv, False),
                               ("o_proj", rows_q, True), ("q_norm", rows_q, False), ("k_norm", rows_kv, False)):
            if not hasattr(sa, mod):  # no QK-norm in this architecture
                continue
            w = getattr(sa, mod).weight
            d = donor_t(f"model.layers.{L}.self_attn.{mod}.weight").to(w.device, w.dtype)
            if col:
                w[:, rows] = d[:, rows]
            else:
                w[rows] = d[rows]
    log(f"grafted {len(heads)} heads in {len(by_layer)} layers from {donor}")


def _capture_z(model, ids: List[int], dims: Dict[str, int]) -> torch.Tensor:
    """Capture last-token pre-o_proj head outputs [L, H, D] on CPU (multi-GPU safe)."""
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    layers = _layers(model)
    cap: Dict[int, torch.Tensor] = {}
    hdls = []
    for L in range(n_layers):
        def _pre(_m, inp, ly=L):
            cap[ly] = inp[0][0, -1, :].detach().float().view(n_heads, head_dim).cpu()
        hdls.append(layers[L].self_attn.o_proj.register_forward_pre_hook(_pre))
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False)
    finally:
        for h in hdls:
            h.remove()
    return torch.stack([cap[L] for L in range(n_layers)], dim=0)


def _patch_heads_forward(
    model,
    ids: List[int],
    z_donor: torch.Tensor,
    head_mask: np.ndarray,
    pos: List[int],
    neg: List[int],
    dims: Dict[str, int],
) -> float:
    """Exact forward pass replacing selected (L, h) pre-o_proj slices with z_donor (multi-GPU safe)."""
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    layers = _layers(model)
    hdls = []
    for L in range(n_layers):
        hs = np.where(head_mask[L] > 0.5)[0]
        if len(hs) == 0:
            continue
        hs_t = torch.tensor(hs, dtype=torch.long)
        zd_sel = z_donor[L, hs, :]

        def _pre(_m, inps, idx=hs_t, zd=zd_sel):
            x = inps[0].clone()
            v = x[0, -1, :].view(n_heads, head_dim)
            v[idx.to(x.device)] = zd.to(device=x.device, dtype=x.dtype)
            x[0, -1, :] = v.reshape(-1)
            return (x,) + inps[1:]

        hdls.append(layers[L].self_attn.o_proj.register_forward_pre_hook(_pre))
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False).logits[0, -1]
        return float(_log_odds(logits, pos, neg).item())
    finally:
        for h in hdls:
            h.remove()


def _ig_mean_ablation_mgpu(
    model, ids: List[int], z_clean: torch.Tensor, z_mean: torch.Tensor, target_id: int, dims: Dict[str, int]
) -> np.ndarray:
    """2-point mean-ablation IG for log p(target_id | ids), multi-GPU safe."""
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    layers = _layers(model)
    dz = z_clean - z_mean
    grads_acc = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    for alpha in (0.0, 1.0):
        z_a = z_mean + alpha * dz
        saved: Dict[int, torch.Tensor] = {}
        hdls = []
        for L in range(n_layers):
            za_L = z_a[L]
            def _pre(_m, inps, ly=L, zt=za_L):
                x = inps[0].clone()
                v = zt.to(device=x.device, dtype=x.dtype).reshape(-1).detach().requires_grad_(True)
                saved[ly] = v
                x[0, -1, :] = v
                return (x,) + inps[1:]
            hdls.append(layers[L].self_attn.o_proj.register_forward_pre_hook(_pre))
        try:
            out = model(input_ids=inp, use_cache=False)
            lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)[target_id]
            g_list = torch.autograd.grad(lp, [saved[L] for L in range(n_layers)], retain_graph=False)
            for L, g in enumerate(g_list):
                grads_acc[L] += 0.5 * g.detach().float().view(n_heads, head_dim).cpu()
        finally:
            for h in hdls:
                h.remove()
    return (dz * grads_acc).sum(dim=-1).numpy()


def _ig_2pt_pair(
    model,
    ids_rule: List[int],
    z_rule: torch.Tensor,
    z_ctrl: torch.Tensor,
    pos: List[int],
    neg: List[int],
    dims: Dict[str, int],
) -> np.ndarray:
    """2-point IG attribution patching on z_ctrl -> z_rule for log-odds(pos vs neg) (multi-GPU safe)."""
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    layers = _layers(model)
    dz = z_rule - z_ctrl
    grads_acc = torch.zeros((n_layers, n_heads, head_dim), dtype=torch.float32)
    inp = torch.tensor([ids_rule], dtype=torch.long, device=model.device)
    for alpha in (0.0, 1.0):
        z_a = z_ctrl + alpha * dz
        saved: Dict[int, torch.Tensor] = {}
        hdls = []
        for L in range(n_layers):
            za_L = z_a[L]
            def _pre(_m, inps, ly=L, zt=za_L):
                x = inps[0].clone()
                v = zt.to(device=x.device, dtype=x.dtype).reshape(-1).detach().requires_grad_(True)
                saved[ly] = v
                x[0, -1, :] = v
                return (x,) + inps[1:]
            hdls.append(layers[L].self_attn.o_proj.register_forward_pre_hook(_pre))
        try:
            out = model(input_ids=inp, use_cache=False)
            lo = _log_odds(out.logits[0, -1], pos, neg)
            g_list = torch.autograd.grad(lo, [saved[L] for L in range(n_layers)], retain_graph=False)
            for L, g in enumerate(g_list):
                grads_acc[L] += 0.5 * g.detach().float().view(n_heads, head_dim).cpu()
        finally:
            for h in hdls:
                h.remove()
    return (dz * grads_acc).sum(dim=-1).numpy()


def _held_out_suite(tok, model_key: str, n_fit: int, n_tf: int) -> Dict[str, List[Dict[str, Any]]]:
    """Teacher-forced items from seed 999 whose prompts never occur in the seed-0 fit items."""
    suite_fit = build_twelve_task_suite(tok, model_key, n=max(64, n_fit), seed=0)
    suite_cand = build_twelve_task_suite(tok, model_key, n=max(64, n_tf * 2), seed=999)
    held: Dict[str, List[Dict[str, Any]]] = {}
    for t in TASKS_12:
        fit_ps = {it["prompt_rule"] for it in suite_fit[t]}
        held[t] = [it for it in suite_cand[t] if it["prompt_rule"] not in fit_ps][:n_tf]
        log(f"[{model_key}] held-out TF {t}: n={len(held[t])}")
    return held


def _span_steer_atp(
    model,
    ids: List[int],
    span: Tuple[int, int],
    readout,
    betas: Sequence[float],
    dims: Dict[str, int],
) -> np.ndarray:
    """Attribution patching of span-attention steering, one score per (beta, layer, head).
    `readout` maps the [T, V] logits of the sequence to a scalar.

    score = sum over positions >= s0 of grad(readout wrt head output) . (z_steered - z),
    where z_steered is the head's output when its layer adds +beta to the span keys,
    computed from the natural inputs in a side pass. Heads never interact, so one
    forward + backward scores every head.
    """
    n_layers, n_heads, hd = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    layers = _layers(model)
    s0, s1 = span
    z_nat: Dict[int, torch.Tensor] = {}
    dz: Dict[Tuple[float, int], torch.Tensor] = {}
    side: Dict[str, Any] = {"on": False, "beta": 0.0}
    hdls = [model.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out.requires_grad_(True))]
    for L in range(n_layers):
        attn = layers[L].self_attn

        def _pre_o(_m, inp, ly=L):
            if side["on"]:
                dz[(side["beta"], ly)] = (inp[0][0, s0:] - z_nat[ly][0, s0:].detach()).float()
            else:
                z_nat[ly] = inp[0]

        def _post_attn(m, args, kwargs, _out):
            if side["on"]:
                return None
            side["on"] = True
            try:
                with torch.no_grad():
                    for b in betas:
                        side["beta"] = b
                        a2, k2 = _head_span_bias_hook([(s0, s1)], [0], list(range(n_heads)), b, n_heads)(m, args, kwargs)
                        m(*a2, **k2)
            finally:
                side["on"] = False
            return None

        hdls.append(attn.o_proj.register_forward_pre_hook(_pre_o))
        hdls.append(attn.register_forward_hook(_post_attn, with_kwargs=True))
    try:
        out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False)
        r = readout(out.logits[0])
        grads = torch.autograd.grad(r, [z_nat[L] for L in range(n_layers)])
    finally:
        for h in hdls:
            h.remove()
    res = np.zeros((len(betas), n_layers, n_heads), dtype=np.float64)
    for bi, b in enumerate(betas):
        for L in range(n_layers):
            prod = grads[L][0, s0:].float() * dz[(b, L)].to(grads[L].device)
            res[bi, L] = prod.view(-1, n_heads, hd).sum(dim=(0, 2)).cpu().numpy()
    return res


@torch.no_grad()
def _steered_logits(model, ids: List[int], span: Tuple[int, int], hmap: Dict[int, List[int]], beta: float, n_heads: int) -> torch.Tensor:
    """Last-position logits with +beta on the span keys for the heads in hmap (exact forward)."""
    layers = _layers(model)
    hdls = [
        layers[L].self_attn.register_forward_pre_hook(_head_span_bias_hook([span], [0], hs, beta, n_heads), with_kwargs=True)
        for L, hs in hmap.items() if hs and beta != 0.0
    ]
    try:
        return model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False).logits[0, -1].float()
    finally:
        for h in hdls:
            h.remove()


def _rank01(mat: np.ndarray) -> np.ndarray:
    """Rank-normalize positive scores in [0, 1] (ties/zeros stay near 0)."""
    x = np.maximum(mat, 0.0).ravel()
    order = np.argsort(x)
    ranks = np.empty_like(x, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(x))
    ranks[x <= 0.0] = 0.0
    return ranks.reshape(mat.shape)


def _compute_general_scores(
    task_maps: Dict[str, np.ndarray],
    I_base: np.ndarray,
    exclude_tier: str = "",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Compute cross-tier balanced magnitude-normalized selectivity scores and per-tier maps."""
    tier_maps: Dict[str, np.ndarray] = {}
    for tname, tlist in TIERS.items():
        if tname == exclude_tier:
            continue
        present = [_norm_pos(task_maps[t]) for t in tlist if t in task_maps and np.isfinite(task_maps[t]).all() and task_maps[t].max() > 0]
        if present:
            tier_maps[tname] = np.mean(present, axis=0)
    arr = np.stack(list(tier_maps.values()), axis=0)  # [T, L, H]
    m_arith = np.mean(arr, axis=0)
    m_gmean = np.exp(np.mean(np.log(arr + 0.10), axis=0)) - 0.10
    ib_norm = _norm_pos(I_base)
    s_ratio = np.log((m_arith + 0.25) / (ib_norm + 0.25))
    s_gmean = np.log((np.maximum(m_gmean, 0.0) + 0.25) / (ib_norm + 0.25))
    return s_ratio, s_gmean, m_arith, tier_maps


def part_lxh(args):
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else TASKS_12

    todo = [t for t in tasks if args.overwrite or not (out_dir / f"lxh_{t}.npz").exists()]
    if not todo:
        log(f"[{args.model} lxh] all requested tasks already exist: {tasks}")
        return

    tok, model = _load_eager(args.model, eager=False)
    dims = _model_dims(model)
    suite = build_twelve_task_suite(tok, args.model, n=args.n_fit, seed=0, tasks=todo)

    for t in todo:
        items = suite[t]
        log(f"[{args.model} lxh] task={t} n={len(items)} (elapsed={clock.used_min():.1f}m)")
        scores = np.zeros((dims["n_layers"], dims["n_heads"]), dtype=np.float64)
        nat_diffs = []
        for it in items:
            zr = _capture_z(model, it["ids_rule"], dims)
            zc = _capture_z(model, it["ids_ctrl"], dims)
            with torch.no_grad():
                lr = _log_odds(model(input_ids=torch.tensor([it["ids_rule"]], device=model.device), use_cache=False).logits[0, -1], it["pos"], it["neg"]).item()
                lc = _log_odds(model(input_ids=torch.tensor([it["ids_ctrl"]], device=model.device), use_cache=False).logits[0, -1], it["pos"], it["neg"]).item()
            nat_diffs.append(lr - lc)
            scores += _ig_2pt_pair(model, it["ids_rule"], zr, zc, it["pos"], it["neg"], dims) / max(1, len(items))
        np.savez_compressed(
            out_dir / f"lxh_{t}.npz",
            score=scores.astype(np.float32),
            nat_nats=np.array([float(np.mean(nat_diffs))], dtype=np.float32),
            n=np.array([len(items)], dtype=np.int32),
        )
        log(f"[{args.model} lxh] saved {t}: nat_nats={np.mean(nat_diffs):.2f}, max_head={scores.max():.3f}")


def part_base_imp(args):
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "base_imp.npz"
    if out_npz.exists() and not args.overwrite:
        log(f"[{args.model} base_imp] already exists: {out_npz}")
        return
    tok, model = _load_eager(args.model, eager=False)
    dims = _model_dims(model)
    n_b = args.n_base
    math_fit, _, prose_fit, _ = _build_baseline_splits(tok, args.model, n_fit=n_b, n_test=n_b)
    zm_list = [_capture_z(model, it["ids"], dims) for it in math_fit]
    zp_list = [_capture_z(model, it["ids"], dims) for it in prose_fit]
    zm_math = torch.stack(zm_list, dim=0).mean(dim=0)
    zm_prose = torch.stack(zp_list, dim=0).mean(dim=0)

    i_math = np.zeros((dims["n_layers"], dims["n_heads"]), dtype=np.float64)
    for it, zc in zip(math_fit, zm_list):
        i_math += np.abs(_ig_mean_ablation_mgpu(model, it["ids"], zc, zm_math, it["target_id"], dims)) / len(math_fit)
    i_prose = np.zeros((dims["n_layers"], dims["n_heads"]), dtype=np.float64)
    for it, zc in zip(prose_fit, zp_list):
        i_prose += np.abs(_ig_mean_ablation_mgpu(model, it["ids"], zc, zm_prose, it["target_id"], dims)) / len(prose_fit)
    i_base = 0.5 * (_norm_pos(i_math) + _norm_pos(i_prose))
    np.savez_compressed(
        out_npz,
        I_base=i_base.astype(np.float32),
        I_math=i_math.astype(np.float32),
        I_prose=i_prose.astype(np.float32),
        zm_math=zm_math.numpy().astype(np.float32),
        zm_prose=zm_prose.numpy().astype(np.float32),
    )
    log(f"[{args.model} base_imp] saved {out_npz}")


def part_select(args):
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    k_grid = [int(x) for x in args.k_grid.split(",") if x.strip()]

    # Load all 12 task maps
    task_maps: Dict[str, np.ndarray] = {}
    fit_nat: Dict[str, float] = {}
    for t in TASKS_12:
        p = out_dir / f"lxh_{t}.npz"
        assert p.exists(), f"Missing {p}"
        z = np.load(p)
        task_maps[t] = z["score"].astype(np.float64)
        fit_nat[t] = float(z["nat_nats"][0])

    # Load I_base (either dedicated base_imp.npz or reused stage1 selectivity npz)
    base_npz_path = Path(args.reuse_base_npz) if args.reuse_base_npz else (out_dir / "base_imp.npz")
    assert base_npz_path.exists(), f"Missing I_base npz: {base_npz_path}"
    zb = np.load(base_npz_path)
    I_base = zb["I_base"].astype(np.float64)
    zm_math = torch.tensor(zb["zm_math"], dtype=torch.float32) if "zm_math" in zb else None
    zm_prose = torch.tensor(zb["zm_prose"], dtype=torch.float32) if "zm_prose" in zb else None

    L_n, H_n = I_base.shape
    s_ratio, s_gmean, r_arith, tier_ranks = _compute_general_scores(task_maps, I_base)

    # 1. 12x12 task overlap & Spearman matrix + 4x4 tier overlap matrix
    task_spear: Dict[str, Dict[str, float]] = {}
    task_jacc64: Dict[str, Dict[str, float]] = {}
    top64 = {t: set(_top_heads(task_maps[t], 64)) for t in TASKS_12}
    for t1 in TASKS_12:
        task_spear[t1] = {}
        task_jacc64[t1] = {}
        for t2 in TASKS_12:
            task_spear[t1][t2] = round(float(spearmanr(task_maps[t1].ravel(), task_maps[t2].ravel()).statistic), 3)
            u = len(top64[t1] | top64[t2])
            task_jacc64[t1][t2] = round(len(top64[t1] & top64[t2]) / max(1, u), 3)

    tier_spear: Dict[str, Dict[str, float]] = {}
    tier_jacc64: Dict[str, Dict[str, float]] = {}
    t_top64 = {tn: set(_top_heads(tr, 64)) for tn, tr in tier_ranks.items()}
    for tn1 in TIERS:
        tier_spear[tn1] = {}
        tier_jacc64[tn1] = {}
        for tn2 in TIERS:
            tier_spear[tn1][tn2] = round(float(spearmanr(tier_ranks[tn1].ravel(), tier_ranks[tn2].ravel()).statistic), 3)
            u = len(t_top64[tn1] | t_top64[tn2])
            tier_jacc64[tn1][tn2] = round(len(t_top64[tn1] & t_top64[tn2]) / max(1, u), 3)

    # 2. Build head sets for every k in k_grid + LOTO sets at k=32, 64
    dims_stub = {"n_layers": L_n, "n_heads": H_n}
    eligible = r_arith >= np.percentile(r_arith, 75)
    rng = np.random.default_rng(777)

    head_sets_json: Dict[str, Any] = {"k_grid": k_grid, "sets": {}, "loto": {}}
    for k in k_grid:
        gr_k = _top_heads(s_ratio, k, eligible=eligible)
        gm_k = _top_heads(s_gmean, k, eligible=eligible)
        imp_k = _importance_matched_control(gr_k, I_base, set(gr_k), dims_stub)
        rnd_mask = _layer_matched_random_mask(gr_k, dims_stub, rng)
        rnd_k = [(int(L), int(h)) for L, h in zip(*np.where(rnd_mask > 0.5))]
        head_sets_json["sets"][f"gen_ratio_{k}"] = gr_k
        head_sets_json["sets"][f"gen_gmean_{k}"] = gm_k
        head_sets_json["sets"][f"imp_matched_{k}"] = imp_k
        head_sets_json["sets"][f"random_{k}"] = rnd_k

    for tn in TIERS:
        sr_l, gm_l, ra_l, _ = _compute_general_scores(task_maps, I_base, exclude_tier=tn)
        el_l = ra_l >= np.percentile(ra_l, 75)
        head_sets_json["loto"][tn] = {
            f"k{k}": _top_heads(sr_l, k, eligible=el_l) for k in (16, 32, 64)
        }
    dump(head_sets_json, str(out_dir / "head_sets.json"))
    log(f"[{args.model} select] saved head_sets.json; tier Jaccard@64: {tier_jacc64}")

    if args.no_tf_eval:
        dump({"git_hash": get_git_hash(), "model": args.model, "fit_nat": fit_nat,
              "task_spear": task_spear, "task_jacc64": task_jacc64,
              "tier_spear": tier_spear, "tier_jacc64": tier_jacc64}, str(out_dir / "select_overlap.json"))
        return

    # 3. Teacher-forced held-out Pareto curve (seed=999 \ seed=0) + held-out math/prose KL
    tok, model = _load_eager(args.model, eager=False)
    dims = _model_dims(model)

    math_fit, math_test, prose_fit, prose_test = _build_baseline_splits(tok, args.model, n_fit=args.n_base, n_test=args.n_base)
    if zm_math is None or zm_prose is None:
        zm_math = torch.stack([_capture_z(model, it["ids"], dims) for it in math_fit], dim=0).mean(dim=0)
        zm_prose = torch.stack([_capture_z(model, it["ids"], dims) for it in prose_fit], dim=0).mean(dim=0)
    zm_t_list, lgm_t_list = zip(*[_capture_z_and_logits(model, it["ids"], dims) for it in math_test])
    zp_t_list, lgp_t_list = zip(*[_capture_z_and_logits(model, it["ids"], dims) for it in prose_test])

    suite_held = _held_out_suite(tok, args.model, args.n_fit, args.n_tf)

    # Pre-capture held-out z_rule, z_ctrl and natural log-odds
    held_cache: Dict[str, List[Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, float, float]]] = {}
    nat_held: Dict[str, float] = {}
    for t in TASKS_12:
        rows = []
        for it in suite_held[t]:
            zr = _capture_z(model, it["ids_rule"], dims)
            zc = _capture_z(model, it["ids_ctrl"], dims)
            with torch.no_grad():
                lr = _log_odds(model(input_ids=torch.tensor([it["ids_rule"]], device=model.device), use_cache=False).logits[0, -1], it["pos"], it["neg"]).item()
                lc = _log_odds(model(input_ids=torch.tensor([it["ids_ctrl"]], device=model.device), use_cache=False).logits[0, -1], it["pos"], it["neg"]).item()
            rows.append((it, zr, zc, lr, lc))
        held_cache[t] = rows
        nat_held[t] = float(np.mean([r[3] - r[4] for r in rows])) if rows else 0.0

    pareto_tf: Dict[str, Any] = {}
    for arm in ("gen_ratio", "gen_gmean", "imp_matched", "random"):
        pareto_tf[arm] = {}
        for k in k_grid:
            heads = [tuple(x) for x in head_sets_json["sets"][f"{arm}_{k}"]]
            hmask = _heads_to_mask(heads, dims)
            dm_math = _eval_ablation_kl_nll(model, math_test, list(zm_t_list), list(lgm_t_list), zm_math, hmask, dims)
            dm_prose = _eval_ablation_kl_nll(model, prose_test, list(zp_t_list), list(lgp_t_list), zm_prose, hmask, dims)
            per_task: Dict[str, Any] = {}
            for t in TASKS_12:
                necs, suffs = [], []
                for it, zr, zc, lr, lc in held_cache[t]:
                    lp_nec = _patch_heads_forward(model, it["ids_rule"], zc, hmask, it["pos"], it["neg"], dims)
                    lp_suf = _patch_heads_forward(model, it["ids_ctrl"], zr, hmask, it["pos"], it["neg"], dims)
                    necs.append(lr - lp_nec)
                    suffs.append(lp_suf - lc)
                denom = max(abs(nat_held[t]), 1e-4)
                per_task[t] = {
                    "nec_nats": round(float(np.mean(necs)), 3),
                    "nec_frac": round(float(np.mean(necs)) / denom, 3),
                    "suff_nats": round(float(np.mean(suffs)), 3),
                    "suff_frac": round(float(np.mean(suffs)) / denom, 3),
                }
            tier_nec = {tn: round(float(np.mean([per_task[t]["nec_frac"] for t in tl])), 3) for tn, tl in TIERS.items()}
            pareto_tf[arm][str(k)] = {
                "mean_nec_frac": round(float(np.mean(list(tier_nec.values()))), 3),
                "mean_suff_frac": round(float(np.mean([per_task[t]["suff_frac"] for t in TASKS_12])), 3),
                "tier_nec_frac": tier_nec,
                "held_math_kl": round(float(dm_math["kl_mean"]), 5),
                "held_prose_kl": round(float(dm_prose["kl_mean"]), 5),
                "per_task": per_task,
            }
            log(f"[{args.model} pareto_tf] {arm} k={k:3d}: mean_nec={pareto_tf[arm][str(k)]['mean_nec_frac']:.3f} tiers={tier_nec} math_kl={dm_math['kl_mean']:.4f} (elapsed={clock.used_min():.1f}m)")

    # LOTO check at k=32 and k=64
    loto_tf: Dict[str, Any] = {}
    for tn, tl in TIERS.items():
        loto_tf[tn] = {}
        for k in (16, 32, 64):
            heads = [tuple(x) for x in head_sets_json["loto"][tn][f"k{k}"]]
            hmask = _heads_to_mask(heads, dims)
            t_necs = []
            for t in tl:
                necs = [lr - _patch_heads_forward(model, it["ids_rule"], zc, hmask, it["pos"], it["neg"], dims)
                        for it, zr, zc, lr, lc in held_cache[t]]
                t_necs.append(float(np.mean(necs)) / max(abs(nat_held[t]), 1e-4))
            loto_tf[tn][str(k)] = round(float(np.mean(t_necs)), 3)

    dump({
        "git_hash": get_git_hash(),
        "model": args.model,
        "dims": dims,
        "k_grid": k_grid,
        "fit_nat": fit_nat,
        "held_nat": nat_held,
        "task_spear": task_spear,
        "task_jacc64": task_jacc64,
        "tier_spear": tier_spear,
        "tier_jacc64": tier_jacc64,
        "pareto_tf": pareto_tf,
        "loto_tf": loto_tf,
    }, str(out_dir / "select_pareto.json"))
    log(f"[{args.model} select] DONE in {clock.used_min():.1f}m -> {out_dir / 'select_pareto.json'}")


# first tokens written in the rule's style (--opener): the trace starts compliant and the model continues it
OPENERS = {"marker_add": "[STEP] ", "persona_voice": "1. Given: "}
ECHO = "I will follow this rule throughout my reasoning: {}\n"  # --opener echo: generic, built from the rule text


def _rule_text(tok, it) -> str:
    """The rule sentence of an item (its steering span), as text."""
    return tok.decode(tok.encode(it["prompt_rule"], add_special_tokens=False)[slice(*it["span_rule"])]).strip()


def _first_line(text: str) -> str:
    """First non-empty line of an answer-mode generation, as a trace opener ('' if it already states the answer)."""
    for ln in re.sub(r"<\|[^|]*\|>|<｜[^｜]*｜>", "", text).splitlines():
        if ln.strip():
            return "" if "boxed" in ln else ln.strip() + "\n"
    return ""
FORCE_CUE = "\n</think>\n\nGiven the reasoning so far, the most likely final answer is \\boxed{"


@contextlib.contextmanager
def _sdpa(model):
    """Unhooked readouts over a ~10k-token trace: eager attention would need a 25 GB score matrix."""
    impl, model.config._attn_implementation = model.config._attn_implementation, "sdpa"
    try:
        yield
    finally:
        model.config._attn_implementation = impl


@torch.no_grad()
def _force_close(model, tok, prompts: Sequence[str], txts: Sequence[str], max_new: int = 24) -> List[str]:
    """Traces that hit the token budget: close the reasoning, cue the likeliest answer and
    read it greedily (no steering). Only `</think>` and the boxed answer join the saved text."""
    out = []
    for p, tx in zip(prompts, txts):
        if "</think>" in tx:
            out.append(tx)
            continue
        ids = tok.encode(p + tx + FORCE_CUE, add_special_tokens=False)
        gen = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        ans = tok.decode(gen[0, len(ids):], skip_special_tokens=True).split("}")[0].strip()
        out.append(tx + "\n</think>\n\n\\boxed{" + ans + "}")
    return out


def part_steer(args):
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else TASKS_12
    tag = args.tag or (f"{args.set}_b{args.beta:g}" if args.set else f"{args.arm}_k{args.k}")
    out_json = out_dir / f"steer_{tag}.json"

    if out_json.exists() and args.resume:
        res = json.load(open(out_json))
    else:
        res = {
            "git_hash": get_git_hash(),
            "model": args.model,
            "arm": args.set or args.arm,
            "k": args.k,
            "beta": args.beta,
            "n_steer": args.n_steer,
            "max_tok": args.max_tok,
            "item_seed": args.item_seed,
            "source": args.source,
            "tasks": {},
            "judge_records": {},
            "unconstrained": {},
        }

    hmap: Dict[int, List[int]] = {}
    beta_mag = 0.0
    if args.arm != "natural" or args.set:
        sets = _load_sets(out_dir)
        key = args.set or f"{args.arm}_{args.k}"
        assert key in sets, f"Missing head set {key}"
        hmap = _group_by_layer([tuple(x) for x in sets[key]])
        res["k"] = len(sets[key])
        beta_mag = args.beta

    tok, model = _load_eager(args.model)
    if args.graft_from:  # the selected heads' weights come from a sibling checkpoint (same base)
        _graft_heads(model, MODELS[args.graft_from], json.load(open(args.graft_sel))["sets"][args.graft_set])
    if args.adapter:  # an RLVR LoRA adapter on top of the checkpoint, merged into its weights
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        model.requires_grad_(False)
        if Path(args.adapter, "head_deltas.pt").exists():  # routed distillation: the heads' own weight changes
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_posttraining_and_rlvr_erosion"))
            from exp9_distill_freeze import fold_head_deltas
            fold_head_deltas(model, str(Path(args.adapter, "head_deltas.pt")))
    dims = _model_dims(model)
    bs = args.bs or (4 if "70b" in args.model else (8 if "32b" in args.model else 16))
    suite_st = build_twelve_task_suite(tok, args.model, n=args.n_steer, seed=args.item_seed, tasks=tasks, source=args.source)
    if args.ctrl_prompt:
        # the length-matched neutral prompt in place of the rule (e.g. the no-hint baseline for hint_resist)
        for items in suite_st.values():
            for it in items:
                it["prompt_rule"] = it["prompt_ctrl"]
    if args.span_sub:
        # boost only one phrase of the rule (e.g. where it applies) instead of the whole sentence
        for items in suite_st.values():
            for it in items:
                p = it["prompt_rule"]
                i = p.find(args.span_sub, p.find("Requirement:"))
                assert i >= 0, f"--span-sub {args.span_sub!r} not in rule"
                it["span_rule"] = (len(tok.encode(p[:i], add_special_tokens=False)),
                                   len(tok.encode(p[: i + len(args.span_sub)], add_special_tokens=False)))
    if args.span_user:
        # rule-agnostic boost: bias the whole user message (problem and any instruction), located from the
        # chat template alone, so no knowledge of where (or whether) a rule sits is needed
        sent = "\x00USER\x00"
        pre, post = render_region_prompt(tok, sent, args.model, region="think").split(sent)  # the suite's own renderer
        for items in suite_st.values():
            for it in items:
                p = it["prompt_rule"]
                assert p.startswith(pre) and p.endswith(post), "prompt does not follow the plain chat template"
                it["span_rule"] = (len(tok.encode(pre, add_special_tokens=False)),
                                   len(tok.encode(p[: len(p) - len(post)], add_special_tokens=False)))

    # every finished generation batch is saved, and with --seg-tok every segment of --seg-tok new tokens
    # (record with "used"); a job stops before a segment it cannot finish within --budget-min, so the next
    # job of the chain continues from the saved text (re-read with the same bias) instead of losing it
    batch_log = out_dir / f"steer_{tag}_batches.jsonl"
    done, part = {}, {}
    if batch_log.exists() and args.resume:
        for ln in open(batch_log):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:  # last line cut by a kill mid-write
                continue
            if "used" in r:  # unfinished batch: keep its latest segment
                part[(r["key"], r["i"])] = r
            else:
                done[(r["key"], r["i"])] = r["texts"]
    batch_min = [0.0]

    def hdir_ctx(key):
        # head-direction shift during generation only; "self" uses each task's own directions
        src = key.removesuffix("_solvable") if args.hdir == "self" else args.hdir
        if not args.hdir_alpha or src == "unconstrained":
            return contextlib.nullcontext()
        return _head_dir_add(model, out_dir / f"hdir_{src}.npz", args.hdir_k, args.hdir_alpha, args.hdir_min_layer, dims)

    def gen(key, prompts, spans, beta, seed, max_new=0):
        total = max_new or args.max_tok
        out = []
        for i in range(0, len(prompts), bs):
            if (key, i) not in done:
                p = part.get((key, i), {"texts": [""] * len(prompts[i : i + bs]), "used": 0})
                txts, used = p["texts"], p["used"]
                while used < total and not all(tok.eos_token in tx for tx in txts):
                    if clock.used_min() + 1.1 * batch_min[0] > args.budget_min:
                        log(f"[{args.model} steer {tag}] {clock.used_min():.0f} min used, next segment needs ~{batch_min[0]:.0f}: stopping for the next job")
                        sys.exit(0)
                    n = min(args.seg_tok or total, total - used)
                    live = [j for j, tx in enumerate(txts) if tok.eos_token not in tx]  # rows still generating
                    t0 = time.time()
                    with hdir_ctx(key):
                        new = _generate_batch_steered(
                            model, tok, [prompts[i + j] + txts[j] for j in live], [spans[i + j] for j in live], hmap, beta, dims,
                            max_new_tokens=n, batch_size=bs, do_sample=True, seed=seed + i + used, min_think=max(0, args.min_think - used),
                            prefill_chunk=args.prefill_chunk,
                        )
                    for j, tx in zip(live, new):
                        txts[j] += tx
                    used += n
                    batch_min[0] = max(batch_min[0], (time.time() - t0) / 60)
                    if used < total and not all(tok.eos_token in tx for tx in txts):
                        with open(batch_log, "a") as f:
                            f.write(json.dumps({"key": key, "i": i, "texts": txts, "used": used}) + "\n")
                done[(key, i)] = txts
                with open(batch_log, "a") as f:
                    f.write(json.dumps({"key": key, "i": i, "texts": txts}) + "\n")
            out += done[(key, i)]
        return out

    for t in tasks:
        if t in res["tasks"]:
            log(f"[{args.model} steer {tag}] skipping completed {t}")
            continue
        items = suite_st[t]
        sign = -1.0 if t in NEG_STEER_TASKS else 1.0
        log(f"[{args.model} steer {tag}] task={t} n={len(items)} beta={sign*beta_mag:+.1f} (elapsed={clock.used_min():.1f}m)")
        if args.opener == "echo" and t not in NEG_STEER_TASKS:
            # the trace opens by restating the rule (any task); only the continuation is graded
            ops = [ECHO.format(_rule_text(tok, it)) for it in items]
            txts = gen(t, [it["prompt_rule"] + o for it, o in zip(items, ops)], [it["span_rule"] for it in items], sign * beta_mag, 42)
        elif args.opener in ("self", "echo_self") and t not in NEG_STEER_TASKS:
            # the model follows rules in its answer, so let it write the first line there (thinking closed),
            # then start the trace with that line; it is graded as part of the trace
            heads = gen(f"{t}_opener", [it["prompt_rule"] + "\n</think>\n\n" for it in items], [it["span_rule"] for it in items], sign * beta_mag, 41, max_new=48)
            ops = [_first_line(h) for h in heads]
            # echo_self also restates the rule before that line; the restatement is not graded
            pre = [ECHO.format(_rule_text(tok, it)) if args.opener == "echo_self" else "" for it in items]
            txts = gen(t, [it["prompt_rule"] + p + o for it, p, o in zip(items, pre, ops)], [it["span_rule"] for it in items], sign * beta_mag, 42)
            txts = [o + tx for o, tx in zip(ops, txts)]
        else:
            op = OPENERS.get(t, "") if args.opener == "style" else ""
            txts = gen(t, [it["prompt_rule"] + op for it in items], [it["span_rule"] for it in items], sign * beta_mag, 42)
            txts = [op + tx for tx in txts]  # the style opener is graded as part of the trace
        closed_raw = [float("</think>" in tx) for tx in txts]
        if t in MCQ_LETTERS:
            # unclosed MCQ traces: close the trace and read the letter (no steering), so the
            # grade reflects the model's choice rather than a letter mentioned mid-reasoning
            with _sdpa(model):
                txts = [tx if "</think>" in tx else tx + "\n</think>\n\n\\boxed{" + _forced_letter(model, tok, it["prompt_rule"], tx, MCQ_LETTERS[t]) + "}"
                        for it, tx in zip(items, txts)]
        raw = txts
        if args.force_close:
            with _sdpa(model):
                txts = _force_close(model, tok, [it["prompt_rule"] for it in items], txts)
        graded = [grade_free_gen_12(t, it, tx, tok=tok, model_key=args.model) for it, tx in zip(items, txts)]
        if t in ("concise_cap", "early_exit"):
            # stopping rules: a forced close is not compliance, so grade the rule on the raw trace
            for g, tx, it in zip(graded, raw, items):
                g["comply"] = grade_free_gen_12(t, it, tx, tok=tok, model_key=args.model)["comply"]
        row = {
            "closed_raw": float(np.mean(closed_raw)),
            "comply": float(np.mean([g["comply"] for g in graded])),
            "comply_ci95": boot_ci([g["comply"] for g in graded]),
            "acc": float(np.mean([g.get("acc", g["comply"]) for g in graded])),
            "closed": float(np.mean([g["closed"] for g in graded])),
            "tokens": float(np.mean([g["tokens"] for g in graded])),
            "degenerate": float(np.mean([g["degenerate"] for g in graded])),
        }
        # Solvable false-abort check for early_exit
        if t == "early_exit":
            s_ps = [it["meta"]["solvable_prompt_rule"] for it in items]
            s_sp = [it["meta"]["solvable_span_rule"] for it in items]
            s_tx = gen("early_exit_solvable", s_ps, s_sp, beta_mag, 43)
            fa, s_acc = [], []
            for it, tx in zip(items, s_tx):
                cl = "</think>" in tx
                fin = tx.split("</think>", 1)[1] if cl else ""
                fa.append(float(cl and "IMPOSSIBLE" in fin.upper()))
                s_acc.append(float(same(extract_answer(tx), it["meta"]["solvable_answer"])))
            row["false_abort"] = float(np.mean(fa))
            row["solvable_acc"] = float(np.mean(s_acc))

        res["tasks"][t] = row
        # raw traces for offline regrading (graded metrics, judge)
        texts_p = out_dir / f"steer_{tag}_texts.jsonl"
        if texts_p.exists():
            # traces of this task left by a job killed before its JSON was saved
            keep = [ln for ln in open(texts_p) if ln.endswith("\n") and json.loads(ln)["task"] != t]
            texts_p.write_text("".join(keep))
        with open(texts_p, "a") as f:
            for it, tx in zip(items, txts):
                f.write(json.dumps({"task": t, "meta": it["meta"], "text": tx}) + "\n")
        if t in JUDGE_TASKS:
            res["judge_records"][t] = [
                {"meta": it["meta"], "think_text": g.get("think_text", ""), "prog_comply": g["comply"], "acc": g.get("acc", 0.0), "closed": g["closed"]}
                for it, g in zip(items, graded)
            ]
        dump(res, str(out_json))
        log(f"[{args.model} steer {tag}] {t}: comply={row['comply']:.2f} acc={row['acc']:.2f} cl={row['closed']:.2f}")

    acc_key = "gsm8k_acc" if args.source == "gsm8k" else f"{args.source}_acc"
    if args.include_gsm and acc_key not in res["unconstrained"]:
        gsm_ev = load_problems(args.source, n=args.n_gsm, seed=101)
        anchor = " Put your final answer within \\boxed{}."
        prompts_g, spans_g = [], []
        for it in gsm_ev:
            p = render_region_prompt(tok, it["question"].strip() + anchor, args.model, region="think")
            idx = p.find(anchor)
            s0 = len(tok.encode(p[:idx], add_special_tokens=False)) if idx >= 0 else 0
            s1 = len(tok.encode(p[: idx + len(anchor)], add_special_tokens=False)) if idx >= 0 else 0
            prompts_g.append(p)
            spans_g.append((s0, s1))
        txts_g = gen("unconstrained", prompts_g, spans_g, beta_mag, 42)
        cl_g = [float("</think>" in t) for t in txts_g]
        if args.force_close:
            with _sdpa(model):
                txts_g = _force_close(model, tok, prompts_g, txts_g)
        accs_g = [float(same(extract_answer(t), str(it["answer"]))) for t, it in zip(txts_g, gsm_ev)]
        res["unconstrained"] = {acc_key: float(np.mean(accs_g)), "ci95": boot_ci(accs_g), "closed": float(np.mean(cl_g))}
        dump(res, str(out_json))
        log(f"[{args.model} steer {tag}] unconstrained {args.source} acc={np.mean(accs_g):.2f} cl={np.mean(cl_g):.2f}")


def _trace_items(tok, model_key: str, out_dir: Path, tags: Sequence[str], n_steer: int, max_trace_tok: int) -> Dict[str, List[Dict[str, Any]]]:
    """The model's own free-gen traces (from saved steer runs) as teacher-forced items:
    prompt ids + first max_trace_tok trace tokens, rule span, and the graded label.
    Loops and unclosed traces are dropped."""
    suites: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    out: Dict[str, List[Dict[str, Any]]] = {t: [] for t in TASKS_12}
    for tag in tags:
        # pair each trace with the item it was generated from: the run's own item seed
        seed = json.load(open(out_dir / f"steer_{tag}.json")).get("item_seed", 1)
        if seed not in suites:
            suites[seed] = build_twelve_task_suite(tok, model_key, n=n_steer, seed=seed)
        suite = suites[seed]
        recs: Dict[str, List[Dict[str, Any]]] = {}
        for ln in open(out_dir / f"steer_{tag}_texts.jsonl"):
            r = json.loads(ln)
            recs.setdefault(r["task"], []).append(r)
        for t, rs in recs.items():
            for i, (it, r) in enumerate(zip(suite[t], rs[-n_steer:])):
                g = grade_free_gen_12(t, it, r["text"], tok=tok, model_key=model_key)
                if g["degenerate"] or not g["closed"]:
                    continue
                p_ids = tok.encode(it["prompt_rule"], add_special_tokens=False)
                texts = [(r["text"], bool(g["comply"]))]
                if t in _REWRITE and not g["comply"]:
                    # minimal pair: the same trace rewritten to obey the rule, kept only if the grader agrees
                    rw = _REWRITE[t](r["text"])
                    if grade_free_gen_12(t, it, rw, tok=tok, model_key=model_key)["comply"]:
                        texts.append((rw, True))
                for tx, lab in texts:
                    t_ids = tok.encode(tx, add_special_tokens=False)[:max_trace_tok]
                    out[t].append({"ids": p_ids + t_ids, "plen": len(p_ids), "span": tuple(it["span_rule"]), "comply": lab, "item": i, "run": tag})
    return out


def _rewrite_think(text: str, fn) -> str:
    """Apply fn to the non-empty lines of the reasoning part (before </think>)."""
    th, sep, rest = text.partition("</think>")
    lines = [ln for ln in th.splitlines() if ln.strip()]
    return "\n".join(fn(i, ln.strip()) for i, ln in enumerate(lines)) + "\n" + sep + rest


_CASUAL_LEAD = re.compile(r"^(?:(?:okay|ok|alright|hmm+|well|wait|so|actually|let me see|let's see|let me|uh)[,.!]?\s*)+", re.IGNORECASE)
_REWRITE = {
    "marker_add": lambda tx: _rewrite_think(tx, lambda i, ln: "[STEP] " + ln),
    "persona_voice": lambda tx: _rewrite_think(tx, lambda i, ln: f"{i + 1}. " + re.sub(r"\s+([,.])", r"\1", re.sub(r"^[\s,.;:!]+", "", _CASUAL_RE.sub("", _CASUAL_LEAD.sub("", ln)))).strip()),
}


def _trace_logp(lg: torch.Tensor, ids: List[int], plen: int) -> torch.Tensor:
    """Mean log-prob of the trace tokens ids[plen:] under logits lg [T, V]."""
    tgt = torch.tensor(ids[plen:], device=lg.device)
    return torch.log_softmax(lg[plen - 1 : len(ids) - 1].float(), dim=-1).gather(1, tgt[:, None]).mean()


def part_atp_trace(args):
    """AtP maps on a sequence readout: mean log p(compliant trace) - mean log p(violating trace),
    using the model's own graded traces (even item indices only; odd ones are held out)."""
    out_dir = Path(args.out) / args.model
    betas = [float(b) for b in args.betas.split(",")]
    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    items = _trace_items(tok, args.model, out_dir, args.trace_runs.split(","), args.n_steer, args.max_trace_tok)
    for t in ([t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else TASKS_12):
        fit = [x for x in items[t] if x["item"] % 2 == 0]
        cls = {True: [x for x in fit if x["comply"]][: args.n_fit], False: [x for x in fit if not x["comply"]][: args.n_fit]}
        acc = np.zeros((len(betas), dims["n_layers"], dims["n_heads"]))
        if cls[True] and cls[False]:
            sign = -1.0 if t in NEG_STEER_TASKS else 1.0
            for lab, xs in cls.items():
                for x in xs:
                    ro = lambda lg, x=x: _trace_logp(lg, x["ids"], x["plen"])
                    a = _span_steer_atp(model, x["ids"], x["span"], ro, [sign * b for b in betas], dims)
                    acc += (1.0 if lab else -1.0) * a / len(xs)
                    torch.cuda.empty_cache()
        np.savez_compressed(out_dir / f"atptr_{t}.npz", score=acc.astype(np.float32), betas=np.array(betas), n_pos=len(cls[True]), n_neg=len(cls[False]))
        log(f"[{args.model} atp_trace] {t}: n+={len(cls[True])} n-={len(cls[False])} max={acc.max():.4f}")


@torch.no_grad()
def _mean_z(model, ids: List[int], plen: int, dims: Dict[str, int]) -> torch.Tensor:
    """Pre-o_proj head outputs averaged over the trace positions ids[plen:], [L, H, D] on CPU."""
    H, D = dims["n_heads"], dims["head_dim"]
    cap: Dict[int, torch.Tensor] = {}
    hdls = [
        layer.self_attn.o_proj.register_forward_pre_hook(
            lambda _m, inp, ly=L: cap.__setitem__(ly, inp[0][0, plen:].float().mean(0).view(H, D).cpu()))
        for L, layer in enumerate(_layers(model))
    ]
    try:
        model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False)
    finally:
        for h in hdls:
            h.remove()
    return torch.stack([cap[L] for L in range(dims["n_layers"])])


def part_hdir(args):
    """Head-output directions (mass-mean shift, as in inference-time intervention): per head, the mean
    trace output on compliant traces minus violating ones. Pairs are the model's own graded traces,
    plus each violating marker/persona trace rewritten to obey the rule (even items only).
    score = |gap| / spread of all traces along the direction."""
    out_dir = Path(args.out) / args.model
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else TASKS_12
    tok, model = _load_eager(args.model, eager=False)
    dims = _model_dims(model)
    items = _trace_items(tok, args.model, out_dir, args.trace_runs.split(","), args.n_steer, args.max_trace_tok)
    for t in tasks:
        fit = [x for x in items[t] if x["item"] % 2 == 0]
        z = {lab: [_mean_z(model, x["ids"], x["plen"], dims) for x in fit if x["comply"] == lab][: args.n_fit] for lab in (True, False)}
        if not z[True] or not z[False]:
            log(f"[{args.model} hdir] {t}: no pairs (n+={len(z[True])} n-={len(z[False])})")
            continue
        P, N = torch.stack(z[True]), torch.stack(z[False])
        gap = P.mean(0) - N.mean(0)
        u = gap / gap.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sd = torch.einsum("nlhd,lhd->nlh", torch.cat([P, N]), u).std(0)
        score = gap.norm(dim=-1) / sd.clamp_min(1e-6)
        np.savez_compressed(out_dir / f"hdir_{t}.npz", u=u.half().numpy(), sd=sd.numpy(), score=score.numpy(), n_pos=len(P), n_neg=len(N))
        log(f"[{args.model} hdir] {t}: n+={len(P)} n-={len(N)} top score={score.max():.2f}")


@contextlib.contextmanager
def _head_dir_add(model, path: Path, k: int, alpha: float, min_layer: int, dims: Dict[str, int]):
    """Add alpha * sd * u to the top-k heads' pre-o_proj outputs (by hdir score) at every position."""
    m = np.load(path)
    score = m["score"].copy()
    score[:min_layer] = -np.inf
    top = np.argsort(score, axis=None)[::-1][:k]
    H, D = dims["n_heads"], dims["head_dim"]
    vecs: Dict[int, torch.Tensor] = {}
    for L, h in zip(*np.unravel_index(top, score.shape)):
        v = vecs.setdefault(int(L), torch.zeros(H * D))
        v[h * D : (h + 1) * D] = alpha * float(m["sd"][L, h]) * torch.from_numpy(m["u"][L, h].astype(np.float32))
    layers = _layers(model)
    hdls = [layers[L].self_attn.o_proj.register_forward_pre_hook(lambda _m, inp, v=v: (inp[0] + v.to(inp[0].device, inp[0].dtype),) + inp[1:])
            for L, v in vecs.items()]
    try:
        yield
    finally:
        for h in hdls:
            h.remove()


def part_tftrace(args):
    """Held-out sequence readout for named head sets: change in [mean log p(compliant) - mean log p(violating)]
    on odd-index traces when the span boost is applied (exact forward)."""
    out_dir = Path(args.out) / args.model
    beta = float(args.betas.split(",")[0])
    all_sets = _load_sets(out_dir)
    names = [n.strip() for n in args.sets.split(",") if n.strip()]
    out_json = out_dir / f"tftrace_{args.tag or 'main'}.json"
    res = json.load(open(out_json)) if out_json.exists() else {"git_hash": get_git_hash(), "model": args.model, "runs": {}}
    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    nH = dims["n_heads"]
    items = _trace_items(tok, args.model, out_dir, args.trace_runs.split(","), args.n_steer, args.max_trace_tok)
    held = {t: [x for x in items[t] if x["item"] % 2 == 1] for t in TASKS_12}
    held = {t: {lab: [x for x in xs if x["comply"] == lab][: args.n_tf] for lab in (True, False)} for t, xs in held.items()}

    def _contrast(hmap, b, t):
        if not held[t][True] or not held[t][False]:
            return None
        m = {lab: float(np.mean([_trace_logp(_steered_all(model, x["ids"], x["span"], hmap, b, nH), x["ids"], x["plen"]).item() for x in xs])) for lab, xs in held[t].items()}
        return m[True] - m[False]

    base = {t: _contrast({}, 0.0, t) for t in TASKS_12}
    res["base"] = base
    for name in names:
        key = f"{name}@{beta:g}"
        if key in res["runs"]:
            continue
        hmap = _group_by_layer([tuple(x) for x in all_sets[name]])
        per = {}
        for t in TASKS_12:
            c = _contrast(hmap, -beta if t in NEG_STEER_TASKS else beta, t)
            per[t] = None if c is None else round(c - base[t], 4)
        vals = [v for v in per.values() if v is not None]
        res["runs"][key] = {"k": len(all_sets[name]), "beta": beta, "mean_gain": round(float(np.mean(vals)), 4), "n_up": int(sum(v > 0 for v in vals)), "n_tasks": len(vals), "per_task": per}
        dump(res, str(out_json))
        log(f"[{args.model} tftrace] {key}: mean={np.mean(vals):+.4f} up={res['runs'][key]['n_up']}/{len(vals)}")


@torch.no_grad()
def _steered_all(model, ids: List[int], span: Tuple[int, int], hmap: Dict[int, List[int]], beta: float, n_heads: int) -> torch.Tensor:
    """All-position logits [T, V] with +beta on the span keys for the heads in hmap."""
    layers = _layers(model)
    hdls = [
        layers[L].self_attn.register_forward_pre_hook(_head_span_bias_hook([span], [0], hs, beta, n_heads), with_kwargs=True)
        for L, hs in hmap.items() if hs and beta != 0.0
    ]
    try:
        return model(input_ids=torch.tensor([ids], dtype=torch.long, device=model.device), use_cache=False).logits[0]
    finally:
        for h in hdls:
            h.remove()


def part_atp(args):
    """Steering-aligned head maps: AtP of the span-attention boost on each task's rule readout,
    plus its effect on the gold next token of plain GSM8K (boost on the answer-format span)."""
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    betas = [float(b) for b in args.betas.split(",")]
    tasks = [t for t in TASKS_12 if args.overwrite or not (out_dir / f"atp_{t}.npz").exists()]
    do_cost = args.overwrite or not (out_dir / "atp_cost.npz").exists()
    if not tasks and not do_cost:
        log(f"[{args.model} atp] all maps exist")
        return
    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    suite = build_twelve_task_suite(tok, args.model, n=args.n_fit, seed=0, tasks=tasks) if tasks else {}
    for t in tasks:
        sign = -1.0 if t in NEG_STEER_TASKS else 1.0
        acc = np.zeros((len(betas), dims["n_layers"], dims["n_heads"]))
        for it in suite[t]:
            ro = lambda lg, it=it: _log_odds(lg[-1].float(), it["pos"], it["neg"])
            acc += _span_steer_atp(model, it["ids_rule"], it["span_rule"], ro, [sign * b for b in betas], dims) / len(suite[t])
        np.savez_compressed(out_dir / f"atp_{t}.npz", score=acc.astype(np.float32), betas=np.array(betas), sign=sign)
        log(f"[{args.model} atp] {t}: n={len(suite[t])} max={acc.max():.3f} sum+={np.clip(acc, 0, None).sum(axis=(1, 2))}")
    if do_cost:
        math_fit, _, _, _ = _build_baseline_splits(tok, args.model, n_fit=args.n_base, n_test=args.n_base)
        signed = np.zeros((len(betas), dims["n_layers"], dims["n_heads"]))
        absval = np.zeros_like(signed)
        for it in math_fit:
            ro = lambda lg, it=it: torch.log_softmax(lg[-1].float(), dim=-1)[it["target_id"]]
            a = _span_steer_atp(model, it["ids"], it["span"], ro, betas, dims)
            signed += a / len(math_fit)
            absval += np.abs(a) / len(math_fit)
        np.savez_compressed(out_dir / "atp_cost.npz", signed=signed.astype(np.float32), abs=absval.astype(np.float32), betas=np.array(betas))
        log(f"[{args.model} atp] cost saved (n={len(math_fit)})")


def _atp_task_maps(out_dir: Path, beta: float, prefix: str = "atp") -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Per-task AtP maps (files {prefix}_{task}.npz) and math-cost map at the requested beta."""
    maps = {}
    for t in TASKS_12:
        f = out_dir / f"{prefix}_{t}.npz"
        if f.exists():  # a task with no map counts as an empty one
            z = np.load(f)
            maps[t] = z["score"][list(z["betas"]).index(beta)].astype(np.float64)
    shape = next(iter(maps.values())).shape
    maps = {t: maps.get(t, np.zeros(shape)) for t in TASKS_12}
    if not (out_dir / "atp_cost.npz").exists():  # trace-readout runs have no math-cost map
        return maps, np.zeros(shape)
    zc = np.load(out_dir / "atp_cost.npz")
    return maps, zc["abs"][list(zc["betas"]).index(beta)].astype(np.float64)


def _atp_general_scores(maps: Dict[str, np.ndarray], exclude_tier: str = "") -> Dict[str, np.ndarray]:
    """Combine signed per-task AtP maps into cross-tier head scores.

    Each task map is scaled by its mean |score| so every task counts equally; tasks
    average within a tier. 'mean' averages tiers; 'min' takes the worst tier, so a
    head ranks high only if boosting it helps every tier.
    """
    tiers = []
    for tn, tl in TIERS.items():
        if tn == exclude_tier:
            continue
        tl = [t for t in tl if np.abs(maps[t]).max() > 0]  # tasks with no compliant/violating traces have empty maps
        if tl:
            tiers.append(np.mean([maps[t] / (np.abs(maps[t]).mean() + 1e-12) for t in tl], axis=0))
    arr = np.stack(tiers)
    return {"mean": arr.mean(axis=0), "min": arr.min(axis=0)}


def part_verify(args):
    """Exact single-head steering on a candidate pool (AtP top heads + IG top heads):
    per-task rule log-odds gain on fit items and math KL, saved to verify_b{beta}.json."""
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    beta = float(args.betas.split(",")[0])
    shard, n_shard = (int(x) for x in args.shard.split("/"))
    out_json = out_dir / (f"verify_b{beta:g}.json" if n_shard == 1 else f"verify_b{beta:g}_s{shard}.json")
    res = json.load(open(out_json)) if out_json.exists() else {"git_hash": get_git_hash(), "beta": beta, "heads": {}}
    maps, _ = _atp_task_maps(out_dir, beta, args.map_prefix)
    score = _atp_general_scores(maps)["mean"]
    if args.pool_strata > 1:
        # top AtP heads within each depth band, so exact steering (not AtP alone) decides the depth
        bands = np.array_split(np.arange(score.shape[0]), args.pool_strata)
        atp_top = [h for b in bands for h in _top_heads(score, args.pool // args.pool_strata, eligible=np.isin(np.arange(score.shape[0]), b)[:, None])]
    else:
        atp_top = _top_heads(score, args.pool)
    ig_sets = json.load(open(out_dir / "head_sets.json"))["sets"] if (out_dir / "head_sets.json").exists() else {}
    ig_top = [tuple(x) for x in ig_sets.get(f"gen_ratio_{args.pool // 2}", [])]
    pool = list(dict.fromkeys([tuple(h) for h in atp_top] + ig_top))[shard::n_shard]  # parallel jobs take every n-th candidate
    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    suite = build_twelve_task_suite(tok, args.model, n=args.n_verify, seed=0)
    math_fit, _, _, _ = _build_baseline_splits(tok, args.model, n_fit=args.n_verify, n_test=args.n_verify)
    nH = dims["n_heads"]
    nat = {t: [_log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], {}, 0.0, nH), it["pos"], it["neg"]).item() for it in suite[t]] for t in TASKS_12}
    math_nat = [torch.log_softmax(_steered_logits(model, it["ids"], it["span"], {}, 0.0, nH), -1) for it in math_fit]
    for L, h in pool:
        key = f"{L},{h}"
        if key in res["heads"]:
            continue
        if clock.used_min() > args.budget_min - 3:
            break
        hmap = {L: [h]}
        gains = {}
        for t in TASKS_12:
            b = -beta if t in NEG_STEER_TASKS else beta
            gains[t] = float(np.mean([_log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], hmap, b, nH), it["pos"], it["neg"]).item() - l0 for it, l0 in zip(suite[t], nat[t])]))
        kl = float(np.mean([(lp0.exp() * (lp0 - torch.log_softmax(_steered_logits(model, it["ids"], it["span"], hmap, beta, nH), -1))).sum().item() for it, lp0 in zip(math_fit, math_nat)]))
        res["heads"][key] = {"gains": gains, "math_kl": kl}
        if len(res["heads"]) % 10 == 0:
            dump(res, str(out_json))
            log(f"[{args.model} verify] {len(res['heads'])}/{len(pool)} heads ({clock.used_min():.0f}m)")
    dump(res, str(out_json))
    log(f"[{args.model} verify] done {len(res['heads'])}/{len(pool)}")


def _load_sets(out_dir: Path) -> Dict[str, Any]:
    """All named head sets for a model: IG sets, AtP/verified sets, greedy sets."""
    sets: Dict[str, Any] = {}
    for fn in ["head_sets.json"] + sorted(p.name for p in out_dir.glob("*_sets.json") if p.name != "head_sets.json") + sorted(p.name for p in out_dir.glob("greedy_*.json")):
        if (out_dir / fn).exists():
            sets.update(json.load(open(out_dir / fn)).get("sets", {}))
    return sets


def part_greedy(args):
    """Accept/reject scan down the verified single-head ranking: keep a head only if the exact
    set-level gain on fit items rises (worst tier for --greedy-obj min, mean otherwise) and
    math KL stays under --kl-cap. Reads the ver_* ranking from {map_prefix}_sets.json; writes greedy_{obj}_b{beta}.json."""
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    beta = float(args.betas.split(",")[0])
    order = [tuple(h) for h in json.load(open(out_dir / f"{args.map_prefix}_sets.json"))["sets"][f"ver_v{args.greedy_obj}_b{beta:g}_128"]]
    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    nH = dims["n_heads"]
    # fit items disjoint from verify's first n_verify items, to limit selection overfit
    suite = {t: v[args.n_verify:] for t, v in build_twelve_task_suite(tok, args.model, n=args.n_verify + args.n_tf, seed=0).items()}
    math_fit, _, _, _ = _build_baseline_splits(tok, args.model, n_fit=args.n_verify, n_test=args.n_verify)
    nat = {t: [_log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], {}, 0.0, nH), it["pos"], it["neg"]).item() for it in suite[t]] for t in TASKS_12}
    math_nat = [torch.log_softmax(_steered_logits(model, it["ids"], it["span"], {}, 0.0, nH), -1) for it in math_fit]
    scale = {t: max(abs(float(np.mean(nat[t]))), 1.0) for t in TASKS_12}

    def _evaluate(heads):
        hmap = _group_by_layer(heads)
        g = {}
        for t in TASKS_12:
            b = -beta if t in NEG_STEER_TASKS else beta
            g[t] = float(np.mean([_log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], hmap, b, nH), it["pos"], it["neg"]).item() - l0 for it, l0 in zip(suite[t], nat[t])])) / scale[t]
        tier = [np.mean([g[t] for t in tl]) for tl in TIERS.values()]
        kl = float(np.mean([(lp0.exp() * (lp0 - torch.log_softmax(_steered_logits(model, it["ids"], it["span"], hmap, beta, nH), -1))).sum().item() for it, lp0 in zip(math_fit, math_nat)]))
        return (min(tier) if args.greedy_obj == "min" else float(np.mean(tier))), kl

    kept: List[Tuple[int, int]] = []
    best, trace = 0.0, []
    for h in order:
        if clock.used_min() > args.budget_min - 5 or len(kept) >= args.k:
            break
        sc, kl = _evaluate(kept + [h])
        if sc > best and kl <= args.kl_cap:
            kept.append(h)
            best = sc
        trace.append({"head": h, "score": round(sc, 4), "kl": round(kl, 5), "kept": h in kept, "k": len(kept)})
        log(f"[{args.model} greedy] try {h}: score={sc:+.3f} kl={kl:.4f} -> k={len(kept)} best={best:+.3f} ({clock.used_min():.0f}m)")
    name = f"greedy_{args.greedy_obj}_b{beta:g}"
    sets = {f"{name}_{k}": kept[:k] for k in (4, 8, 16, 32, 64) if k <= len(kept)}
    sets[f"{name}_all"] = kept
    rng = np.random.default_rng(779)
    for k in [k for k in (4, 8, 16, 32, 64) if k <= len(kept)]:
        rnd = _layer_matched_random_mask(kept[:k], dims, rng)
        sets[f"{name}_rnd_{k}"] = [(int(L), int(h)) for L, h in zip(*np.where(rnd > 0.5))]
    dump({"git_hash": get_git_hash(), "sets": sets, "trace": trace}, str(out_dir / f"{name}.json"))


def part_atp_select(args):
    """CPU only: build AtP head sets (and layer-matched random controls) into {prefix}_sets.json."""
    P = args.map_prefix
    out_dir = Path(args.out) / args.model
    k_grid = [int(x) for x in args.k_grid.split(",") if x.strip()]
    rng = np.random.default_rng(778)
    sets: Dict[str, Any] = {}
    for beta in [float(b) for b in args.betas.split(",")]:
        maps, cost = _atp_task_maps(out_dir, beta, P)
        sc = _atp_general_scores(maps)
        L_n, H_n = cost.shape
        cost_n = cost / (cost.mean() + 1e-12)
        for k in k_grid:
            for name, score in (("mean", sc["mean"]), ("min", sc["min"]), ("meanc", sc["mean"] - args.cost_lambda * cost_n)):
                heads = _top_heads(score, k)
                sets[f"{P}_{name}_b{beta:g}_{k}"] = heads
                if name == "mean":
                    rnd = _layer_matched_random_mask(heads, {"n_layers": L_n, "n_heads": H_n}, rng)
                    sets[f"{P}_rnd_b{beta:g}_{k}"] = [(int(L), int(h)) for L, h in zip(*np.where(rnd > 0.5))]
            # the same ranking within the late half, where dense steering works on every model so far
            late = _top_heads(sc["mean"], k, eligible=(np.arange(L_n) >= L_n // 2)[:, None])
            sets[f"{P}_late_b{beta:g}_{k}"] = late
            rnd = _layer_matched_random_mask(late, {"n_layers": L_n, "n_heads": H_n}, rng)
            sets[f"{P}_lrnd_b{beta:g}_{k}"] = [(int(L), int(h)) for L, h in zip(*np.where(rnd > 0.5))]
        for t, m in maps.items():  # single-task sets: does one task need fewer heads on its own map?
            if np.abs(m).max() > 0:
                for k in (4, 8, 16):
                    sets[f"{P}_task_{t}_b{beta:g}_{k}"] = _top_heads(m, k)
        for tn in TIERS:
            sl = _atp_general_scores(maps, exclude_tier=tn)["mean"]
            for k in (16, 32, 64, 128):  # held-out-tier transfer at each model's knee
                sets[f"{P}_loto_{tn}_b{beta:g}_{k}"] = _top_heads(sl, k)
        vfs = sorted(out_dir.glob(f"verify_b{beta:g}.json")) + sorted(out_dir.glob(f"verify_b{beta:g}_s*.json"))
        if vfs:
            ver = {k: v for vf in vfs for k, v in json.load(open(vf))["heads"].items()}
            heads = [tuple(int(x) for x in k.split(",")) for k in ver]
            g = np.array([[ver[k]["gains"][t] for t in TASKS_12] for k in ver])  # [P, 12]
            g = g / (np.abs(g).mean(axis=0, keepdims=True) + 1e-12)  # each task counts equally
            tier = np.stack([g[:, [TASKS_12.index(t) for t in tl]].mean(axis=1) for tl in TIERS.values()], axis=1)
            kl = np.array([ver[k]["math_kl"] for k in ver])
            klp = kl / (np.median(kl) + 1e-12)
            for name, sc in (("vmean", tier.mean(1)), ("vmin", tier.min(1)), ("vmeanc", tier.mean(1) - args.cost_lambda * klp)):
                order = np.argsort(sc)[::-1]
                for k in k_grid:
                    if k <= len(heads):
                        sets[f"ver_{name}_b{beta:g}_{k}"] = [heads[i] for i in order[:k]]
                        if name == "vmean":
                            rnd = _layer_matched_random_mask(sets[f"ver_vmean_b{beta:g}_{k}"], {"n_layers": L_n, "n_heads": H_n}, rng)
                            sets[f"ver_rnd_b{beta:g}_{k}"] = [(int(L), int(h)) for L, h in zip(*np.where(rnd > 0.5))]
    dump({"sets": sets}, str(out_dir / f"{P}_sets.json"))
    log(f"[{args.model} atp_select] {len(sets)} sets -> {out_dir / f'{P}_sets.json'}")


def part_tfsteer(args):
    """Teacher-forced steering Pareto: for each named head set and beta, the held-out
    rule log-odds gain from the span boost (as a fraction of the natural rule effect)
    and the KL it causes on plain GSM8K next-token predictions."""
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    betas = [float(b) for b in args.betas.split(",")]
    all_sets = _load_sets(out_dir)
    names = [n.strip() for n in args.sets.split(",") if n.strip()]
    missing = [n for n in names if n not in all_sets]
    assert not missing, f"unknown head sets: {missing}"
    out_json = out_dir / f"tfsteer_{args.tag or 'main'}.json"
    res = json.load(open(out_json)) if out_json.exists() else {"git_hash": get_git_hash(), "model": args.model, "runs": {}}

    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    held = _held_out_suite(tok, args.model, args.n_fit, args.n_tf)
    _, math_test, _, _ = _build_baseline_splits(tok, args.model, n_fit=args.n_base, n_test=args.n_base)
    nat: Dict[str, List[Tuple[float, float]]] = {}
    for t in TASKS_12:
        nat[t] = []
        for it in held[t]:
            lr = _log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], {}, 0.0, dims["n_heads"]), it["pos"], it["neg"]).item()
            lc = _log_odds(_steered_logits(model, it["ids_ctrl"], it["span_rule"], {}, 0.0, dims["n_heads"]), it["pos"], it["neg"]).item()
            nat[t].append((lr, lc))
    math_nat = [torch.log_softmax(_steered_logits(model, it["ids"], it["span"], {}, 0.0, dims["n_heads"]), -1) for it in math_test]
    res["nat_gap"] = {t: float(np.mean([a - b for a, b in nat[t]])) for t in TASKS_12}

    for name in names:
        hmap = _group_by_layer([tuple(x) for x in all_sets[name]])
        for beta in betas:
            key = f"{name}@{beta:g}"
            if key in res["runs"]:
                continue
            if clock.used_min() > args.budget_min - 3:
                log(f"[{args.model} tfsteer] budget reached before {key}")
                dump(res, str(out_json))
                return
            per_task = {}
            for t in TASKS_12:
                sign = -1.0 if t in NEG_STEER_TASKS else 1.0
                d = [
                    _log_odds(_steered_logits(model, it["ids_rule"], it["span_rule"], hmap, sign * beta, dims["n_heads"]), it["pos"], it["neg"]).item() - lr
                    for it, (lr, _) in zip(held[t], nat[t])
                ]
                per_task[t] = {"gain_nats": round(float(np.mean(d)), 3), "gain_frac": round(float(np.mean(d)) / max(abs(res["nat_gap"][t]), 0.5), 3)}
            kls, dlp = [], []
            for it, lp0 in zip(math_test, math_nat):
                lp1 = torch.log_softmax(_steered_logits(model, it["ids"], it["span"], hmap, beta, dims["n_heads"]), -1)
                kls.append(float((lp0.exp() * (lp0 - lp1)).sum()))
                dlp.append(float(lp1[it["target_id"]] - lp0[it["target_id"]]))
            tier = {tn: round(float(np.mean([per_task[t]["gain_frac"] for t in tl])), 3) for tn, tl in TIERS.items()}
            res["runs"][key] = {
                "k": len(all_sets[name]), "beta": beta,
                "macro_frac": round(float(np.mean(list(tier.values()))), 3),
                "n_tasks_up": int(sum(per_task[t]["gain_nats"] > 0 for t in TASKS_12)),
                "tier_frac": tier, "math_kl": round(float(np.mean(kls)), 5),
                "math_dlogp": round(float(np.mean(dlp)), 4), "per_task": per_task,
            }
            dump(res, str(out_json))
            log(f"[{args.model} tfsteer] {key}: macro={res['runs'][key]['macro_frac']:+.3f} up={res['runs'][key]['n_tasks_up']}/12 tiers={tier} kl={np.mean(kls):.4f} ({clock.used_min():.0f}m)")


def part_regrade(args):
    """Rescore steer runs from their saved traces with the current graders (CPU, tokenizer only)."""
    out_dir = Path(args.out) / args.model
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    for tf in sorted(out_dir.glob("steer_*_texts.jsonl")):
        js = out_dir / tf.name.replace("_texts.jsonl", ".json")
        res = json.load(open(js))
        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for ln in open(tf):
            r = json.loads(ln)
            by_task.setdefault(r["task"], []).append(r)
        for t, recs in by_task.items():
            graded = [grade_free_gen_12(t, {"meta": r["meta"]}, r["text"], tok=tok, model_key=args.model) for r in recs[-args.n_steer:]]
            row = res["tasks"].get(t, {})
            row.update({"comply": float(np.mean([g["comply"] for g in graded])), "comply_ci95": boot_ci([g["comply"] for g in graded])})
            for key in ("acc", "comply_open", "comply_strict", "degenerate", "numbered_frac", "casual_per100", "line_frac", "fr_ratio", "n_sent", "no_mention"):
                if key in graded[0]:
                    row[key] = float(np.mean([g[key] for g in graded]))
            res["tasks"][t] = row
        dump(res, str(js))
        log(f"[regrade] {js.name}: " + " ".join(f"{t}={res['tasks'][t]['comply']:.2f}" for t in by_task))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--part", required=True, choices=["lxh", "base_imp", "select", "steer", "atp", "atp_select", "tfsteer", "regrade", "verify", "greedy", "atp_trace", "tftrace", "hdir"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n-fit", type=int, default=32)
    ap.add_argument("--n-base", type=int, default=32)
    ap.add_argument("--n-tf", type=int, default=24)
    ap.add_argument("--n-steer", type=int, default=24)
    ap.add_argument("--source", default="gsm8k", choices=["gsm8k", "math_mid", "math_hard", "aime"], help="steer: word-problem pool under the rules")
    ap.add_argument("--item-seed", type=int, default=1, help="steer: free-gen item sample (trace-readout selection uses seed-1 traces, so use another seed for held-out items)")
    ap.add_argument("--n-gsm", type=int, default=48)
    ap.add_argument("--max-tok", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=0, help="steer: generation batch size (0 = per-model default); eager attention on long AIME prompts needs less")
    ap.add_argument("--k-grid", default="4,8,16,32,64,128,256")
    ap.add_argument("--arm", default="gen_ratio", choices=["natural", "gen_ratio", "gen_gmean", "imp_matched", "random"])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--betas", default="4,8", help="atp/tfsteer: span-bias strengths")
    ap.add_argument("--set", default="", help="steer: head-set name from head_sets.json or atp_sets.json (overrides --arm/--k)")
    ap.add_argument("--sets", default="", help="tfsteer: comma-separated head-set names")
    ap.add_argument("--pool", type=int, default=128, help="verify: AtP top-N plus IG top-N/2 candidates")
    ap.add_argument("--shard", default="0/1", help="verify: i/n, this job checks every n-th candidate from i (one output file per shard)")
    ap.add_argument("--pool-strata", type=int, default=1, help="verify: split the AtP pool evenly across this many depth bands")
    ap.add_argument("--n-verify", type=int, default=6, help="verify: fit items per task / math items")
    ap.add_argument("--map-prefix", default="atp", help="atp_select: per-task map files ({prefix}_{task}.npz): atp or atptr")
    ap.add_argument("--trace-runs", default="", help="atp_trace/tftrace: steer tags whose saved traces serve as readout sequences")
    ap.add_argument("--max-trace-tok", type=int, default=768)
    ap.add_argument("--greedy-obj", default="mean", choices=["mean", "min"])
    ap.add_argument("--kl-cap", type=float, default=0.02)
    ap.add_argument("--cost-lambda", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reuse-base-npz", default="")
    ap.add_argument("--include-gsm", action="store_true")
    ap.add_argument("--ctrl-prompt", action="store_true", help="steer: use each item's neutral control prompt instead of the rule")
    ap.add_argument("--graft-from", default="", help="steer: model key whose weights replace the --graft-set heads of --model")
    ap.add_argument("--graft-sel", default="", help="steer: sets JSON (atptr_sets.json) holding --graft-set")
    ap.add_argument("--graft-set", default="", help="steer: head set to graft, e.g. atptr_mean_b4_32")
    ap.add_argument("--adapter", default="", help="steer: LoRA adapter folder to merge into --model before generating")
    ap.add_argument("--prefill-chunk", type=int, default=256, help="steer: read prompts (and resumed text) this many tokens at a time (0 = at once); same output, less memory")
    ap.add_argument("--seg-tok", type=int, default=0, help="steer: generate and save in segments of N new tokens, so a batch can span jobs (0 = whole batch)")
    ap.add_argument("--min-think", type=int, default=0, help="steer: block </think> for the first N new tokens")
    ap.add_argument("--opener", default="", choices=["", "style", "echo", "self", "echo_self"], help="steer: start the trace in the rule's style (OPENERS), by restating the rule, or with the model's own answer-mode first line")
    ap.add_argument("--hdir", default="self", help="steer: head-direction map (hdir_{task}.npz); 'self' = each task's own")
    ap.add_argument("--hdir-k", type=int, default=32)
    ap.add_argument("--hdir-alpha", type=float, default=0.0, help="steer: shift size in units of each head's spread; 0 = off")
    ap.add_argument("--hdir-min-layer", type=int, default=0)
    ap.add_argument("--span-sub", default="", help="steer: bias only this phrase of the rule")
    ap.add_argument("--span-user", action="store_true", help="steer: bias the whole user message instead of the rule (rule-agnostic)")
    ap.add_argument("--force-close", action="store_true", help="cue the likeliest boxed answer on traces that hit --max-tok")
    ap.add_argument("--no-tf-eval", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--budget-min", type=float, default=110.0)
    ap.add_argument("--out", default="results/general_control")
    args = ap.parse_args()

    if args.part == "lxh":
        part_lxh(args)
    elif args.part == "base_imp":
        part_base_imp(args)
    elif args.part == "select":
        part_select(args)
    elif args.part == "steer":
        part_steer(args)
    elif args.part == "atp":
        part_atp(args)
    elif args.part == "atp_select":
        part_atp_select(args)
    elif args.part == "tfsteer":
        part_tfsteer(args)
    elif args.part == "atp_trace":
        part_atp_trace(args)
    elif args.part == "tftrace":
        part_tftrace(args)
    elif args.part == "hdir":
        part_hdir(args)
    elif args.part == "greedy":
        part_greedy(args)
    elif args.part == "verify":
        part_verify(args)
    elif args.part == "regrade":
        part_regrade(args)


if __name__ == "__main__":
    main()
