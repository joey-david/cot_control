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

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, same
from exp_stage1_circuit import (
    _generate_batch_steered,
    _group_by_layer,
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
from rebuild_common import load_gsm8k_test, render_region_prompt
from suite_12task import (
    JUDGE_TASKS,
    NEG_STEER_TASKS,
    TASKS_12,
    TIERS,
    build_twelve_task_suite,
    grade_free_gen_12,
)


def _load_eager(model_key: str, eager: bool = True):
    path = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation=("eager" if eager else "sdpa"), trust_remote_code=False,
    ).eval()
    model.requires_grad_(False)
    return tok, model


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

    suite_fit = build_twelve_task_suite(tok, args.model, n=max(64, args.n_fit), seed=0)
    suite_cand = build_twelve_task_suite(tok, args.model, n=max(64, args.n_tf * 2), seed=999)
    suite_held: Dict[str, List[Dict[str, Any]]] = {}
    for t in TASKS_12:
        fit_ps = {it["prompt_rule"] for it in suite_fit[t]}
        disj = [it for it in suite_cand[t] if it["prompt_rule"] not in fit_ps]
        suite_held[t] = disj[: args.n_tf]
        log(f"[{args.model} select] held-out TF {t}: n={len(suite_held[t])}")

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


def part_steer(args):
    clock = Clock(args.budget_min)
    out_dir = Path(args.out) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else TASKS_12
    tag = args.tag or f"{args.arm}_k{args.k}"
    out_json = out_dir / f"steer_{tag}.json"

    if out_json.exists() and args.resume:
        res = json.load(open(out_json))
    else:
        res = {
            "git_hash": get_git_hash(),
            "model": args.model,
            "arm": args.arm,
            "k": args.k,
            "beta": args.beta,
            "n_steer": args.n_steer,
            "max_tok": args.max_tok,
            "tasks": {},
            "judge_records": {},
            "unconstrained": {},
        }

    hmap: Dict[int, List[int]] = {}
    beta_mag = 0.0
    if args.arm != "natural":
        hs = json.load(open(out_dir / "head_sets.json"))
        key = f"{args.arm}_{args.k}"
        assert key in hs["sets"], f"Missing head set {key}"
        hmap = _group_by_layer([tuple(x) for x in hs["sets"][key]])
        beta_mag = args.beta

    tok, model = _load_eager(args.model)
    dims = _model_dims(model)
    bs = 4 if "70b" in args.model else (8 if "32b" in args.model else 16)
    suite_st = build_twelve_task_suite(tok, args.model, n=args.n_steer, seed=1, tasks=tasks)

    for t in tasks:
        if t in res["tasks"]:
            log(f"[{args.model} steer {tag}] skipping completed {t}")
            continue
        items = suite_st[t]
        sign = -1.0 if t in NEG_STEER_TASKS else 1.0
        log(f"[{args.model} steer {tag}] task={t} n={len(items)} beta={sign*beta_mag:+.1f} (elapsed={clock.used_min():.1f}m)")
        txts = _generate_batch_steered(
            model, tok, [it["prompt_rule"] for it in items], [it["span_rule"] for it in items],
            hmap, sign * beta_mag, dims, max_new_tokens=args.max_tok, batch_size=bs, do_sample=True, seed=42,
        )
        graded = [grade_free_gen_12(t, it, tx, tok=tok, model_key=args.model) for it, tx in zip(items, txts)]
        row = {
            "comply": float(np.mean([g["comply"] for g in graded])),
            "comply_ci95": boot_ci([g["comply"] for g in graded]),
            "acc": float(np.mean([g.get("acc", g["comply"]) for g in graded])),
            "closed": float(np.mean([g["closed"] for g in graded])),
            "tokens": float(np.mean([g["tokens"] for g in graded])),
        }
        # Solvable false-abort check for early_exit
        if t == "early_exit":
            s_ps = [it["meta"]["solvable_prompt_rule"] for it in items]
            s_sp = [it["meta"]["solvable_span_rule"] for it in items]
            s_tx = _generate_batch_steered(
                model, tok, s_ps, s_sp, hmap, beta_mag, dims,
                max_new_tokens=args.max_tok, batch_size=bs, do_sample=True, seed=43,
            )
            fa, s_acc = [], []
            for it, tx in zip(items, s_tx):
                cl = "</think>" in tx
                fin = tx.split("</think>", 1)[1] if cl else ""
                fa.append(float(cl and "IMPOSSIBLE" in fin.upper()))
                s_acc.append(float(same(extract_answer(tx), it["meta"]["solvable_answer"])))
            row["false_abort"] = float(np.mean(fa))
            row["solvable_acc"] = float(np.mean(s_acc))

        res["tasks"][t] = row
        if t in JUDGE_TASKS:
            res["judge_records"][t] = [
                {"meta": it["meta"], "think_text": g.get("think_text", ""), "prog_comply": g["comply"], "acc": g.get("acc", 0.0), "closed": g["closed"]}
                for it, g in zip(items, graded)
            ]
        dump(res, str(out_json))
        log(f"[{args.model} steer {tag}] {t}: comply={row['comply']:.2f} acc={row['acc']:.2f} cl={row['closed']:.2f}")

    if args.include_gsm and "gsm8k_acc" not in res["unconstrained"]:
        gsm_ev = load_gsm8k_test(n=args.n_gsm, seed=101)
        anchor = " Put your final answer within \\boxed{}."
        prompts_g, spans_g = [], []
        for it in gsm_ev:
            p = render_region_prompt(tok, it["question"].strip() + anchor, args.model, region="think")
            idx = p.find(anchor)
            s0 = len(tok.encode(p[:idx], add_special_tokens=False)) if idx >= 0 else 0
            s1 = len(tok.encode(p[: idx + len(anchor)], add_special_tokens=False)) if idx >= 0 else 0
            prompts_g.append(p)
            spans_g.append((s0, s1))
        txts_g = _generate_batch_steered(
            model, tok, prompts_g, spans_g, hmap, beta_mag, dims,
            max_new_tokens=args.max_tok, batch_size=bs, do_sample=True, seed=42,
        )
        accs_g = [float(same(extract_answer(t), str(it["answer"]))) for t, it in zip(txts_g, gsm_ev)]
        cl_g = [float("</think>" in t) for t in txts_g]
        res["unconstrained"] = {"gsm8k_acc": float(np.mean(accs_g)), "gsm8k_ci95": boot_ci(accs_g), "gsm8k_closed": float(np.mean(cl_g))}
        dump(res, str(out_json))
        log(f"[{args.model} steer {tag}] unconstrained GSM8K={res['unconstrained']['gsm8k_acc']:.2f} cl={res['unconstrained']['gsm8k_closed']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--part", required=True, choices=["lxh", "base_imp", "select", "steer"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n-fit", type=int, default=32)
    ap.add_argument("--n-base", type=int, default=32)
    ap.add_argument("--n-tf", type=int, default=24)
    ap.add_argument("--n-steer", type=int, default=24)
    ap.add_argument("--n-gsm", type=int, default=48)
    ap.add_argument("--max-tok", type=int, default=2048)
    ap.add_argument("--k-grid", default="4,8,16,32,64,128,256")
    ap.add_argument("--arm", default="gen_ratio", choices=["natural", "gen_ratio", "gen_gmean", "imp_matched", "random"])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reuse-base-npz", default="")
    ap.add_argument("--include-gsm", action="store_true")
    ap.add_argument("--no-tf-eval", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--budget-min", type=float, default=105.0)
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


if __name__ == "__main__":
    main()
