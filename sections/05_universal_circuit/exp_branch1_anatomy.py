"""Branch 1 (#3): Control-Head Anatomy, Logit-Lens Writes, OLMo-3-32B Anomaly & Instruct<->Think Weight Transplant.

Parts:
  --part anatomy     : 6-region attention map (bos, rule_span, problem_other, think_tag, cot_prefix, last_tok),
                       direct logit-lens write decomposition (pos boost vs neg suppression), and signed
                       region-targeted attention-bias sweep (rule_span vs think_tag vs cot_prefix).
  --part weight_diff : Head-level W_Q/W_K/W_V/W_O & layer MLP Frobenius drift across Base->Instruct->Think,
                       plus causal weight-transplant from Instruct -> Think (32 sel heads QKVO, QK-only,
                       VO-only, general-32, imp-matched-32, mid-layer residual) on held-out 5-domain control
                       & held-out math/prose KL.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log
from exp_stage1_circuit import DOMAINS, _group_by_layer, _layers, _log_odds, _model_dims
from exp_stage1_selectivity import _build_baseline_splits, _capture_z_and_logits
from suite_5domain import build_five_domain_suite


def _find_think_span(tok, ids: List[int]) -> Tuple[int, int]:
    """Locate the '<think>' token(s) in ids; returns (t0, t1)."""
    think_ids = tok.encode("<think>", add_special_tokens=False)
    if think_ids:
        k = len(think_ids)
        for i in range(len(ids) - k, -1, -1):
            if ids[i : i + k] == think_ids:
                return i, i + k
    # Fallback: search decoded tokens containing 'think'
    for i in range(len(ids) - 1, -1, -1):
        if "think" in tok.decode([ids[i]]):
            return i, i + 1
    return max(1, len(ids) // 2), max(1, len(ids) // 2) + 1


def _region_masks(n_tok: int, rule_span: Tuple[int, int], think_span: Tuple[int, int]) -> Dict[str, np.ndarray]:
    """Six disjoint non-overlapping regions covering [0, n_tok)."""
    idx = np.arange(n_tok)
    s0, s1 = max(1, rule_span[0]), min(n_tok - 1, rule_span[1])
    t0, t1 = max(1, think_span[0]), min(n_tok - 1, think_span[1])
    bos = idx == 0
    last = idx == (n_tok - 1)
    rule = (idx >= s0) & (idx < s1) & (~bos) & (~last)
    think = (idx >= t0) & (idx < t1) & (~bos) & (~last) & (~rule)
    cot = (idx >= t1) & (~last) & (~bos) & (~rule) & (~think)
    prob = (~bos) & (~last) & (~rule) & (~think) & (~cot)
    return {
        "bos": bos,
        "rule_span": rule,
        "problem_other": prob,
        "think_tag": think,
        "cot_prefix": cot,
        "last_tok": last,
    }


@torch.no_grad()
def _capture_attn_and_z_and_final(model, ids: List[int], dims: Dict[str, int]):
    """Capture pre-o_proj z [L, H, D], last-token attention [L, H, T], final hidden norm scale, and logits."""
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    z_heads = [None] * n_layers
    h_final = {}
    hdls = []
    for L in range(n_layers):
        def _pre_o(_m, inp, ly=L):
            z_heads[ly] = inp[0][0, -1].detach().float().view(n_heads, head_dim).cpu()
        hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_pre_o))

    def _pre_norm(_m, inp):
        h_final["pre"] = inp[0][0, -1].detach().float().cpu()
    hdls.append(model.model.norm.register_forward_pre_hook(_pre_norm))

    try:
        out = model(torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False, output_attentions=True)
    finally:
        for h in hdls:
            h.remove()

    # Stack last-query attention weights: [L, H, T]
    attn_last = torch.stack([out.attentions[L][0, :, -1, :].detach().float().cpu() for L in range(n_layers)], dim=0)
    z_t = torch.stack(z_heads, dim=0)
    logits = out.logits[0, -1].detach().float().cpu()
    return z_t, attn_last, h_final["pre"], logits


@torch.no_grad()
def _direct_logit_lens_for_heads(
    model,
    delta_z: torch.Tensor,  # [L, H, D] on CPU
    h_pre_norm: torch.Tensor,  # [hidden] on CPU
    head_list: Sequence[Tuple[int, int]],
    pos_ids: List[int],
    neg_ids: List[int],
    dims: Dict[str, int],
) -> Dict[str, Any]:
    """Project each head's delta_z through W_O -> final RMSNorm linearization -> lm_head onto pos/neg tokens."""
    norm_w = model.model.norm.weight.detach().float().cpu()
    eps = float(getattr(model.model.norm, "variance_epsilon", getattr(model.model.norm, "eps", 1e-6)))
    rms = torch.sqrt(torch.mean(h_pre_norm ** 2) + eps)
    lm_w = model.lm_head.weight.detach()
    w_pos = lm_w[pos_ids].float().cpu().mean(dim=0)  # [hidden]
    w_neg = lm_w[neg_ids].float().cpu().mean(dim=0)  # [hidden]
    # Scale direction by RMSNorm diagonal (exact first-order logit lens)
    d_pos = (w_pos * norm_w) / rms
    d_neg = (w_neg * norm_w) / rms
    head_dim = dims["head_dim"]

    per_head = {}
    tot_pos, tot_neg = 0.0, 0.0
    for L, h in head_list:
        wo_full = _layers(model)[L].self_attn.o_proj.weight.detach()  # [hidden, n_heads*head_dim]
        wo_slice = wo_full[:, h * head_dim : (h + 1) * head_dim].float().cpu()
        dh = wo_slice @ delta_z[L, h]  # [hidden]
        dp = float(torch.dot(dh, d_pos).item())
        dn = float(torch.dot(dh, d_neg).item())
        per_head[f"L{L}H{h}"] = {"d_pos": dp, "d_neg": dn, "d_lo": dp - dn}
        tot_pos += dp
        tot_neg += dn
    return {"sum_d_pos": tot_pos, "sum_d_neg": tot_neg, "sum_d_lo": tot_pos - tot_neg, "per_head": per_head}


@torch.no_grad()
def _tf_region_bias_eval(
    model,
    items: List[Dict[str, Any]],
    tok,
    head_map: Dict[int, List[int]],
    region_name: str,
    beta: float,
    dims: Dict[str, int],
) -> float:
    """Teacher-forced mean log-odds under attention bias beta applied to a named token region on head_map."""
    dev = model.device
    los = []
    for it in items:
        ids = it["ids_rule"]
        t_span = _find_think_span(tok, ids)
        rmasks = _region_masks(len(ids), it["span_rule"], t_span)
        idxs = np.where(rmasks[region_name])[0]
        if len(idxs) == 0 or abs(beta) < 1e-8:
            out = model(torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
            los.append(float(_log_odds(out.logits[0, -1], it["pos"], it["neg"]).item()))
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        hdls = []
        # Inject additive bias on the chosen region's attention logits via attention_mask modification per layer?
        # Wait: standard eager attention uses a 4D mask [B, 1, Q, K] shared across heads; to bias ONLY specific heads
        # we wrap self_attn's eager attention output? Even simpler: hook rotary/k or use a custom mask per head!
        # We reuse the exact same pre-hook pattern as exp_stage1_circuit._generate_batch_steered (k-scale? No, additive bias!).
        # Let's check: in exp_stage1_circuit, how does _generate_batch_steered apply head-specific attention bias?
        # We import _patch_eager_head_bias directly or implement exact head-specific bias via monkey-patching sdpa/eager?
        # Let's inspect eager attention: in transformers, we can temporarily wrap attn.forward OR pass 4D mask for all heads,
        # OR even cleaner: use a forward pre-hook on self_attn that builds a [1, n_heads, 1, T] additive bias on the last query!
        # Wait: Qwen3 & OLMo-3 eager_attention_forward accepts attention_mask of shape [B, 1, Q, K] OR [B, H, Q, K]!
        # Let's broadcast attention_mask from [1, 1, T, T] to [1, H, T, T] with +beta on (h, -1, idx_t)!
        n_heads = dims["n_heads"]
        T = len(ids)

        for L, h_idxs in head_map.items():
            h_t = torch.tensor(h_idxs, dtype=torch.long)
            def _attn_pre(_m, args, kwargs, ht=h_t, idxt=idx_t):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                if hs is None:
                    return args, kwargs
                am = kwargs.get("attention_mask", None)
                if am is None or not torch.is_floating_point(am):
                    cm = torch.triu(torch.full((T, T), -1e4, device=hs.device, dtype=hs.dtype), diagonal=1)
                    am4 = cm.view(1, 1, T, T).expand(1, n_heads, T, T).clone()
                else:
                    am4 = am.expand(1, n_heads, am.shape[2], am.shape[3]).clone()
                hi = ht.to(am4.device)
                ii = idxt.to(am4.device)
                blk = am4[0, hi[:, None], -1, ii[None, :]]
                am4[0, hi[:, None], -1, ii[None, :]] = torch.where(blk > -1e4, blk + beta, blk)
                kw = dict(kwargs)
                kw["attention_mask"] = am4
                return args, kw
            hdls.append(_layers(model)[L].self_attn.register_forward_pre_hook(_attn_pre, with_kwargs=True))
        try:
            out = model(torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
            los.append(float(_log_odds(out.logits[0, -1], it["pos"], it["neg"]).item()))
        finally:
            for h in hdls:
                h.remove()
    return float(np.mean(los))


def run_anatomy(args):
    clock = Clock(60.0)
    sel_data = json.load(open(args.sel_json))
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[args.model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dims = _model_dims(model)
    n_eval = 8 if args.smoke else args.n_eval

    sel_heads = [tuple(x) for x in sel_data["heads"]["selective_ratio_32"]]
    gen_heads = [tuple(x) for x in sel_data["heads"]["general_32"]]
    imp_heads = [tuple(x) for x in sel_data["heads"]["importance_matched_32"]]

    suite_fit = build_five_domain_suite(tok, args.model, n=96, seed=0)
    suite_cand = build_five_domain_suite(tok, args.model, n=max(96, n_eval * 2), seed=999)
    regions = ("bos", "rule_span", "problem_other", "think_tag", "cot_prefix", "last_tok")

    out_dom: Dict[str, Any] = {}
    for dom in DOMAINS:
        fit_p = {it["prompt_rule"] for it in suite_fit[dom]}
        items = [it for it in suite_cand[dom] if it["prompt_rule"] not in fit_p][:n_eval]
        log(f"[{args.model} anatomy] domain={dom} (n={len(items)}, elapsed={clock.used_min():.1f}m)")

        reg_stats = {sname: {r: {"rule": [], "ctrl": [], "delta": []} for r in regions} for sname in ("selective_ratio_32", "general_32", "importance_matched_32")}
        per_head_reg = {f"L{L}H{h}": {r: [] for r in regions} for L, h in sel_heads}
        ll_sel = {"d_pos": [], "d_neg": [], "d_lo": [], "per_head_pos": {}, "per_head_neg": {}}
        ll_gen = {"d_pos": [], "d_neg": [], "d_lo": []}
        nat_deltas = []

        for it in items:
            zr, ar, hr_pre, lgr = _capture_attn_and_z_and_final(model, it["ids_rule"], dims)
            zc, ac, _hc_pre, lgc = _capture_attn_and_z_and_final(model, it["ids_ctrl"], dims)
            lo_r = float(_log_odds(lgr, it["pos"], it["neg"]).item())
            lo_c = float(_log_odds(lgc, it["pos"], it["neg"]).item())
            nat_deltas.append(lo_r - lo_c)

            rm_r = _region_masks(len(it["ids_rule"]), it["span_rule"], _find_think_span(tok, it["ids_rule"]))
            rm_c = _region_masks(len(it["ids_ctrl"]), it["span_rule"], _find_think_span(tok, it["ids_ctrl"]))

            for sname, hlist in (("selective_ratio_32", sel_heads), ("general_32", gen_heads), ("importance_matched_32", imp_heads)):
                for r in regions:
                    mr = rm_r[r]
                    mc = rm_c[r]
                    vr = float(np.mean([ar[L, h, mr].sum().item() if mr.any() else 0.0 for L, h in hlist]))
                    vc = float(np.mean([ac[L, h, mc].sum().item() if mc.any() else 0.0 for L, h in hlist]))
                    reg_stats[sname][r]["rule"].append(vr)
                    reg_stats[sname][r]["ctrl"].append(vc)
                    reg_stats[sname][r]["delta"].append(vr - vc)

            for L, h in sel_heads:
                hk = f"L{L}H{h}"
                for r in regions:
                    mr, mc = rm_r[r], rm_c[r]
                    vr = ar[L, h, mr].sum().item() if mr.any() else 0.0
                    vc = ac[L, h, mc].sum().item() if mc.any() else 0.0
                    per_head_reg[hk][r].append(vr - vc)

            dz = zr - zc
            ls = _direct_logit_lens_for_heads(model, dz, hr_pre, sel_heads, it["pos"], it["neg"], dims)
            lg = _direct_logit_lens_for_heads(model, dz, hr_pre, gen_heads, it["pos"], it["neg"], dims)
            ll_sel["d_pos"].append(ls["sum_d_pos"])
            ll_sel["d_neg"].append(ls["sum_d_neg"])
            ll_sel["d_lo"].append(ls["sum_d_lo"])
            for hk, vals in ls["per_head"].items():
                ll_sel["per_head_pos"].setdefault(hk, []).append(vals["d_pos"])
                ll_sel["per_head_neg"].setdefault(hk, []).append(vals["d_neg"])
            ll_gen["d_pos"].append(lg["sum_d_pos"])
            ll_gen["d_neg"].append(lg["sum_d_neg"])
            ll_gen["d_lo"].append(lg["sum_d_lo"])

        sgn = 1.0 if float(np.mean(nat_deltas)) >= 0 else -1.0
        # Summarize logit lens with domain sign applied so positive d_lo = toward compliance
        # If sgn > 0: pos is compliant, neg is violating -> boost = +d_pos, suppress = -d_neg
        # If sgn < 0: neg is compliant, pos is violating -> boost = +d_neg, suppress = -d_pos
        def _summ_ll(d_pos_l, d_neg_l):
            if sgn >= 0:
                boost = np.array(d_pos_l)
                supp = -np.array(d_neg_l)
            else:
                boost = np.array(d_neg_l)
                supp = -np.array(d_pos_l)
            tot = boost + supp
            return {
                "boost_compliant": float(boost.mean()),
                "suppress_violating": float(supp.mean()),
                "total_direct_lo": float(tot.mean()),
                "suppress_share": float(supp.mean() / max(abs(boost.mean()) + abs(supp.mean()), 1e-8)),
            }

        reg_summary = {
            sname: {
                r: {
                    "rule": float(np.mean(reg_stats[sname][r]["rule"])),
                    "ctrl": float(np.mean(reg_stats[sname][r]["ctrl"])),
                    "delta": float(np.mean(reg_stats[sname][r]["delta"])),
                }
                for r in regions
            }
            for sname in reg_stats
        }
        top_head_summary = []
        for L, h in sel_heads[:12]:
            hk = f"L{L}H{h}"
            entry = {"head": hk, "kv_group": int(h // max(1, dims["n_heads"] // dims["n_kv"]))}
            entry["delta_attn"] = {r: float(np.mean(per_head_reg[hk][r])) for r in regions}
            entry["logit_lens"] = _summ_ll(ll_sel["per_head_pos"][hk], ll_sel["per_head_neg"][hk])
            top_head_summary.append(entry)

        out_dom[dom] = {
            "nat_delta_signed": float(np.mean(nat_deltas) * sgn),
            "attn_regions": reg_summary,
            "logit_lens_sel32": _summ_ll(ll_sel["d_pos"], ll_sel["d_neg"]),
            "logit_lens_gen32": _summ_ll(ll_gen["d_pos"], ll_gen["d_neg"]),
            "top12_heads": top_head_summary,
        }

    # Signed region-targeted attention bias sweep on format (crucial for OLMo-3-32B anomaly!)
    fit_fmt = {it["prompt_rule"] for it in suite_fit["format"]}
    fmt_items = [it for it in suite_cand["format"] if it["prompt_rule"] not in fit_fmt][: min(24, n_eval)]
    sel_map = _group_by_layer(sel_heads)
    log(f"[{args.model} anatomy] Running signed region-bias sweep on format (n={len(fmt_items)})...")
    base_lo = _tf_region_bias_eval(model, fmt_items, tok, sel_map, "rule_span", 0.0, dims)
    region_sweep = {"base_lo": base_lo}
    for rname in ("rule_span", "think_tag", "cot_prefix", "bos", "problem_other"):
        region_sweep[rname] = {}
        for beta in (-6.0, -4.0, -2.0, 2.0, 4.0, 6.0):
            lo_b = _tf_region_bias_eval(model, fmt_items, tok, sel_map, rname, beta, dims)
            region_sweep[rname][f"b{beta:+.0f}"] = {"lo": lo_b, "delta": lo_b - base_lo}

    out_path = Path(args.out) / f"{args.model}_anatomy{'_smoke' if args.smoke else ''}{args.tag}.json"
    dump({"git_hash": get_git_hash(), "model": args.model, "dims": dims, "n_eval": n_eval, "domains": out_dom, "format_region_bias_sweep": region_sweep}, str(out_path))
    log(f"[{args.model} anatomy] Saved -> {out_path} (elapsed={clock.used_min():.1f}m)")


def _head_weight_drift(m_src, m_dst, dims: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Compute per-(L,H) relative Frobenius norm drift for W_Q, W_K, W_V, W_O and per-L MLP drift."""
    L_n, H_n, n_kv, hd = dims["n_layers"], dims["n_heads"], dims["n_kv"], dims["head_dim"]
    gs = H_n // n_kv
    dq = np.zeros((L_n, H_n), dtype=np.float64)
    dk = np.zeros((L_n, H_n), dtype=np.float64)
    dv = np.zeros((L_n, H_n), dtype=np.float64)
    do = np.zeros((L_n, H_n), dtype=np.float64)
    dmlp = np.zeros(L_n, dtype=np.float64)

    for L in range(L_n):
        sa1, sa2 = _layers(m_src)[L].self_attn, _layers(m_dst)[L].self_attn
        wq1, wq2 = sa1.q_proj.weight.detach().float().cpu(), sa2.q_proj.weight.detach().float().cpu()
        wk1, wk2 = sa1.k_proj.weight.detach().float().cpu(), sa2.k_proj.weight.detach().float().cpu()
        wv1, wv2 = sa1.v_proj.weight.detach().float().cpu(), sa2.v_proj.weight.detach().float().cpu()
        wo1, wo2 = sa1.o_proj.weight.detach().float().cpu(), sa2.o_proj.weight.detach().float().cpu()
        for h in range(H_n):
            kvh = h // gs
            a, b = h * hd, (h + 1) * hd
            ka, kb = kvh * hd, (kvh + 1) * hd
            dq[L, h] = float((wq2[a:b] - wq1[a:b]).norm() / (wq1[a:b].norm() + 1e-8))
            dk[L, h] = float((wk2[ka:kb] - wk1[ka:kb]).norm() / (wk1[ka:kb].norm() + 1e-8))
            dv[L, h] = float((wv2[ka:kb] - wv1[ka:kb]).norm() / (wv1[ka:kb].norm() + 1e-8))
            do[L, h] = float((wo2[:, a:b] - wo1[:, a:b]).norm() / (wo1[:, a:b].norm() + 1e-8))
        # MLP drift
        ml1, ml2 = _layers(m_src)[L].mlp, _layers(m_dst)[L].mlp
        nums, dens = 0.0, 0.0
        for pname in ("gate_proj", "up_proj", "down_proj"):
            if hasattr(ml1, pname):
                p1 = getattr(ml1, pname).weight.detach().float().cpu()
                p2 = getattr(ml2, pname).weight.detach().float().cpu()
                nums += float((p2 - p1).pow(2).sum())
                dens += float(p1.pow(2).sum())
        dmlp[L] = float(np.sqrt(nums / max(dens, 1e-12)))
    return {"dQ": dq, "dK": dk, "dV": dv, "dO": do, "dMLP": dmlp}


@torch.no_grad()
def _eval_5dom_and_math_kl(model, suite_held, math_test, base_math_logits, dims) -> Dict[str, Any]:
    """Quick held-out natural control (nats per domain) + math KL vs reference logits."""
    dev = model.device
    dom_nats = {}
    for dom in DOMAINS:
        deltas = []
        for it in suite_held[dom]:
            lgr = model(torch.tensor([it["ids_rule"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1]
            lgc = model(torch.tensor([it["ids_ctrl"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1]
            deltas.append(float(_log_odds(lgr, it["pos"], it["neg"]).item() - _log_odds(lgc, it["pos"], it["neg"]).item()))
        dom_nats[dom] = {"mean": float(np.mean(deltas)), "ci95": boot_ci(deltas)}
    kls = []
    for it, lg_ref in zip(math_test, base_math_logits):
        lg = model(torch.tensor([it["ids"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
        p = F.softmax(lg_ref.float(), dim=-1)
        kl = float(F.kl_div(F.log_softmax(lg, dim=-1), p, reduction="sum").item())
        kls.append(kl)
    return {
        "mean_5dom_nats": float(np.mean([abs(dom_nats[d]["mean"]) for d in DOMAINS])),
        "per_domain_nats": dom_nats,
        "math_kl_vs_think": float(np.mean(kls)),
    }


def _transplant_heads(m_dst, m_src, head_list: Sequence[Tuple[int, int]], parts: Tuple[str, ...], dims: Dict[str, int]):
    """Copy specified head slices (Q/K/V/O) from m_src into m_dst in-place, returning backup list to restore."""
    hd = dims["head_dim"]
    gs = dims["n_heads"] // dims["n_kv"]
    backups = []
    seen_kv = set()
    with torch.no_grad():
        for L, h in head_list:
            sa_d, sa_s = _layers(m_dst)[L].self_attn, _layers(m_src)[L].self_attn
            a, b = h * hd, (h + 1) * hd
            kvh = h // gs
            ka, kb = kvh * hd, (kvh + 1) * hd
            if "Q" in parts:
                backups.append((sa_d.q_proj.weight, (slice(a, b), slice(None)), sa_d.q_proj.weight[a:b].clone()))
                sa_d.q_proj.weight[a:b].copy_(sa_s.q_proj.weight[a:b].to(sa_d.q_proj.weight.device))
            if "O" in parts:
                backups.append((sa_d.o_proj.weight, (slice(None), slice(a, b)), sa_d.o_proj.weight[:, a:b].clone()))
                sa_d.o_proj.weight[:, a:b].copy_(sa_s.o_proj.weight[:, a:b].to(sa_d.o_proj.weight.device))
            if (L, kvh) not in seen_kv:
                seen_kv.add((L, kvh))
                if "K" in parts:
                    backups.append((sa_d.k_proj.weight, (slice(ka, kb), slice(None)), sa_d.k_proj.weight[ka:kb].clone()))
                    sa_d.k_proj.weight[ka:kb].copy_(sa_s.k_proj.weight[ka:kb].to(sa_d.k_proj.weight.device))
                if "V" in parts:
                    backups.append((sa_d.v_proj.weight, (slice(ka, kb), slice(None)), sa_d.v_proj.weight[ka:kb].clone()))
                    sa_d.v_proj.weight[ka:kb].copy_(sa_s.v_proj.weight[ka:kb].to(sa_d.v_proj.weight.device))
    return backups


def _restore_backups(backups):
    with torch.no_grad():
        for param, idx, old in reversed(backups):
            param[idx].copy_(old)


def _transplant_layers(m_dst, m_src, layer_indices: Sequence[int]):
    backups = []
    with torch.no_grad():
        for L in layer_indices:
            for (n_d, p_d), (_n_s, p_s) in zip(_layers(m_dst)[L].named_parameters(), _layers(m_src)[L].named_parameters()):
                backups.append((p_d, slice(None), p_d.clone()))
                p_d.copy_(p_s.to(p_d.device))
    return backups


def run_weight_diff(args):
    clock = Clock(60.0)
    sel_data = json.load(open(args.sel_json))
    ref_m = args.think_model
    tok = AutoTokenizer.from_pretrained(MODELS[ref_m], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    log(f"[weight_diff] Loading think={args.think_model} on GPU, inst={args.inst_model} & base={args.base_model} on CPU...")
    m_think = AutoModelForCausalLM.from_pretrained(MODELS[args.think_model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    m_think.eval()
    dims = _model_dims(m_think)
    m_inst = AutoModelForCausalLM.from_pretrained(MODELS[args.inst_model], torch_dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager")
    m_base = AutoModelForCausalLM.from_pretrained(MODELS[args.base_model], torch_dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager") if args.base_model else None

    head_sets = {
        k: [tuple(x) for x in sel_data["heads"][k]]
        for k in ("selective_ratio_32", "selective_32", "general_32", "importance_matched_32")
    }

    def _summarize_drift(dr: Dict[str, np.ndarray]) -> Dict[str, Any]:
        out_d: Dict[str, Any] = {
            "global": {k: float(dr[k].mean()) for k in ("dQ", "dK", "dV", "dO", "dMLP")},
            "by_layer_mlp": [float(x) for x in dr["dMLP"]],
            "by_layer_attn_mean": [float(0.25 * (dr["dQ"][L].mean() + dr["dK"][L].mean() + dr["dV"][L].mean() + dr["dO"][L].mean())) for L in range(dims["n_layers"])],
            "sets": {},
        }
        for sname, hlist in head_sets.items():
            out_d["sets"][sname] = {
                k: float(np.mean([dr[k][L, h] for L, h in hlist]))
                for k in ("dQ", "dK", "dV", "dO")
            }
            out_d["sets"][sname]["mean_QKVO"] = float(np.mean([out_d["sets"][sname][k] for k in ("dQ", "dK", "dV", "dO")]))
        return out_d

    dr_it = _head_weight_drift(m_inst, m_think, dims)
    res_drift = {"inst_to_think": _summarize_drift(dr_it)}
    if m_base is not None:
        dr_bi = _head_weight_drift(m_base, m_inst, dims)
        dr_bt = _head_weight_drift(m_base, m_think, dims)
        res_drift["base_to_inst"] = _summarize_drift(dr_bi)
        res_drift["base_to_think"] = _summarize_drift(dr_bt)
        del m_base
        gc.collect()

    log(f"[weight_diff] Drift computed (elapsed={clock.used_min():.1f}m). Running causal Instruct -> Think weight transplant...")
    n_eval = 8 if args.smoke else args.n_eval
    suite_fit = build_five_domain_suite(tok, ref_m, n=96, seed=0)
    suite_cand = build_five_domain_suite(tok, ref_m, n=max(96, n_eval * 2), seed=999)
    suite_held = {}
    for dom in DOMAINS:
        fit_p = {it["prompt_rule"] for it in suite_fit[dom]}
        suite_held[dom] = [it for it in suite_cand[dom] if it["prompt_rule"] not in fit_p][:n_eval]
    _, math_test, _, _ = _build_baseline_splits(tok, ref_m, n_fit=n_eval, n_test=n_eval)
    base_math_logits = [_capture_z_and_logits(m_think, it["ids"], dims)[1] for it in math_test]

    transplants: Dict[str, Any] = {}
    transplants["think_baseline"] = _eval_5dom_and_math_kl(m_think, suite_held, math_test, base_math_logits, dims)

    # Also measure full Instruct baseline by moving m_inst? No, swap all layers temporarily? Better: just swap subsets!
    configs = [
        ("sel32_QKVO", head_sets["selective_ratio_32"], ("Q", "K", "V", "O")),
        ("sel32_QK_only", head_sets["selective_ratio_32"], ("Q", "K")),
        ("sel32_VO_only", head_sets["selective_ratio_32"], ("V", "O")),
        ("sel_resid32_QKVO", head_sets["selective_32"], ("Q", "K", "V", "O")),
        ("imp_matched32_QKVO", head_sets["importance_matched_32"], ("Q", "K", "V", "O")),
        ("general32_QKVO", head_sets["general_32"], ("Q", "K", "V", "O")),
    ]
    for cname, hlist, parts in configs:
        bk = _transplant_heads(m_think, m_inst, hlist, parts, dims)
        transplants[cname] = _eval_5dom_and_math_kl(m_think, suite_held, math_test, base_math_logits, dims)
        _restore_backups(bk)
        log(f"  transplant {cname:20s}: mean_5dom={transplants[cname]['mean_5dom_nats']:.2f}n | math_kl={transplants[cname]['math_kl_vs_think']:.4f}")

    # Also test mid-layer block vs late-layer block vs mid+sel32!
    mid_L = dims["mid_layer"]
    for cname, l_idx in [
        ("early_layers_0_mid", list(range(0, mid_L))),
        ("late_layers_mid_end", list(range(mid_L, dims["n_layers"]))),
        ("mid_band_pm3", list(range(max(0, mid_L - 3), min(dims["n_layers"], mid_L + 3)))),
    ]:
        bk = _transplant_layers(m_think, m_inst, l_idx)
        transplants[cname] = _eval_5dom_and_math_kl(m_think, suite_held, math_test, base_math_logits, dims)
        _restore_backups(bk)
        log(f"  transplant {cname:20s}: mean_5dom={transplants[cname]['mean_5dom_nats']:.2f}n | math_kl={transplants[cname]['math_kl_vs_think']:.4f}")

    # Combined: mid_band_pm3 + sel32_QKVO
    bk1 = _transplant_layers(m_think, m_inst, list(range(max(0, mid_L - 3), min(dims["n_layers"], mid_L + 3))))
    bk2 = _transplant_heads(m_think, m_inst, head_sets["selective_ratio_32"], ("Q", "K", "V", "O"), dims)
    transplants["mid_band_plus_sel32"] = _eval_5dom_and_math_kl(m_think, suite_held, math_test, base_math_logits, dims)
    _restore_backups(bk2)
    _restore_backups(bk1)
    log(f"  transplant {'mid_band_plus_sel32':20s}: mean_5dom={transplants['mid_band_plus_sel32']['mean_5dom_nats']:.2f}n | math_kl={transplants['mid_band_plus_sel32']['math_kl_vs_think']:.4f}")

    out_path = Path(args.out) / f"{args.think_model}_weight_diff_transplant{'_smoke' if args.smoke else ''}{args.tag}.json"
    dump({"git_hash": get_git_hash(), "think_model": args.think_model, "inst_model": args.inst_model, "base_model": args.base_model, "dims": dims, "drift": res_drift, "transplants": transplants}, str(out_path))
    log(f"[weight_diff] Saved -> {out_path} (elapsed={clock.used_min():.1f}m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["anatomy", "weight_diff"], required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--sel-json", required=True)
    ap.add_argument("--think-model", default="")
    ap.add_argument("--inst-model", default="")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/branch1_anatomy")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.part == "anatomy":
        run_anatomy(args)
    else:
        run_weight_diff(args)


if __name__ == "__main__":
    main()
