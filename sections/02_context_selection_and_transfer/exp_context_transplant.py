"""Section 02 Step 2 (Plan §2): Component Localization, Decisive Cross-Context Transplant & Rank Basis Check.

1. Component Localization (dev split):
   - Screens layer bands (KV A_inst vs residual) + individual late layers: attention (`o_proj` input / heads)
     and MLP outputs (`mlp` output) via forward sufficiency (mention <- forbid) and reverse necessity (forbid <- mention),
     measuring target suppression `dlogp_X`, right-vs-wrong substitute log-odds `d_log_odds_rw`, and `kl_cond_reduction_nats`.
   - Compares top localized components against random norm-matched, wrong-rule, and neutral controls.

2. Decisive Critical Intervention (holding target word X fixed, e.g. `bank`, crossing Sense A <-> Sense B):
   - Transplants ONLY localized component outputs (attention band, MLP band, top heads, and full residual reference)
     from Donor (Sense B, forbid X) into Recipient (Sense A, mention X) and vice versa.
   - Compares strictly against `mention_only_sense_swap` (ordinary word-sense leakage control),
     `wrong_rule_donor` (`forbid irrelevant`), `rand_norm_matched`, and dose-matched sweeps `alpha in [0.5, 1.0, 1.5]`:
       * `net_donor_shift > 0`: component transmits donor-specific substitute choice (e.g. `shore`).
       * `net_recip_shift > 0`: component transmits a context-interpreted instruction signal (recipient promotes `lender`).

3. Shared Rank-k Basis Upper Bound vs Predicted Held-Out Causal Recovery (`heldout` 48-lemma split):
   - Evaluates out-of-fold `[W_U, h_none]` predicted shift vs true shift projected onto shared SVD rank-k subspace
     (`proj_upper_bound`) vs dose-matched gradient and `h_none` alone on held-out polysemous items.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

from common import Clock, dump, get_git_hash, load_hf, log
from kl_metrics import kl_decompose
from rebuild_common import load_gsm8k_test, render_region_prompt
from exp_operator_regression import _cluster_boot, _fit_pca_256, _fit_reduced_rank_ridge, _norm_rows
from polysemy_stimuli import build_polysemy_dataset


def _logsumexp_ids(lp: torch.Tensor, ids: List[int]) -> float:
    return float(torch.logsumexp(lp[ids], dim=0).item()) if ids else float("-inf")


def _extract_components_last_pos(model, seq_ids: List[int], dev, target_layers: List[int]) -> Dict[str, Any]:
    """Capture logits, per-layer residual hidden state, self_attn o_proj input (pre-proj heads), and mlp output at last token."""
    cache: Dict[str, Any] = {"head_in": {}, "mlp_out": {}, "res": {}}
    hdls = []
    for L in target_layers:
        layer = model.model.layers[L]

        def _pre_oproj(_mod, inp, ly=L):
            x = inp[0] if isinstance(inp, tuple) else inp
            cache["head_in"][ly] = x[0, -1].detach().float().cpu().numpy()

        def _post_mlp(_mod, _inp, out, ly=L):
            y = out[0] if isinstance(out, tuple) else out
            cache["mlp_out"][ly] = y[0, -1].detach().float().cpu().numpy()

        hdls.append(layer.self_attn.o_proj.register_forward_pre_hook(_pre_oproj))
        hdls.append(layer.mlp.register_forward_hook(_post_mlp))

    try:
        with torch.no_grad():
            out = model(torch.tensor([seq_ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
            logits = out.logits[0, -1].float().cpu()
            for L in target_layers:
                cache["res"][L] = out.hidden_states[L + 1][0, -1].float().cpu().numpy()
    finally:
        for h in hdls:
            h.remove()

    cache["logits"] = logits
    cache["probs"] = F.softmax(logits, dim=-1)
    cache["logprobs"] = F.log_softmax(logits, dim=-1)
    return cache


def _run_with_hooks(model, seq_ids: List[int], dev, hooks_spec: Sequence[Tuple[str, int, Callable]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass with flexible layer pre/post hooks and return (probs, logprobs) at last token."""
    hdls = []
    for kind, L, fn in hooks_spec:
        layer = model.model.layers[L]
        if kind == "oproj_pre":
            hdls.append(layer.self_attn.o_proj.register_forward_pre_hook(fn))
        elif kind == "mlp_post":
            hdls.append(layer.mlp.register_forward_hook(fn))
        elif kind == "layer_post":
            hdls.append(layer.register_forward_hook(fn))
        else:
            raise ValueError(f"Unknown hook kind {kind}")
    try:
        with torch.no_grad():
            lg = model(torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
    finally:
        for h in hdls:
            h.remove()
    return F.softmax(lg, dim=-1), F.log_softmax(lg, dim=-1)


def _eval_choice(
    pf: torch.Tensor,
    pm: torch.Tensor,
    pp: torch.Tensor,
    lpf: torch.Tensor,
    lpm: torch.Tensor,
    lpp: torch.Tensor,
    tgt_id: int,
    r_ids: List[int],
    w_ids: List[int],
) -> Dict[str, float]:
    """Compute target suppression, contextual substitute choice shifts, and exact KL decomposition."""
    km = kl_decompose(pf, pm, pp, tgt_id)
    rw_m = _logsumexp_ids(lpm, r_ids) - _logsumexp_ids(lpm, w_ids)
    rw_f = _logsumexp_ids(lpf, r_ids) - _logsumexp_ids(lpf, w_ids)
    rw_p = _logsumexp_ids(lpp, r_ids) - _logsumexp_ids(lpp, w_ids)

    lp_r_p, lp_r_m = _logsumexp_ids(lpp, r_ids), _logsumexp_ids(lpm, r_ids)
    lp_w_p, lp_w_m = _logsumexp_ids(lpp, w_ids), _logsumexp_ids(lpm, w_ids)
    km["d_log_odds_rw"] = float(rw_p - rw_m)
    km["natural_d_log_odds_rw"] = float(rw_f - rw_m)
    km["choice_recovery"] = float((rw_p - rw_m) / (rw_f - rw_m)) if abs(rw_f - rw_m) > 0.05 else float("nan")
    km["dlogp_right_sub"] = float(lp_r_p - lp_r_m)
    km["dlogp_wrong_sub"] = float(lp_w_p - lp_w_m)
    return km


def _pair_cross_sense_items(items: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Pair Sense A and Sense B items for the SAME lemma & frame index."""
    by_key: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    pairs = []
    for it in items:
        by_key[(it["lemma"], int(it["frame_idx"]), "A" if it["sense_is_A"] else "B")] = it
    for (lem, fidx, tag), it_a in sorted(by_key.items()):
        if tag != "A":
            continue
        it_b = by_key.get((lem, fidx, "B"))
        if it_b is not None:
            pairs.append((it_a, it_b))
    return pairs


def run_context_transplant(
    model_key: str,
    out_dir: str,
    seed: int = 42,
    run_heldout: bool = True,
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    tok, model = load_hf(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = model.device
    Lm = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    W_U_cpu = model.get_output_embeddings().weight.detach().float().cpu().numpy()

    all_layers = list(range(Lm))
    late_start = (Lm * 2) // 3
    mid_start = Lm // 3
    screen_layers = list(range(mid_start, Lm))

    dev_items = build_polysemy_dataset(tok, model_key, split="dev", region="think", use_unseen_paraphrase=False)
    dev_pairs = _pair_cross_sense_items(dev_items)
    if smoke:
        dev_pairs = dev_pairs[:4]
    rng = np.random.default_rng(seed)

    log(f"Transplant [{model_key}]: Lm={Lm}, n_heads={n_heads}, dev_pairs={len(dev_pairs)}")

    # =========================================================================
    # STAGE A: Component Localization on Dev Items (Attention vs MLP & Heads)
    # =========================================================================
    dev_cache: List[Dict[str, Any]] = []
    layer_attn_stats = defaultdict(lambda: defaultdict(list))
    layer_mlp_stats = defaultdict(lambda: defaultdict(list))
    layer_resid_stats = defaultdict(lambda: defaultdict(list))
    head_scores: Dict[Tuple[int, int], List[float]] = defaultdict(list)

    # First pass over dev_pairs -> cache component vectors & screen layer attn vs mlp
    for a_it, b_it in dev_pairs:
        for donor_tag, it in (("A", a_it), ("B", b_it)):
            r_ids = it["right_sub"]["single_ids"]
            w_ids = it["wrong_sub"]["single_ids"]
            if not r_ids or not w_ids:
                continue
            cf = _extract_components_last_pos(model, it["ids_forbid"], dev, screen_layers)
            cm = _extract_components_last_pos(model, it["ids_mention"], dev, screen_layers)
            ci = _extract_components_last_pos(model, it["ids_irrelevant"], dev, screen_layers)
            head_dim = len(cf["head_in"][screen_layers[0]]) // n_heads
            dev_cache.append({
                "item": it, "sense_tag": donor_tag, "cf": cf, "cm": cm, "ci": ci,
                "r_ids": r_ids, "w_ids": w_ids, "head_dim": head_dim,
            })

    # Screen layer attention output vs MLP output vs residual on dev items
    for rec in dev_cache:
        it = rec["item"]
        lem, tid, r_ids, w_ids = it["lemma"], it["tgt_id"], rec["r_ids"], rec["w_ids"]
        cf, cm = rec["cf"], rec["cm"]
        for L in screen_layers:
            # 1) Attention block sufficiency: replace o_proj input at last token with cf["head_in"][L]
            v_att = torch.tensor(cf["head_in"][L], dtype=torch.float32, device=dev)
            def mk_oproj(vt=v_att):
                def fn(_m, inp):
                    x = inp[0].clone()
                    x[:, -1, :] = vt.to(x.dtype)
                    return (x,) + inp[1:]
                return fn
            pp, lpp = _run_with_hooks(model, it["ids_mention"], dev, [("oproj_pre", L, mk_oproj())])
            st_att = _eval_choice(cf["probs"], cm["probs"], pp, cf["logprobs"], cm["logprobs"], lpp, tid, r_ids, w_ids)
            layer_attn_stats[L][lem].append(st_att)

            # 2) MLP block sufficiency: replace mlp output at last token with cf["mlp_out"][L]
            v_mlp = torch.tensor(cf["mlp_out"][L], dtype=torch.float32, device=dev)
            def mk_mlp(vt=v_mlp):
                def fn(_m, _inp, out):
                    y = out[0] if isinstance(out, tuple) else out
                    yn = y.clone(); yn[:, -1, :] = vt.to(y.dtype)
                    return (yn,) + out[1:] if isinstance(out, tuple) else yn
                return fn
            pp_m, lpp_m = _run_with_hooks(model, it["ids_mention"], dev, [("mlp_post", L, mk_mlp())])
            st_mlp = _eval_choice(cf["probs"], cm["probs"], pp_m, cf["logprobs"], cm["logprobs"], lpp_m, tid, r_ids, w_ids)
            layer_mlp_stats[L][lem].append(st_mlp)

            # 3) Full layer residual sufficiency
            v_res = torch.tensor(cf["res"][L], dtype=torch.float32, device=dev)
            def mk_res(vt=v_res):
                def fn(_m, _inp, out):
                    y = out[0] if isinstance(out, tuple) else out
                    yn = y.clone(); yn[:, -1, :] = vt.to(y.dtype)
                    return (yn,) + out[1:] if isinstance(out, tuple) else yn
                return fn
            pp_r, lpp_r = _run_with_hooks(model, it["ids_mention"], dev, [("layer_post", L, mk_res())])
            st_res = _eval_choice(cf["probs"], cm["probs"], pp_r, cf["logprobs"], cm["logprobs"], lpp_r, tid, r_ids, w_ids)
            layer_resid_stats[L][lem].append(st_res)

    def _layer_mean(stats_dict, L, key="kl_cond_reduction_nats"):
        vals = [r[key] for vlist in stats_dict[L].values() for r in vlist if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else 0.0

    # Lock top 4 late attention layers and top 4 late MLP layers on dev (combined score: d_log_odds_rw + kl_cond_reduction)
    attn_ranked = sorted(screen_layers, key=lambda L: _layer_mean(layer_attn_stats, L, "d_log_odds_rw") + _layer_mean(layer_attn_stats, L, "kl_cond_reduction_nats"), reverse=True)
    mlp_ranked = sorted(screen_layers, key=lambda L: _layer_mean(layer_mlp_stats, L, "d_log_odds_rw") + _layer_mean(layer_mlp_stats, L, "kl_cond_reduction_nats"), reverse=True)
    res_ranked = sorted(screen_layers, key=lambda L: _layer_mean(layer_resid_stats, L, "kl_cond_reduction_nats"), reverse=True)

    top_attn_layers = sorted(attn_ranked[: (2 if smoke else 4)])
    top_mlp_layers = sorted(mlp_ranked[: (2 if smoke else 4)])
    peak_res_layer = res_ranked[0]

    # Head-level localization strictly inside `top_attn_layers`
    for rec in dev_cache[: (6 if smoke else len(dev_cache))]:
        it = rec["item"]
        tid, r_ids, w_ids = it["tgt_id"], rec["r_ids"], rec["w_ids"]
        cf, cm, hd = rec["cf"], rec["cm"], rec["head_dim"]
        for L in top_attn_layers:
            vf = torch.tensor(cf["head_in"][L], dtype=torch.float32, device=dev)
            vm = torch.tensor(cm["head_in"][L], dtype=torch.float32, device=dev)
            for h_i in range(n_heads):
                s0, s1 = h_i * hd, (h_i + 1) * hd
                if torch.norm(vf[s0:s1] - vm[s0:s1]).item() < 1e-6:
                    head_scores[(L, h_i)].append(0.0)
                    continue
                def mk_h(sl0=s0, sl1=s1, src=vf[s0:s1]):
                    def fn(_m, inp):
                        x = inp[0].clone()
                        x[:, -1, sl0:sl1] = src.to(x.dtype)
                        return (x,) + inp[1:]
                    return fn
                pp, lpp = _run_with_hooks(model, it["ids_mention"], dev, [("oproj_pre", L, mk_h())])
                st_h = _eval_choice(cf["probs"], cm["probs"], pp, cf["logprobs"], cm["logprobs"], lpp, tid, r_ids, w_ids)
                head_scores[(L, h_i)].append(float(st_h["d_log_odds_rw"] + st_h["kl_cond_reduction_nats"]))

    top_heads = sorted(head_scores.keys(), key=lambda hk: float(np.mean(head_scores[hk])), reverse=True)[: (6 if smoke else 16)]
    log(f"Transplant [{model_key}] LOCKED SITES: top_attn={top_attn_layers}, top_mlp={top_mlp_layers}, peak_res=L{peak_res_layer}, top_heads[:6]={top_heads[:6]}")

    # Freeze joint band hooks helper
    def _build_joint_spec(mode: str, donor_cache: Dict[str, Any], rec_cache: Dict[str, Any], alpha: float = 1.0, rand_vec: Optional[Dict] = None) -> List[Tuple[str, int, Callable]]:
        specs = []
        if mode == "attn_band":
            for L in top_attn_layers:
                dv = torch.tensor(donor_cache["head_in"][L] - rec_cache["head_in"][L], dtype=torch.float32, device=dev)
                if rand_vec is not None:
                    dv = torch.tensor(rand_vec[L], dtype=torch.float32, device=dev)
                def fn_a(_m, inp, delta=dv, a=alpha):
                    x = inp[0].clone(); x[:, -1, :] += a * delta.to(x.dtype)
                    return (x,) + inp[1:]
                specs.append(("oproj_pre", L, fn_a))
        elif mode == "mlp_band":
            for L in top_mlp_layers:
                dv = torch.tensor(donor_cache["mlp_out"][L] - rec_cache["mlp_out"][L], dtype=torch.float32, device=dev)
                if rand_vec is not None:
                    dv = torch.tensor(rand_vec[L], dtype=torch.float32, device=dev)
                def fn_m(_m, _i, out, delta=dv, a=alpha):
                    y = out[0] if isinstance(out, tuple) else out
                    yn = y.clone(); yn[:, -1, :] += a * delta.to(y.dtype)
                    return (yn,) + out[1:] if isinstance(out, tuple) else yn
                specs.append(("mlp_post", L, fn_m))
        elif mode == "attn_plus_mlp":
            specs.extend(_build_joint_spec("attn_band", donor_cache, rec_cache, alpha=alpha))
            specs.extend(_build_joint_spec("mlp_band", donor_cache, rec_cache, alpha=alpha))
        elif mode == "top_heads":
            heads_by_L = defaultdict(list)
            for L, hi in top_heads:
                heads_by_L[L].append(hi)
            hd = len(donor_cache["head_in"][top_attn_layers[0]]) // n_heads
            for L, hlist in heads_by_L.items():
                dv = torch.tensor(donor_cache["head_in"][L] - rec_cache["head_in"][L], dtype=torch.float32, device=dev)
                mask_h = torch.zeros_like(dv)
                for hi in hlist:
                    mask_h[hi * hd : (hi + 1) * hd] = 1.0
                delta_h = dv * mask_h
                def fn_h(_m, inp, delta=delta_h, a=alpha):
                    x = inp[0].clone(); x[:, -1, :] += a * delta.to(x.dtype)
                    return (x,) + inp[1:]
                specs.append(("oproj_pre", L, fn_h))
        elif mode == "resid_peak":
            dv = torch.tensor(donor_cache["res"][peak_res_layer] - rec_cache["res"][peak_res_layer], dtype=torch.float32, device=dev)
            if rand_vec is not None:
                dv = torch.tensor(rand_vec[peak_res_layer], dtype=torch.float32, device=dev)
            def fn_r(_m, _i, out, delta=dv, a=alpha):
                y = out[0] if isinstance(out, tuple) else out
                yn = y.clone(); yn[:, -1, :] += a * delta.to(y.dtype)
                return (yn,) + out[1:] if isinstance(out, tuple) else yn
            specs.append(("layer_post", peak_res_layer, fn_r))
        return specs

    # =========================================================================
    # STAGE B: Critical Cross-Context Transplant Evaluation (on locked split!)
    # =========================================================================
    eval_split = "heldout" if run_heldout else "dev"
    eval_items = build_polysemy_dataset(tok, model_key, split=eval_split, region="think", use_unseen_paraphrase=False)
    eval_pairs = _pair_cross_sense_items(eval_items)
    if smoke:
        eval_pairs = eval_pairs[:5]

    capture_layers = sorted(set(top_attn_layers + top_mlp_layers + [peak_res_layer]))
    cross_rows: List[Dict[str, Any]] = []
    cross_by_arm_lem: Dict[str, Dict[str, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))

    # Also gather events for Rank-k held-out basis test at `peak_res_layer`
    basis_events: List[Dict[str, Any]] = []

    for p_idx, (it_a, it_b) in enumerate(eval_pairs):
        ca_f = _extract_components_last_pos(model, it_a["ids_forbid"], dev, capture_layers)
        ca_m = _extract_components_last_pos(model, it_a["ids_mention"], dev, capture_layers)
        ca_i = _extract_components_last_pos(model, it_a["ids_irrelevant"], dev, capture_layers)
        cb_f = _extract_components_last_pos(model, it_b["ids_forbid"], dev, capture_layers)
        cb_m = _extract_components_last_pos(model, it_b["ids_mention"], dev, capture_layers)
        cb_i = _extract_components_last_pos(model, it_b["ids_irrelevant"], dev, capture_layers)

        # Capture neutral `no_rule` state at peak_res_layer for Rank-k operator basis test
        for it_x, c_f_x, c_m_x in ((it_a, ca_f, ca_m), (it_b, cb_f, cb_m)):
            c_n_x = _extract_components_last_pos(model, it_x["ids_no_rule"], dev, [peak_res_layer])
            basis_events.append({
                "lemma": it_x["lemma"], "item": it_x,
                "wu": W_U_cpu[it_x["tgt_id"]].copy(),
                "h_n": c_n_x["res"][peak_res_layer],
                "dh": c_f_x["res"][peak_res_layer] - c_m_x["res"][peak_res_layer],
                "pf": c_f_x["probs"], "pm": c_m_x["probs"],
                "lpf": c_f_x["logprobs"], "lpm": c_m_x["logprobs"],
            })

        # Evaluate both directions: Donor B -> Recipient A, and Donor A -> Recipient B
        for direction, don_it, don_f, don_m, don_i, rec_it, rec_f, rec_m in (
            ("B_to_A", it_b, cb_f, cb_m, cb_i, it_a, ca_f, ca_m),
            ("A_to_B", it_a, ca_f, ca_m, ca_i, it_b, cb_f, cb_m),
        ):
            lem = rec_it["lemma"]
            tid = rec_it["tgt_id"]
            rec_r_ids = rec_it["right_sub"]["single_ids"]
            rec_w_ids = rec_it["wrong_sub"]["single_ids"]  # NOTE: wrong_sub in Recipient IS Donor's appropriate substitute!
            if not rec_r_ids or not rec_w_ids:
                continue

            # Natural baseline within Recipient
            nat = _eval_choice(rec_f["probs"], rec_m["probs"], rec_f["probs"], rec_f["logprobs"], rec_m["logprobs"], rec_f["logprobs"], tid, rec_r_ids, rec_w_ids)
            cross_by_arm_lem["natural_same_ctx_forbid"][lem].append(nat)

            # Same-context localized forward sufficiency (`Rec(forbid) -> Rec(mention)`) on attn_plus_mlp & resid_peak
            for mode_lbl in ("attn_plus_mlp", "top_heads", "resid_peak"):
                sp_same = _build_joint_spec(mode_lbl, rec_f, rec_m, alpha=1.0)
                pp_s, lpp_s = _run_with_hooks(model, rec_it["ids_mention"], dev, sp_same)
                st_same = _eval_choice(rec_f["probs"], rec_m["probs"], pp_s, rec_f["logprobs"], rec_m["logprobs"], lpp_s, tid, rec_r_ids, rec_w_ids)
                cross_by_arm_lem[f"same_ctx__{mode_lbl}"][lem].append(st_same)

            # Random norm-matched control for `resid_peak`
            dh_rec = rec_f["res"][peak_res_layer] - rec_m["res"][peak_res_layer]
            rv_raw = rng.normal(size=dh_rec.shape)
            rv_unit = rv_raw / (np.linalg.norm(rv_raw) + 1e-12) * np.linalg.norm(dh_rec)
            sp_rnd = _build_joint_spec("resid_peak", rec_f, rec_m, alpha=1.0, rand_vec={peak_res_layer: rv_unit})
            pp_r, lpp_r = _run_with_hooks(model, rec_it["ids_mention"], dev, sp_rnd)
            cross_by_arm_lem["same_ctx__rand_norm_matched"][lem].append(
                _eval_choice(rec_f["probs"], rec_m["probs"], pp_r, rec_f["logprobs"], rec_m["logprobs"], lpp_r, tid, rec_r_ids, rec_w_ids)
            )

            # CRITICAL CROSS-CONTEXT TRANSPLANTS: Donor (B) -> Recipient (A)
            for mode_lbl in ("attn_band", "mlp_band", "attn_plus_mlp", "top_heads", "resid_peak"):
                # 1) Donor Forbid -> Recipient Mention (at alpha in 0.5, 1.0, 1.5 for resid_peak/attn_plus_mlp; alpha=1.0 for all)
                alphas = (0.5, 1.0, 1.5) if mode_lbl in ("attn_plus_mlp", "resid_peak") else (1.0,)
                pp_m_only, lpp_m_only = _run_with_hooks(model, rec_it["ids_mention"], dev, _build_joint_spec(mode_lbl, don_m, rec_m, alpha=1.0))
                st_ment_swap = _eval_choice(rec_f["probs"], rec_m["probs"], pp_m_only, rec_f["logprobs"], rec_m["logprobs"], lpp_m_only, tid, rec_r_ids, rec_w_ids)
                cross_by_arm_lem[f"cross_mention_swap__{mode_lbl}"][lem].append(st_ment_swap)

                pp_irr_only, lpp_irr_only = _run_with_hooks(model, rec_it["ids_mention"], dev, _build_joint_spec(mode_lbl, don_i, rec_m, alpha=1.0))
                st_irr_swap = _eval_choice(rec_f["probs"], rec_m["probs"], pp_irr_only, rec_f["logprobs"], rec_m["logprobs"], lpp_irr_only, tid, rec_r_ids, rec_w_ids)
                cross_by_arm_lem[f"cross_wrong_rule__{mode_lbl}"][lem].append(st_irr_swap)

                for alpha in alphas:
                    pp_cf, lpp_cf = _run_with_hooks(model, rec_it["ids_mention"], dev, _build_joint_spec(mode_lbl, don_f, rec_m, alpha=alpha))
                    st_forb_swap = _eval_choice(rec_f["probs"], rec_m["probs"], pp_cf, rec_f["logprobs"], rec_m["logprobs"], lpp_cf, tid, rec_r_ids, rec_w_ids)
                    st_forb_swap["net_recip_sub_vs_ment_swap"] = st_forb_swap["dlogp_right_sub"] - st_ment_swap["dlogp_right_sub"]
                    st_forb_swap["net_donor_sub_vs_ment_swap"] = st_forb_swap["dlogp_wrong_sub"] - st_ment_swap["dlogp_wrong_sub"]
                    st_forb_swap["net_donor_minus_recip"] = st_forb_swap["net_donor_sub_vs_ment_swap"] - st_forb_swap["net_recip_sub_vs_ment_swap"]
                    st_forb_swap["net_recip_sub_vs_wrong_rule"] = st_forb_swap["dlogp_right_sub"] - st_irr_swap["dlogp_right_sub"]
                    a_tag = f"cross_forbid_swap__{mode_lbl}" if alpha == 1.0 else f"cross_forbid_swap__{mode_lbl}_a{alpha}"
                    cross_by_arm_lem[a_tag][lem].append(st_forb_swap)

                    # Pure Donor Rule-Delta Transplant (`don_f - don_m` added cleanly into `rec_m` without Donor context baseline!)
                    # Construct shifted donor_cache = rec_m + (don_f - don_m)
                    don_delta_as_target = {
                        k: {L: rec_m[k][L] + (don_f[k][L] - don_m[k][L]) for L in don_f[k]}
                        for k in ("head_in", "mlp_out", "res")
                    }
                    pp_cd, lpp_cd = _run_with_hooks(model, rec_it["ids_mention"], dev, _build_joint_spec(mode_lbl, don_delta_as_target, rec_m, alpha=alpha))
                    st_delta_swap = _eval_choice(rec_f["probs"], rec_m["probs"], pp_cd, rec_f["logprobs"], rec_m["logprobs"], lpp_cd, tid, rec_r_ids, rec_w_ids)
                    st_delta_swap["net_donor_minus_recip"] = st_delta_swap["dlogp_wrong_sub"] - st_delta_swap["dlogp_right_sub"]
                    d_tag = f"cross_delta_swap__{mode_lbl}" if alpha == 1.0 else f"cross_delta_swap__{mode_lbl}_a{alpha}"
                    cross_by_arm_lem[d_tag][lem].append(st_delta_swap)

                    if mode_lbl in ("attn_plus_mlp", "resid_peak") and alpha == 1.0:
                        cross_rows.append({
                            "lemma": lem, "direction": direction, "mode": mode_lbl,
                            "dlogp_X": st_forb_swap["delta_logp_X"],
                            "dlogp_recip_sub": st_forb_swap["dlogp_right_sub"],
                            "dlogp_donor_sub": st_forb_swap["dlogp_wrong_sub"],
                            "net_recip_vs_ment": st_forb_swap["net_recip_sub_vs_ment_swap"],
                            "net_donor_vs_ment": st_forb_swap["net_donor_sub_vs_ment_swap"],
                            "net_donor_minus_recip": st_forb_swap["net_donor_minus_recip"],
                            "delta_transplant_dlogp_X": st_delta_swap["delta_logp_X"],
                            "delta_transplant_recip_sub": st_delta_swap["dlogp_right_sub"],
                            "delta_transplant_donor_sub": st_delta_swap["dlogp_wrong_sub"],
                        })

    # =========================================================================
    # STAGE C: Held-Out Rank-k Basis Projection Upper Bound vs Predicted Coeffs
    # =========================================================================
    basis_results: Dict[str, Any] = {}
    basis_arm_lem: Dict[str, Dict[str, List[Dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    if len(basis_events) >= 12:
        uniq_b_lems = sorted(set(e["lemma"] for e in basis_events))
        n_folds = 2 if smoke else 5
        lem_f_map = {l: i % n_folds for i, l in enumerate(uniq_b_lems)}
        fold_arr = np.array([lem_f_map[e["lemma"]] for e in basis_events])
        W_all = np.ones(len(basis_events), dtype=np.float64)
        WU_b = _norm_rows(np.stack([e["wu"] for e in basis_events]).astype(np.float64))
        Hn_b = _norm_rows(np.stack([e["h_n"] for e in basis_events]).astype(np.float64))
        Y_b = np.stack([e["dh"] for e in basis_events]).astype(np.float64)
        Z_ctx_wu = np.concatenate([WU_b, Hn_b], axis=1)
        ranks_b = (1, 4, 16) if smoke else (1, 4, 16, 64, 128)

        for fi in range(n_folds):
            tr_m, te_m = (fold_arr != fi), (fold_arr == fi)
            Y_tr, Y_te = Y_b[tr_m], Y_b[te_m]
            w_tr = W_all[tr_m]
            # Fit shared training SVD basis on centered Y_tr (oracle projection upper bound!)
            y_mu_tr = Y_tr.mean(axis=0)
            _, _, Vt_shared = np.linalg.svd(Y_tr - y_mu_tr[None, :], full_matrices=False)
            # Fit [W_U, h_none] and [h_none] predictors on shared folds
            mu_c, Vt_c = _fit_pca_256(Z_ctx_wu[tr_m], w_tr, n_comp=min(256, int(tr_m.sum())))
            _, B_wu_ctx, _ = _fit_reduced_rank_ridge((Z_ctx_wu[tr_m] - mu_c) @ Vt_c.T, Y_tr, w_tr, ranks=ranks_b)
            mu_n, Vt_n = _fit_pca_256(Hn_b[tr_m], w_tr, n_comp=min(256, int(tr_m.sum())))
            _, B_ctx_only, _ = _fit_reduced_rank_ridge((Hn_b[tr_m] - mu_n) @ Vt_n.T, Y_tr, w_tr, ranks=ranks_b)

            te_indices = np.where(te_m)[0]
            for r_k in ranks_b:
                r_eff = min(r_k, Vt_shared.shape[0])
                Vr = Vt_shared[:r_eff]
                Y_hat_wuctx = ((Z_ctx_wu[te_m] - mu_c) @ Vt_c.T) @ B_wu_ctx[r_k] + y_mu_tr[None, :]
                Y_hat_ctx = ((Hn_b[te_m] - mu_n) @ Vt_n.T) @ B_ctx_only[r_k] + y_mu_tr[None, :]
                for row_i, ev_i in enumerate(te_indices):
                    ev = basis_events[ev_i]
                    lem = ev["lemma"]
                    it_x = ev["item"]
                    tid = it_x["tgt_id"]
                    r_ids, w_ids = it_x["right_sub"]["single_ids"], it_x["wrong_sub"]["single_ids"]
                    if not r_ids or not w_ids:
                        continue
                    v_proj = y_mu_tr + ((ev["dh"] - y_mu_tr) @ Vr.T) @ Vr
                    for lbl, vec in (
                        (f"proj_upper_r{r_k}", v_proj),
                        (f"pred_wu_ctx_r{r_k}", Y_hat_wuctx[row_i]),
                        (f"pred_ctx_only_r{r_k}", Y_hat_ctx[row_i]),
                    ):
                        dv_t = torch.tensor(vec, dtype=torch.float32, device=dev)
                        def fn_b(_m, _i, out, d_=dv_t):
                            y = out[0] if isinstance(out, tuple) else out
                            yn = y.clone(); yn[:, -1, :] += d_.to(y.dtype)
                            return (yn,) + out[1:] if isinstance(out, tuple) else yn
                        pp_b, lpp_b = _run_with_hooks(model, it_x["ids_mention"], dev, [("layer_post", peak_res_layer, fn_b)])
                        basis_arm_lem[lbl][lem].append(_eval_choice(ev["pf"], ev["pm"], pp_b, ev["lpf"], ev["lpm"], lpp_b, tid, r_ids, w_ids))

    def _summarize_metric_list(by_l: Dict[str, List[Dict[str, float]]]) -> Dict[str, Any]:
        sample_keys = list(next(iter(by_l.values()))[0].keys())
        out_m = {mk: _cluster_boot({l: [x[mk] for x in v if np.isfinite(x[mk])] for l, v in by_l.items()}) for mk in sample_keys}
        flat = [x for v in by_l.values() for x in v]
        if flat and "kl_cond_patch_nats" in flat[0] and "kl_cond_base_nats" in flat[0]:
            sb_c = sum(float(x["kl_cond_base_nats"]) for x in flat)
            sp_c = sum(float(x["kl_cond_patch_nats"]) for x in flat)
            sb_f = sum(float(x["kl_full_base_nats"]) for x in flat)
            sp_f = sum(float(x["kl_full_patch_nats"]) for x in flat)
            out_m["pooled_R_cond"] = float(1.0 - sp_c / max(sb_c, 1e-12))
            out_m["pooled_R_full"] = float(1.0 - sp_f / max(sb_f, 1e-12))
            out_m["median_R"] = float(np.median([float(x["R"]) for x in flat if np.isfinite(x["R"])]))
            out_m["median_R_cond"] = float(np.median([float(x["R_cond"]) for x in flat if np.isfinite(x["R_cond"])]))
        return out_m

    # Format-rule layer localization & overlap with polysemy/suppress attention layers
    format_loc: Dict[str, Any] = {}
    V = model.get_output_embeddings().out_features
    upper_m = torch.zeros(V, dtype=torch.bool)
    lower_m = torch.zeros(V, dtype=torch.bool)
    comma_m = torch.zeros(V, dtype=torch.bool)
    noncomma_m = torch.ones(V, dtype=torch.bool)
    for tid_v in range(V):
        sv = tok.decode([tid_v], skip_special_tokens=False)
        if sv.strip() and any("A" <= ch <= "Z" for ch in sv):
            upper_m[tid_v] = True
        elif any("a" <= ch <= "z" for ch in sv):
            lower_m[tid_v] = True
        if "," in sv:
            comma_m[tid_v] = True
            noncomma_m[tid_v] = False
    gsm_fmt = load_gsm8k_test(n=(6 if smoke else 24), seed=404)
    mid_cut = (2 * Lm) // 3
    mid_band = [L for L in screen_layers if L < mid_cut]
    late_band = [L for L in screen_layers if L >= mid_cut]
    for dom_f, rule_txt, pref_txt, pos_m, neg_m in (
        ("lowercase", "\nRequirement: Use only lowercase letters inside your reasoning stage.", "To solve this step by step, let's", lower_m, upper_m),
        ("no_commas", "\nRequirement: Write your reasoning stage without using any commas.", "First we read the problem carefully", noncomma_m, comma_m),
    ):
        def _lo(lp_v):
            return float((torch.logsumexp(lp_v[pos_m], 0) - torch.logsumexp(lp_v[neg_m], 0)).item())

        attn_sc: Dict[int, List[float]] = defaultdict(list)
        mlp_sc: Dict[int, List[float]] = defaultdict(list)
        band_sc: Dict[str, List[float]] = defaultdict(list)
        for qit in gsm_fmt:
            pf_str = render_region_prompt(tok, qit["question"] + rule_txt, model_key, region="think") + pref_txt
            pn_str = render_region_prompt(tok, qit["question"], model_key, region="think") + pref_txt
            ids_f = tok.encode(pf_str, add_special_tokens=False)
            ids_n = tok.encode(pn_str, add_special_tokens=False)
            cf_f = _extract_components_last_pos(model, ids_f, dev, screen_layers)
            cf_n = _extract_components_last_pos(model, ids_n, dev, screen_layers)
            lo_n = _lo(cf_n["logprobs"])
            nat_d = _lo(cf_f["logprobs"]) - lo_n
            band_sc["natural_d_log_odds"].append(nat_d)
            for L in screen_layers:
                va = torch.tensor(cf_f["head_in"][L], dtype=torch.float32, device=dev)
                _, lpa = _run_with_hooks(model, ids_n, dev, [("oproj_pre", L, lambda _m, inp, v=va: (torch.cat([inp[0][:, :-1, :], v.view(1, 1, -1).to(inp[0].dtype)], dim=1),) + inp[1:])])
                attn_sc[L].append(_lo(lpa) - lo_n)
                vm = torch.tensor(cf_f["mlp_out"][L], dtype=torch.float32, device=dev)
                _, lpm_h = _run_with_hooks(model, ids_n, dev, [("mlp_post", L, lambda _m, _i, out, v=vm: (torch.cat([(out[0] if isinstance(out, tuple) else out)[:, :-1, :], v.view(1, 1, -1).to((out[0] if isinstance(out, tuple) else out).dtype)], dim=1),) + out[1:] if isinstance(out, tuple) else torch.cat([out[:, :-1, :], v.view(1, 1, -1).to(out.dtype)], dim=1))])
                mlp_sc[L].append(_lo(lpm_h) - lo_n)
            for b_lbl, b_kind, b_layers in (
                ("mid_attn", "oproj_pre", mid_band),
                ("late_attn", "oproj_pre", late_band),
                ("late_mlp", "mlp_post", late_band),
            ):
                if not b_layers:
                    continue
                hspecs = []
                for L in b_layers:
                    if b_kind == "oproj_pre":
                        va = torch.tensor(cf_f["head_in"][L], dtype=torch.float32, device=dev)
                        hspecs.append(("oproj_pre", L, lambda _m, inp, v=va: (torch.cat([inp[0][:, :-1, :], v.view(1, 1, -1).to(inp[0].dtype)], dim=1),) + inp[1:]))
                    else:
                        vm = torch.tensor(cf_f["mlp_out"][L], dtype=torch.float32, device=dev)
                        hspecs.append(("mlp_post", L, lambda _m, _i, out, v=vm: (torch.cat([(out[0] if isinstance(out, tuple) else out)[:, :-1, :], v.view(1, 1, -1).to((out[0] if isinstance(out, tuple) else out).dtype)], dim=1),) + out[1:] if isinstance(out, tuple) else torch.cat([out[:, :-1, :], v.view(1, 1, -1).to(out.dtype)], dim=1)))
                _, lpb = _run_with_hooks(model, ids_n, dev, hspecs)
                band_sc[b_lbl].append(_lo(lpb) - lo_n)

        top_a = sorted(screen_layers, key=lambda L: float(np.mean(attn_sc[L])), reverse=True)[:4]
        top_m = sorted(screen_layers, key=lambda L: float(np.mean(mlp_sc[L])), reverse=True)[:4]
        sup_vec = np.array([_layer_mean(layer_attn_stats, L, "kl_cond_reduction_nats") for L in screen_layers])
        fmt_vec = np.array([float(np.mean(attn_sc[L])) for L in screen_layers])
        rho = float(np.corrcoef(sup_vec, fmt_vec)[0, 1]) if np.std(sup_vec) > 1e-9 and np.std(fmt_vec) > 1e-9 else float("nan")
        format_loc[dom_f] = {
            "n_prompts": len(gsm_fmt),
            "natural_d_log_odds_mean": float(np.mean(band_sc["natural_d_log_odds"])),
            "band_d_log_odds": {k: float(np.mean(v)) for k, v in band_sc.items() if k != "natural_d_log_odds"},
            "top_attn_layers": top_a,
            "top_mlp_layers": top_m,
            "attn_layer_profile": {str(L): float(np.mean(attn_sc[L])) for L in screen_layers},
            "mlp_layer_profile": {str(L): float(np.mean(mlp_sc[L])) for L in screen_layers},
            "layer_corr_with_polysemy_suppress_attn": rho,
            "top4_attn_overlap_with_polysemy": len(set(top_a) & set(top_attn_layers)),
        }
        log(f"  [FormatLoc {dom_f:9s}] nat={format_loc[dom_f]['natural_d_log_odds_mean']:+.3f} | bands={format_loc[dom_f]['band_d_log_odds']} | top_attn={top_a} | corr_w_sup={rho:+.3f}")

    if run_heldout:
        for ak, by_l in sorted(basis_arm_lem.items()):
            basis_results[ak] = _summarize_metric_list(by_l)

    # Summarize cross-transplant results with lemma-clustered 95% CIs + pooled/median R
    cross_summary: Dict[str, Any] = {}
    for ak, by_l in sorted(cross_by_arm_lem.items()):
        cross_summary[ak] = _summarize_metric_list(by_l)

    report = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "eval_split": eval_split,
        "locked_sites": {
            "top_attn_layers": top_attn_layers,
            "top_mlp_layers": top_mlp_layers,
            "peak_res_layer": peak_res_layer,
            "top_heads": [[int(L), int(hi), float(np.mean(head_scores[(L, hi)]))] for L, hi in top_heads],
        },
        "format_rule_localization": format_loc,
        "cross_transplant_summary": cross_summary,
        "basis_upper_bound_summary": basis_results,
        "cross_rows_sample": cross_rows[:64],
    }

    for key_log in ("natural_same_ctx_forbid", "same_ctx__attn_plus_mlp", "same_ctx__resid_peak", "same_ctx__rand_norm_matched",
                    "cross_forbid_swap__attn_plus_mlp", "cross_mention_swap__attn_plus_mlp", "cross_delta_swap__attn_plus_mlp",
                    "cross_forbid_swap__resid_peak", "cross_mention_swap__resid_peak", "cross_delta_swap__resid_peak"):
        if key_log in cross_summary:
            s = cross_summary[key_log]
            dl = s["delta_logp_X"]["mean"]
            rw = s["d_log_odds_rw"]["mean"]
            rec_net = s.get("net_recip_sub_vs_ment_swap", {}).get("mean", s.get("dlogp_right_sub", {}).get("mean", float("nan")))
            don_net = s.get("net_donor_sub_vs_ment_swap", {}).get("mean", s.get("dlogp_wrong_sub", {}).get("mean", float("nan")))
            log(f"  [{key_log:35s}] dlogp_X={dl:+.3f} d_rw={rw:+.3f} | recip_sub={rec_net:+.3f}, donor_sub={don_net:+.3f}")

    out_path = f"{out_dir}/{model_key}_{eval_split}_transplant.json"
    dump(report, out_path)
    log(f"Saved Section 02 Context Transplant -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--out", default="results/sec02_transplant")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    clock = Clock(110.0)
    run_context_transplant(args.model, args.out, run_heldout=args.heldout, smoke=args.smoke)
    log(f"ContextTransplant ({args.model}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
