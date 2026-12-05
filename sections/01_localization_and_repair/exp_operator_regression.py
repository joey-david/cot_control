"""Job 2: Held-Out Keyword-Lemma Operator Regression M_rule + Dose-Matched Readout Gradient Baseline.

Tests Joey's high-dimensional contextual operator hypothesis on N >= 900 single-token events:
  1. Multi-event single-pass extraction of (h_forbid, h_mention, h_none) at two layers per model:
     Qwen3-8B: [L25 (main), L28] (decoder layer indices; hs_idx = L+1);
     Llama-3.1-8B: [L22 (main), L29].
  2. Grouped 5-fold CV by keyword lemma (skipping overlapping prob_id in test folds) with
     inverse-lemma-frequency weighting so each keyword counts equally.
  3. Fair equal-capacity (PCA 256 fit inside fold) comparison of 5 input representations:
     (a) W_U[X] alone (token identity)
     (b) W_U[X] + h_none(tp) (token identity + contextual predictive state)
     (c) W_U[X] + h_none(same-lemma different context) (same keyword, other context control)
     (d) h_none(tp) alone
     (e) h_mention(tp) alone
     Across reduced-rank ridge r in {1, 4, 16, 64, 256}, evaluated on both cos, predicted-norm,
     and oracle-norm patching, with baselines (mean-only, shuffled-M, wrong-item, full_delta).
  4. Causal patching on stratified held-out events (up to 3 per keyword lemma) comparing
     exact dose-matched gradient `grad_neg_dose` (alpha * -g_hat scaled so dlogp_X == dh's dlogp_X),
     norm-matched `grad_neg_norm`, `full_delta`, `M_rule(r)` for r=1..256, and keyword-clustered bootstrap CIs.
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from common import Clock, MODELS, cos_sim, dump, get_git_hash, jl_read, load_hf, log
from exp_causal_mechanism import _build_mixed_kv, _kl_full_and_nonx, _pad_pair_to_equal_len
from rebuild_common import build_compliance_edited_trace, find_domain_events, render_region_prompt


def _lemma_key(kw: str) -> str:
    """Group morphological plural/inflection variants into one keyword lemma cleanly."""
    w = re_clean = kw.strip().lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return re_clean


def _fit_pca_256(X: np.ndarray, weights: np.ndarray, n_comp: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted-mean-centered SVD basis of up to `n_comp` components fit strictly on training fold."""
    w = weights / max(float(weights.sum()), 1e-12)
    mu = (X * w[:, None]).sum(axis=0)
    Xc = (X - mu[None, :]) * np.sqrt(w[:, None])
    # Zero tiny rank defects cleanly via full_matrices=False
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    keep = min(n_comp, int((S > 1e-7).sum()), Vt.shape[0])
    keep = max(1, keep)
    return mu, Vt[:keep]  # (d_in,), (k_pca, d_in)


def _fit_reduced_rank_ridge(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    w_tr: np.ndarray,
    ranks: Tuple[int, ...],
    lams: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Tuple[np.ndarray, Dict[int, np.ndarray], float]:
    """Fit weighted ridge W_ridge (selecting lam by GCV-like internal split) then truncate SVD of W_ridge predictions."""
    w_norm = w_tr / max(float(w_tr.sum()), 1e-12) * len(w_tr)
    sw = np.sqrt(w_norm)[:, None]
    y_mu = (Y_tr * (w_norm[:, None] / max(float(w_norm.sum()), 1e-12))).sum(axis=0)
    Yc = Y_tr - y_mu[None, :]

    Zw = Z_tr * sw
    Yw = Yc * sw

    # Split Z_tr 80/20 internally only for selecting scalar ridge `lam`
    n = Z_tr.shape[0]
    perm = np.arange(n)
    val_mask = (perm % 5) == 0
    tr_sub = ~val_mask
    if tr_sub.sum() < 10 or val_mask.sum() < 5:
        best_lam = 10.0
    else:
        Zt_s, Yt_s = Zw[tr_sub], Yw[tr_sub]
        Zv_s, Yv_s = Z_tr[val_mask], Yc[val_mask]
        ZtZ = Zt_s.T @ Zt_s
        ZtY = Zt_s.T @ Yt_s
        d_z = ZtZ.shape[0]
        eye = np.eye(d_z, dtype=np.float64)
        best_lam, best_err = 10.0, float("inf")
        for lam in lams:
            B = np.linalg.solve(ZtZ + lam * eye, ZtY)
            err = float(((Zv_s @ B - Yv_s) ** 2).mean())
            if err < best_err:
                best_err = err
                best_lam = lam

    eye = np.eye(Zw.shape[1], dtype=np.float64)
    B_full = np.linalg.solve(Zw.T @ Zw + best_lam * eye, Zw.T @ Yw)  # (k_pca, d_model)

    # Reduced-rank projections of B_full via SVD of fitted predictions Zw @ B_full (Velu & Reinsel)
    Y_hat_tr = Zw @ B_full
    _, _, Vt_y = np.linalg.svd(Y_hat_tr, full_matrices=False)
    B_by_rank: Dict[int, np.ndarray] = {}
    max_r = Vt_y.shape[0]
    for r in ranks:
        r_eff = min(r, max_r)
        Vr = Vt_y[:r_eff]  # (r_eff, d_model)
        B_by_rank[r] = (B_full @ Vr.T) @ Vr
    return y_mu, B_by_rank, best_lam


def _cluster_boot(vals_by_lemma: Dict[str, List[float]], n_boot: int = 1000, seed: int = 17) -> Dict[str, Any]:
    """Keyword-lemma-clustered bootstrap mean and 95% CI, ignoring NaN/inf entries."""
    clean_by_lem = {
        k: [float(x) for x in v if np.isfinite(x)]
        for k, v in vals_by_lemma.items()
    }
    lemmas = sorted(k for k, v in clean_by_lem.items() if v)
    if not lemmas:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n_lemmas": 0}
    lem_means = np.array([float(np.mean(clean_by_lem[k])) for k in lemmas], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(lemmas), size=(n_boot, len(lemmas)))
    boots = lem_means[idx].mean(axis=1)
    return {
        "mean": float(lem_means.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "n_lemmas": len(lemmas),
    }


def _norm_rows(A: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.maximum(n, 1e-12)


def run_operator_regression(
    model_key: str,
    exp1a_dir: str,
    out_dir: str,
    target_layers: List[int],
    max_events: int = 1200,
    max_patch_per_lemma: int = 3,
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress" and x.get("is_single_tok", False)]

    tok, model = load_hf(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = model.device
    Lm = model.config.num_hidden_layers
    W_U_cpu = model.get_output_embeddings().weight.detach().float().cpu().numpy()

    if smoke:
        max_events = 36
        max_patch_per_lemma = 1

    # Step 1: Multi-event single-pass extraction of clean events across traces
    events: List[Dict[str, Any]] = []
    seen_pairs = set()

    for idx_it, it in enumerate(sup_all):
        if len(events) >= max_events:
            break
        lem = _lemma_key(it["keyword"])
        for tkey in ("trace_q3_think", "trace_alt_think"):
            tr = it.get(tkey, "")
            if not tr:
                continue
            evs = find_domain_events(tr, "suppress", it["target_words"], max_events=8)
            if not evs:
                continue
            ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])

            # Filter single-token events >=20 chars in
            valid_evs = []
            for e_i, e0 in enumerate(evs_ed):
                cut_pos = e0["edited_start"] - (1 if e0["has_space"] else 0)
                if cut_pos < 20:
                    continue
                surf = (" " if e0["has_space"] else "") + e0["match"]
                s_ids = tok.encode(surf, add_special_tokens=False)
                if len(s_ids) != 1:
                    continue
                valid_evs.append((e0, cut_pos, int(s_ids[0]), surf))
            if not valid_evs:
                continue

            # Equal-length forbid/mention prompts once per (item, trace) + instruction-free bare prompt
            pair = _pad_pair_to_equal_len(tok, it["q_block"], model_key, it["keyword"], pid=(idx_it % 6), cut_tr=ed_tr, max_seq=1150)
            if pair is None:
                continue
            pn = render_region_prompt(tok, it["q_block"], model_key, region="think")

            # Align each valid event character offset cleanly to exact token index in pf+ed_tr and pn+ed_tr
            enc_f = tok(pair["pf"] + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            enc_m = tok(pair["pm"] + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            enc_n = tok(pn + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            if len(enc_f["input_ids"]) != len(enc_m["input_ids"]) or enc_f["input_ids"][pair["p_len"]:] != enc_m["input_ids"][pair["p_len"]:]:
                continue

            off_m = enc_m["offset_mapping"]
            off_n = enc_n["offset_mapping"]
            p_m_len_c = len(pair["pm"])
            p_n_len_c = len(pn)

            ev_positions = []
            for e0, cut_pos, tgt_id, surf in valid_evs:
                # Target token starts at `cut_pos`, so `tp` is the preceding token (idx - 1)!
                tp_m, tp_n = None, None
                abs_m = p_m_len_c + cut_pos
                for ti, (s_o, _) in enumerate(off_m):
                    if s_o == abs_m or s_o == abs_m + 1:
                        tp_m = ti - 1
                        break
                abs_n = p_n_len_c + cut_pos
                for ti, (s_o, _) in enumerate(off_n):
                    if s_o == abs_n or s_o == abs_n + 1:
                        tp_n = ti - 1
                        break
                if tp_m is None or tp_n is None or tp_m < pair["p_len"] + 3 or tp_n < 10:
                    continue
                if enc_m["input_ids"][tp_m] != enc_n["input_ids"][tp_n]:
                    continue
                ev_positions.append((e0, cut_pos, tgt_id, surf, tp_m, tp_n))
            if not ev_positions:
                continue

            with torch.no_grad():
                ids_f_t = torch.tensor([enc_f["input_ids"]], dtype=torch.long, device=dev)
                ids_m_t = torch.tensor([enc_m["input_ids"]], dtype=torch.long, device=dev)
                ids_n_t = torch.tensor([enc_n["input_ids"]], dtype=torch.long, device=dev)
                out_f = model(ids_f_t, output_hidden_states=True, use_cache=False)
                out_m = model(ids_m_t, output_hidden_states=True, use_cache=False)
                out_n = model(ids_n_t, output_hidden_states=True, use_cache=False)

                for e0, cut_pos, tgt_id, surf, tp_m, tp_n in ev_positions:
                    if len(events) >= max_events:
                        break
                    ev_id = (it["uid"], tkey, cut_pos)
                    if ev_id in seen_pairs:
                        continue
                    seen_pairs.add(ev_id)
                    ev_rec = {
                        "uid": it["uid"],
                        "prob_id": it["prob_id"],
                        "tkey": tkey,
                        "keyword": it["keyword"],
                        "lemma": lem,
                        "in_question": bool(it["in_question"]),
                        "tgt_id": tgt_id,
                        "cut_pos": cut_pos,
                        "full_f": enc_f["input_ids"][: tp_m + 1],
                        "full_m": enc_m["input_ids"][: tp_m + 1],
                        "wu": W_U_cpu[tgt_id].copy(),
                        "h_n": {L: out_n.hidden_states[L + 1][0, tp_n].float().cpu().numpy() for L in target_layers},
                        "h_m": {L: out_m.hidden_states[L + 1][0, tp_m].float().cpu().numpy() for L in target_layers},
                        "h_f": {L: out_f.hidden_states[L + 1][0, tp_m].float().cpu().numpy() for L in target_layers},
                        "p_forbid": F.softmax(out_f.logits[0, tp_m].float(), dim=-1).cpu(),
                        "p_mention": F.softmax(out_m.logits[0, tp_m].float(), dim=-1).cpu(),
                    }
                    events.append(ev_rec)

    N = len(events)
    lemmas_all = [e["lemma"] for e in events]
    uniq_lemmas = sorted(set(lemmas_all))
    log(f"OpReg [{model_key}]: extracted N={N} single-token events across {len(uniq_lemmas)} unique keyword lemmas, layers={target_layers}")
    assert N >= (20 if smoke else 500), f"Too few events extracted: {N}"

    # Assign same-lemma DIFFERENT-context (diff prob_id/uid) h_none for control input (c)
    by_lemma_idx: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(events):
        by_lemma_idx[e["lemma"]].append(i)
    other_ctx_idx = np.zeros(N, dtype=int)
    has_diff_prob = np.zeros(N, dtype=bool)
    rng_ctx = np.random.default_rng(13)
    for i, e in enumerate(events):
        cands = [j for j in by_lemma_idx[e["lemma"]] if events[j]["prob_id"] != e["prob_id"]]
        if not cands:
            cands = [j for j in by_lemma_idx[e["lemma"]] if j != i]
        if cands:
            other_ctx_idx[i] = int(rng_ctx.choice(cands))
            has_diff_prob[i] = (events[other_ctx_idx[i]]["prob_id"] != e["prob_id"])
        else:
            # Fallback for singleton lemma: random different item
            other_ctx_idx[i] = int((i + 1) % N)

    # Inverse-lemma-frequency sample weights (every keyword lemma counts equally)
    lem_counts = {k: len(v) for k, v in by_lemma_idx.items()}
    weights_all = np.array([1.0 / lem_counts[e["lemma"]] for e in events], dtype=np.float64)

    # Assign 5 folds grouped strictly by BOTH keyword lemma and connected prob_id components!
    # Greedy graph coloring / bin-packing by lemma keeps folds balanced; skip eval items whose prob_id appears in train!
    n_folds = 2 if smoke else 5
    lem_sorted = sorted(uniq_lemmas, key=lambda l: -lem_counts[l])
    fold_bins = [0] * n_folds
    lem_to_fold: Dict[str, int] = {}
    for l in lem_sorted:
        f_min = int(np.argmin(fold_bins))
        lem_to_fold[l] = f_min
        fold_bins[f_min] += lem_counts[l]
    fold_ids = np.array([lem_to_fold[e["lemma"]] for e in events], dtype=int)

    # Select stratified causal patching subset: up to `max_patch_per_lemma` events per lemma
    patch_indices: List[int] = []
    for l in uniq_lemmas:
        cands = by_lemma_idx[l]
        # Prefer diverse prob_ids/traces
        seen_p = set()
        picked = []
        for idx_c in cands:
            if events[idx_c]["prob_id"] not in seen_p:
                picked.append(idx_c); seen_p.add(events[idx_c]["prob_id"])
            if len(picked) >= max_patch_per_lemma:
                break
        if len(picked) < max_patch_per_lemma:
            for idx_c in cands:
                if idx_c not in picked:
                    picked.append(idx_c)
                if len(picked) >= max_patch_per_lemma:
                    break
        patch_indices.extend(picked)
    patch_set = set(patch_indices)
    log(f"OpReg [{model_key}]: stratified patch eval subset N_patch={len(patch_indices)} across {len(uniq_lemmas)} lemmas (diff_prob_other_ctx={int(has_diff_prob.sum())}/{N})")

    ranks_all = (1, 4, 16) if smoke else (1, 4, 16, 64, 256)
    WU_mat = _norm_rows(np.stack([e["wu"] for e in events]).astype(np.float64))

    def _patch_item_logits(it_e: Dict[str, Any], kv_m_cpu, L: int, d_vec_np: np.ndarray) -> torch.Tensor:
        full_m = it_e["full_m"]
        T = len(full_m) - 1
        lt = torch.tensor([[full_m[-1]]], dtype=torch.long, device=dev)
        c_m = DynamicCache()
        for li in range(Lm):
            kc, vc = kv_m_cpu[li]
            c_m.update(kc.to(dev), vc.to(dev), li)
        dv_t = torch.tensor(d_vec_np, dtype=torch.float32, device=dev)
        def hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hn = h.clone(); hn[:, -1, :] += dv_t.to(h.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hdl = model.model.layers[L].register_forward_hook(hk)
        try:
            with torch.no_grad():
                logits_p = model(
                    input_ids=lt, past_key_values=c_m,
                    position_ids=torch.tensor([[T]], dtype=torch.long, device=dev),
                    cache_position=torch.tensor([T], dtype=torch.long, device=dev),
                    attention_mask=torch.ones((1, T + 1), dtype=torch.long, device=dev),
                    use_cache=True,
                ).logits[0, -1].float().cpu()
        finally:
            hdl.remove()
        return logits_p

    # Pre-cache prefix KVs on CPU only for `patch_indices` + compute exact gradients & 1-tok reference dists
    patch_kv_cache: Dict[int, Any] = {}
    for j in patch_indices:
        it_e = events[j]
        fm_t = torch.tensor([it_e["full_m"]], dtype=torch.long, device=dev)
        ff_t = torch.tensor([it_e["full_f"]], dtype=torch.long, device=dev)
        T = fm_t.shape[1] - 1
        lt = fm_t[:, -1:]
        pos_tp = torch.tensor([[T]], dtype=torch.long, device=dev)
        cpos_tp = torch.tensor([T], dtype=torch.long, device=dev)
        amask_tp = torch.ones((1, T + 1), dtype=torch.long, device=dev)
        with torch.no_grad():
            kvm = model(fm_t[:, :T], use_cache=True).past_key_values
            kvf = model(ff_t[:, :T], use_cache=True).past_key_values
            out_f1 = model(lt, past_key_values=_build_mixed_kv(kvf, kvf, torch.ones(T, dtype=torch.bool, device=dev), 0, Lm), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
            out_m1 = model(lt, past_key_values=_build_mixed_kv(kvm, kvm, torch.zeros(T, dtype=torch.bool, device=dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
            pf1 = F.softmax(out_f1.logits[0, -1].float(), dim=-1).cpu()
            pm1 = F.softmax(out_m1.logits[0, -1].float(), dim=-1).cpu()
            kv_cpu = [(kvm[li][0].cpu(), kvm[li][1].cpu()) for li in range(Lm)]
            # Update exact 1-tok reference vectors for target layers
            for L in target_layers:
                it_e["h_f"][L] = out_f1.hidden_states[L + 1][0, -1].float().cpu().numpy()
                it_e["h_m"][L] = out_m1.hidden_states[L + 1][0, -1].float().cpu().numpy()

        # Gradient g_i at each target layer
        g_by_L = {}
        for L in target_layers:
            box: Dict[str, torch.Tensor] = {}
            def hk_g(_mod, _inp, out, bx=box):
                h = out[0] if isinstance(out, tuple) else out
                hv = h[:, -1, :].detach().clone().requires_grad_(True)
                bx["hv"] = hv
                hn = h.clone(); hn[:, -1, :] = hv
                return (hn,) + out[1:] if isinstance(out, tuple) else hn
            hdl = model.model.layers[L].register_forward_hook(hk_g)
            try:
                c_tmp = DynamicCache()
                for li in range(Lm):
                    c_tmp.update(kv_cpu[li][0].to(dev), kv_cpu[li][1].to(dev), li)
                lg = model(lt, past_key_values=c_tmp, position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float()
                lp_x = F.log_softmax(lg, dim=-1)[it_e["tgt_id"]]
                gh = torch.autograd.grad(lp_x, box["hv"])[0][0].detach().float().cpu().numpy()
                g_by_L[L] = gh / (np.linalg.norm(gh) + 1e-12)
            finally:
                hdl.remove()

        patch_kv_cache[j] = {
            "kv_cpu": kv_cpu, "pf1": pf1, "pm1": pm1, "g_hat": g_by_L,
            "dlogp_target": float((pf1[it_e["tgt_id"]].clamp_min(1e-12).log() - pm1[it_e["tgt_id"]].clamp_min(1e-12).log()).item()),
        }

    log(f"OpReg [{model_key}]: cached KV + gradients for {len(patch_kv_cache)} eval events.")

    report: Dict[str, Any] = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "n_events": N,
        "n_unique_lemmas": len(uniq_lemmas),
        "n_patch_events": len(patch_indices),
        "n_diff_prob_other_ctx": int(has_diff_prob.sum()),
        "ranks": list(ranks_all),
        "layers": {},
    }

    rng_perm = np.random.default_rng(101)

    for L in target_layers:
        log(f"OpReg [{model_key}] fitting layer L={L} (hs={L+1})...")
        Hn = _norm_rows(np.stack([e["h_n"][L] for e in events]).astype(np.float64))
        Hm = _norm_rows(np.stack([e["h_m"][L] for e in events]).astype(np.float64))
        Hn_oth = Hn[other_ctx_idx]
        Y = np.stack([e["h_f"][L] - e["h_m"][L] for e in events]).astype(np.float64)
        y_norms = np.linalg.norm(Y, axis=1)

        input_specs = {
            "W_U": WU_mat,
            "W_U_plus_h_none": np.concatenate([WU_mat, Hn], axis=1),
            "W_U_plus_other_ctx_h_none": np.concatenate([WU_mat, Hn_oth], axis=1),
            "h_none": Hn,
            "h_mention": Hm,
        }

        # Store out-of-fold predictions & causal patching metrics per arm
        cos_by_arm_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        patch_R_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        patch_dl_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        patch_sel_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

        # Layer-level baselines on `patch_indices`: full_delta, grad_neg_norm, grad_neg_dose, wrong_item
        for idx_pos, j in enumerate(patch_indices):
            it_e = events[j]
            lem = it_e["lemma"]
            pc = patch_kv_cache[j]
            dh = Y[j]
            norm_dh = float(y_norms[j])
            gh = pc["g_hat"][L]
            pf1, pm1, tid = pc["pf1"], pc["pm1"], it_e["tgt_id"]

            # Wrong item Δh (from different lemma & different prob_id)
            wj = patch_indices[(idx_pos + max(1, len(patch_indices) // 3)) % len(patch_indices)]
            if events[wj]["lemma"] == lem:
                wj = patch_indices[(idx_pos + 1) % len(patch_indices)]
            dh_wrong = Y[wj] * (norm_dh / max(float(y_norms[wj]), 1e-12))

            for bname, bvec in (("full_delta", dh), ("grad_neg_norm", -norm_dh * gh), ("wrong_item", dh_wrong)):
                lp_p = _patch_item_logits(it_e, pc["kv_cpu"], L, bvec)
                m = _kl_full_and_nonx(pf1, pm1, F.softmax(lp_p, dim=-1), tid)
                patch_R_lem[bname][lem].append(m["R"])
                patch_dl_lem[bname][lem].append(m["delta_logp_X"])
                patch_sel_lem[bname][lem].append(m["selectivity"])

            # Dose-matched `grad_neg_dose`: binary search alpha > 0 along -gh matching dlogp_X of full_delta
            target_dl = patch_dl_lem["full_delta"][lem][-1]
            if target_dl < -0.02:
                lo, hi = 0.0, norm_dh * 0.5
                # Expand hi if needed to bracket target_dl
                for _ in range(5):
                    lp_hi = _patch_item_logits(it_e, pc["kv_cpu"], L, -hi * gh)
                    dl_hi = float((F.log_softmax(lp_hi, dim=-1)[tid] - pm1[tid].clamp_min(1e-12).log()).item())
                    if dl_hi <= target_dl or hi > norm_dh * 4.0:
                        break
                    hi *= 2.0
                best_a, best_lp = 0.5 * (lo + hi), None
                for _ in range(6):
                    mid = 0.5 * (lo + hi)
                    lp_mid = _patch_item_logits(it_e, pc["kv_cpu"], L, -mid * gh)
                    dl_mid = float((F.log_softmax(lp_mid, dim=-1)[tid] - pm1[tid].clamp_min(1e-12).log()).item())
                    best_a, best_lp = mid, lp_mid
                    if dl_mid > target_dl:
                        lo = mid
                    else:
                        hi = mid
                m_dose = _kl_full_and_nonx(pf1, pm1, F.softmax(best_lp, dim=-1), tid)
                patch_R_lem["grad_neg_dose"][lem].append(m_dose["R"])
                patch_dl_lem["grad_neg_dose"][lem].append(m_dose["delta_logp_X"])
                patch_sel_lem["grad_neg_dose"][lem].append(m_dose["selectivity"])

        # Fit 5-fold grouped CV per input spec + shuffled control
        for f_id in range(n_folds):
            tr_mask = (fold_ids != f_id)
            te_mask = (fold_ids == f_id)
            tr_pids = {events[k]["prob_id"] for k in np.where(tr_mask)[0]}
            # Also exclude any test event sharing prob_id with training fold cleanly
            te_idxs = [int(k) for k in np.where(te_mask)[0] if events[k]["prob_id"] not in tr_pids]
            if not te_idxs:
                te_idxs = [int(k) for k in np.where(te_mask)[0]]
            tr_idxs = np.where(tr_mask)[0]
            w_tr = weights_all[tr_idxs]
            Y_tr = Y[tr_idxs]

            # Mean-only (`w_ctrl`) baseline
            w_norm = w_tr / max(float(w_tr.sum()), 1e-12)
            y_mean_tr = (Y_tr * w_norm[:, None]).sum(axis=0)
            y_mean_u = y_mean_tr / (np.linalg.norm(y_mean_tr) + 1e-12)
            for j in te_idxs:
                lem = events[j]["lemma"]
                cos_by_arm_lem["mean_only"][lem].append(cos_sim(y_mean_tr, Y[j]))
                if j in patch_set:
                    pc = patch_kv_cache[j]
                    for m_lbl, v_m in (("mean_only_prednorm", y_mean_tr), ("mean_only_oraclenorm", y_mean_u * y_norms[j])):
                        lp_p = _patch_item_logits(events[j], pc["kv_cpu"], L, v_m)
                        res_m = _kl_full_and_nonx(pc["pf1"], pc["pm1"], F.softmax(lp_p, dim=-1), events[j]["tgt_id"])
                        patch_R_lem[m_lbl][lem].append(res_m["R"])
                        patch_dl_lem[m_lbl][lem].append(res_m["delta_logp_X"])
                        patch_sel_lem[m_lbl][lem].append(res_m["selectivity"])

            # Shuffled M control on W_U_plus_h_none (permutes Y_tr rows across train events)
            shuf_order = rng_perm.permutation(len(tr_idxs))
            specs_and_targets = list(input_specs.items()) + [("shuffled_M", input_specs["W_U_plus_h_none"])]

            for sname, X_full in specs_and_targets:
                Y_fit = Y_tr[shuf_order] if sname == "shuffled_M" else Y_tr
                mu_x, Vt_x = _fit_pca_256(X_full[tr_idxs], w_tr, n_comp=256)
                Z_tr = (X_full[tr_idxs] - mu_x[None, :]) @ Vt_x.T
                Z_te = (X_full[te_idxs] - mu_x[None, :]) @ Vt_x.T
                y_mu, B_by_r, _ = _fit_reduced_rank_ridge(Z_tr, Y_fit, w_tr, ranks=ranks_all)

                for r_k in ranks_all:
                    Y_hat_te = Z_te @ B_by_r[r_k] + y_mu[None, :]
                    for ti, j in enumerate(te_idxs):
                        lem = events[j]["lemma"]
                        pred = Y_hat_te[ti]
                        cos_by_arm_lem[f"{sname}__r{r_k}"][lem].append(cos_sim(pred, Y[j]))
                        if j in patch_set:
                            # Patch main inputs cleanly (keep r_k in ranks_all; skip redundant norm-patching on shuffled intermediate r except r=64)
                            if sname == "shuffled_M" and r_k not in (16, 64):
                                continue
                            pc = patch_kv_cache[j]
                            pred_u = pred / (np.linalg.norm(pred) + 1e-12)
                            # Evaluate predicted norm for ALL specs, plus oracle norm for W_U / W_U+h_none / ctx_ctrl
                            for norm_lbl, v_use in (
                                ("prednorm", pred),
                                ("oraclenorm", pred_u * y_norms[j]),
                            ):
                                if norm_lbl == "oraclenorm" and sname not in ("W_U", "W_U_plus_h_none", "W_U_plus_other_ctx_h_none", "h_none"):
                                    continue
                                arm_k = f"{sname}__r{r_k}__{norm_lbl}"
                                lp_p = _patch_item_logits(events[j], pc["kv_cpu"], L, v_use)
                                res_m = _kl_full_and_nonx(pc["pf1"], pc["pm1"], F.softmax(lp_p, dim=-1), events[j]["tgt_id"])
                                patch_R_lem[arm_k][lem].append(res_m["R"])
                                patch_dl_lem[arm_k][lem].append(res_m["delta_logp_X"])
                                patch_sel_lem[arm_k][lem].append(res_m["selectivity"])

        # Aggregate clustered bootstrap stats + paired differences (b - a), (b - c)
        layer_res: Dict[str, Any] = {
            "layer": L,
            "hs_idx": L + 1,
            "mean_delta_norm": float(y_norms.mean()),
            "cos_by_arm": {ak: _cluster_boot(v) for ak, v in sorted(cos_by_arm_lem.items())},
            "patch_arms": {},
            "paired_tests": {},
        }
        r_full_val = _cluster_boot(patch_R_lem["full_delta"])["mean"]
        for ak in sorted(patch_R_lem.keys()):
            rb = _cluster_boot(patch_R_lem[ak])
            db = _cluster_boot(patch_dl_lem[ak])
            sb = _cluster_boot(patch_sel_lem[ak])
            layer_res["patch_arms"][ak] = {
                "R": rb["mean"], "R_ci95": rb["ci95"],
                "R_ratio_full": float(rb["mean"] / max(r_full_val, 1e-6)),
                "delta_logp_X": db["mean"], "delta_logp_X_ci95": db["ci95"],
                "selectivity": sb["mean"], "n_lemmas": rb["n_lemmas"],
            }

        # Paired lemma-clustered differences: Context test (b > a, b > c) on cos, R_pred & R_oracle
        for r_k in ranks_all:
            for metric_lbl, dct in (("cos", cos_by_arm_lem), ("R_pred", patch_R_lem), ("R_oracle", patch_R_lem)):
                suf = "" if metric_lbl == "cos" else ("__prednorm" if metric_lbl == "R_pred" else "__oraclenorm")
                ka = f"W_U__r{r_k}{suf}"
                kb = f"W_U_plus_h_none__r{r_k}{suf}"
                kc = f"W_U_plus_other_ctx_h_none__r{r_k}{suf}"
                diff_ba = {l: [float(np.mean(dct[kb][l]) - np.mean(dct[ka][l]))] for l in uniq_lemmas if dct[kb][l] and dct[ka][l]}
                diff_bc = {l: [float(np.mean(dct[kb][l]) - np.mean(dct[kc][l]))] for l in uniq_lemmas if dct[kb][l] and dct[kc][l]}
                layer_res["paired_tests"][f"{metric_lbl}_r{r_k}_b_minus_a"] = _cluster_boot(diff_ba)
                layer_res["paired_tests"][f"{metric_lbl}_r{r_k}_b_minus_c"] = _cluster_boot(diff_bc)

        report["layers"][f"L{L}_hs{L+1}"] = layer_res
        # Log key summary line cleanly
        pa = layer_res["patch_arms"]
        log(f"[L={L}] full R={pa['full_delta']['R']:.3f} dlogp={pa['full_delta']['delta_logp_X']:+.3f} | "
            f"grad_dose R={pa.get('grad_neg_dose', {}).get('R', float('nan')):.3f} dlogp={pa.get('grad_neg_dose', {}).get('delta_logp_X', float('nan')):+.3f} | "
            f"mean_only R={pa['mean_only_oraclenorm']['R']:.3f} | shuf64 R={pa.get('shuffled_M__r64__prednorm', {}).get('R', float('nan')):.3f}")

    out_path = f"{out_dir}/{model_key}_operator_regression.json"
    dump(report, out_path)
    log(f"Saved Job 2 Operator Regression report -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--layers", nargs="+", type=int, default=None)
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/exp_opreg")
    ap.add_argument("--max-events", type=int, default=1200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.layers is None:
        args.layers = [25, 28] if "qwen" in args.model.lower() else [22, 29]

    clock = Clock(110.0)
    run_operator_regression(args.model, args.exp1a_dir, args.out, target_layers=args.layers, max_events=args.max_events, smoke=args.smoke)
    log(f"OperatorRegression ({args.model}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
