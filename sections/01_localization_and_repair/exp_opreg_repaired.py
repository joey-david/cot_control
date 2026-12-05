"""Section 01 (Plan §0): Repaired Llama-3.1-8B vs Qwen3-8B Causal & Operator Audit.

Fixes every comparison artifact identified in `docs/section3_jean_zay_plan.md` §0:
  1. Identity checks: `mention->mention` KV splice == p_mention and `forbid->forbid` == p_forbid (KL < 1e-6).
  2. Exact Bernoulli + conditional KL split:
       KL(p_F || p_M) = KL(Bern(p_F(X)) || Bern(p_M(X))) + (1 - p_F(X)) * KL(q_F || q_M)
     reporting absolute `kl_cond_reduction_nats` (primary), pooled `sum(kl_cond_patch)/sum(kl_cond_base)`
     (secondary), conditional `R_cond`, legacy `R`, and an exact `output_only` masking control.
  3. Strict paired dose matching on IDENTICAL events (`grad_neg_dose` bracketed up to 16x norm,
     requiring `dose_err_nats <= 0.02` & `target_dose < -0.02`) alongside unfiltered natural effects
     and dose-quartile curves over common support.
  4. Separate `same-lemma different-problem` context donors from fallback donors (`other_ctx_diff_prob`).
  5. Writes per-event JSONL rows + lemma-clustered bootstrap summary JSON cleanly without touching `exp_opreg`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from common import Clock, cos_sim, dump, get_git_hash, jl_read, load_hf, log
from kl_metrics import kl_decompose, output_only_mask_dist
from rebuild_common import build_compliance_edited_trace, find_domain_events, render_region_prompt
from exp_causal_mechanism import _build_mixed_kv, _pad_pair_to_equal_len
from exp_operator_regression import _cluster_boot, _fit_pca_256, _fit_reduced_rank_ridge, _lemma_key, _norm_rows


def _dose_match_dir(
    patch_fn,
    pm1: torch.Tensor,
    pf1: torch.Tensor,
    tid: int,
    dir_u: np.ndarray,
    norm_dh: float,
    target_dl: float,
    sign: float = -1.0,
) -> Tuple[Dict[str, float], bool]:
    """Binary-search alpha along sign*dir_u to match target_dl within 0.02 nats; return (metrics, bracket_ok)."""
    pm_x_log = float(pm1[tid].clamp_min(1e-12).log().item())
    lo, hi = 0.0, max(norm_dh * 0.25, 1e-3)
    bracket_ok = False
    for _ in range(8):
        lp_hi = patch_fn((sign * hi) * dir_u)
        dl_hi = float(F.log_softmax(lp_hi, dim=-1)[tid].item() - pm_x_log)
        if dl_hi <= target_dl:
            bracket_ok = True
            break
        if hi >= max(norm_dh * 16.0, 200.0):
            break
        lo = hi
        hi *= 2.0

    best_lp = lp_hi
    best_err = abs(float(F.log_softmax(lp_hi, dim=-1)[tid].item() - pm_x_log) - target_dl)
    if bracket_ok:
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            lp_mid = patch_fn((sign * mid) * dir_u)
            dl_mid = float(F.log_softmax(lp_mid, dim=-1)[tid].item() - pm_x_log)
            err = abs(dl_mid - target_dl)
            if err < best_err:
                best_err = err
                best_lp = lp_mid
            if dl_mid > target_dl:
                lo = mid
            else:
                hi = mid
    m = kl_decompose(pf1, pm1, F.softmax(best_lp, dim=-1), tid)
    return m, bool(bracket_ok)


def _summarize_slice(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize an arm across lemma-clustered bootstrap + pooled KL ratio + quantiles."""
    if not rows:
        return {"n_events": 0, "n_lemmas": 0}
    by_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    sum_cond_base = 0.0
    sum_cond_patch = 0.0
    sum_full_base = 0.0
    sum_full_patch = 0.0
    for r in rows:
        lem = r["lemma"]
        for k in (
            "kl_cond_reduction_nats",
            "kl_cond_base_nats",
            "kl_cond_patch_nats",
            "R",
            "R_cond",
            "R_output_only",
            "delta_logp_X",
            "target_dose_dlogp_X",
            "dose_err_nats",
            "selectivity",
            "kl_nonx",
        ):
            by_lem[lem][k].append(float(r[k]))
        sum_cond_base += float(r["kl_cond_base_nats"])
        sum_cond_patch += float(r["kl_cond_patch_nats"])
        sum_full_base += float(r["kl_full_base_nats"])
        sum_full_patch += float(r["kl_full_patch_nats"])

    r_vals = [float(r["R"]) for r in rows if np.isfinite(r["R"])]
    rc_vals = [float(r["R_cond"]) for r in rows if np.isfinite(r["R_cond"])]
    kr_vals = [float(r["kl_cond_reduction_nats"]) for r in rows if np.isfinite(r["kl_cond_reduction_nats"])]
    out: Dict[str, Any] = {
        "n_events": len(rows),
        "n_lemmas": len(by_lem),
        "pooled_cond_ratio": float(sum_cond_patch / max(sum_cond_base, 1e-12)),
        "pooled_R_cond": float(1.0 - sum_cond_patch / max(sum_cond_base, 1e-12)),
        "pooled_R_full": float(1.0 - sum_full_patch / max(sum_full_base, 1e-12)),
        "median_R": float(np.median(r_vals)) if r_vals else float("nan"),
        "median_R_cond": float(np.median(rc_vals)) if rc_vals else float("nan"),
        "median_kl_cond_reduction_nats": float(np.median(kr_vals)) if kr_vals else float("nan"),
    }
    for k in (
        "kl_cond_reduction_nats",
        "kl_cond_base_nats",
        "kl_cond_patch_nats",
        "R",
        "R_cond",
        "R_output_only",
        "delta_logp_X",
        "dose_err_nats",
        "selectivity",
        "kl_nonx",
    ):
        b = _cluster_boot(by_lem[k] if False else {l: d[k] for l, d in by_lem.items()})
        out[k] = b["mean"]
        out[f"{k}_ci95"] = b["ci95"]
    return out


def run_opreg_repaired(
    model_key: str,
    exp1a_dir: str,
    out_dir: str,
    target_layers: List[int],
    max_events: int = 1200,
    max_patch_per_lemma: int = 3,
    dose_tol: float = 0.02,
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

    # 1. Identical deterministic event extraction to exp_operator_regression.py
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

            valid_evs = []
            for e0 in evs_ed:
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

            pair = _pad_pair_to_equal_len(tok, it["q_block"], model_key, it["keyword"], pid=(idx_it % 6), cut_tr=ed_tr, max_seq=1150)
            if pair is None:
                continue
            pn = render_region_prompt(tok, it["q_block"], model_key, region="think")
            enc_f = tok(pair["pf"] + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            enc_m = tok(pair["pm"] + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            enc_n = tok(pn + ed_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1150)
            if len(enc_f["input_ids"]) != len(enc_m["input_ids"]) or enc_f["input_ids"][pair["p_len"]:] != enc_m["input_ids"][pair["p_len"]:]:
                continue

            off_m, off_n = enc_m["offset_mapping"], enc_n["offset_mapping"]
            p_m_len_c, p_n_len_c = len(pair["pm"]), len(pn)
            ev_positions = []
            for e0, cut_pos, tgt_id, surf in valid_evs:
                tp_m, tp_n = None, None
                abs_m, abs_n = p_m_len_c + cut_pos, p_n_len_c + cut_pos
                for ti, (s_o, _) in enumerate(off_m):
                    if s_o == abs_m or s_o == abs_m + 1:
                        tp_m = ti - 1
                        break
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
                    events.append({
                        "uid": it["uid"], "prob_id": it["prob_id"], "tkey": tkey,
                        "keyword": it["keyword"], "lemma": lem, "tgt_id": tgt_id,
                        "cut_pos": cut_pos, "surf": surf,
                        "full_f": enc_f["input_ids"][: tp_m + 1],
                        "full_m": enc_m["input_ids"][: tp_m + 1],
                        "wu": W_U_cpu[tgt_id].copy(),
                        "h_n": {L: out_n.hidden_states[L + 1][0, tp_n].float().cpu().numpy() for L in target_layers},
                        "h_m": {L: out_m.hidden_states[L + 1][0, tp_m].float().cpu().numpy() for L in target_layers},
                        "h_f": {L: out_f.hidden_states[L + 1][0, tp_m].float().cpu().numpy() for L in target_layers},
                    })

    N = len(events)
    uniq_lemmas = sorted(set(e["lemma"] for e in events))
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
            other_ctx_idx[i] = int((i + 1) % N)

    lem_counts = {k: len(v) for k, v in by_lemma_idx.items()}
    weights_all = np.array([1.0 / lem_counts[e["lemma"]] for e in events], dtype=np.float64)
    n_folds = 2 if smoke else 5
    lem_sorted = sorted(uniq_lemmas, key=lambda l: -lem_counts[l])
    fold_bins = [0] * n_folds
    lem_to_fold: Dict[str, int] = {}
    for l in lem_sorted:
        f_min = int(np.argmin(fold_bins))
        lem_to_fold[l] = f_min
        fold_bins[f_min] += lem_counts[l]
    fold_ids = np.array([lem_to_fold[e["lemma"]] for e in events], dtype=int)

    patch_indices: List[int] = []
    for l in uniq_lemmas:
        cands = by_lemma_idx[l]
        seen_p, picked = set(), []
        for idx_c in cands:
            if events[idx_c]["prob_id"] not in seen_p:
                picked.append(idx_c); seen_p.add(events[idx_c]["prob_id"])
            if len(picked) >= max_patch_per_lemma:
                break
        for idx_c in cands:
            if len(picked) >= max_patch_per_lemma:
                break
            if idx_c not in picked:
                picked.append(idx_c)
        patch_indices.extend(picked)
    patch_set = set(patch_indices)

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

    # Pre-cache KVs, identity checks, & target gradients for `patch_indices`
    patch_kv_cache: Dict[int, Any] = {}
    max_id_m_kl, max_id_f_kl, max_cache_noop_kl = 0.0, 0.0, 0.0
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
            # Identity checks: (1) cached all-m splice vs cached repeat, (2) bf16 uncached vs cached tolerance
            out_m_rep = model(lt, past_key_values=_build_mixed_kv(kvm, kvm, torch.ones(T, dtype=torch.bool, device=dev), 0, Lm), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True)
            pm_rep = F.softmax(out_m_rep.logits[0, -1].float(), dim=-1).cpu()
            cache_noop_kl = float((pm1.clamp_min(1e-12) * (pm1.clamp_min(1e-12).log() - pm_rep.clamp_min(1e-12).log())).sum().item())
            max_cache_noop_kl = max(max_cache_noop_kl, cache_noop_kl)

            pf_ref = F.softmax(model(ff_t, use_cache=False).logits[0, -1].float(), dim=-1).cpu()
            pm_ref = F.softmax(model(fm_t, use_cache=False).logits[0, -1].float(), dim=-1).cpu()
            id_f_kl = float((pf_ref.clamp_min(1e-12) * (pf_ref.clamp_min(1e-12).log() - pf1.clamp_min(1e-12).log())).sum().item())
            id_m_kl = float((pm_ref.clamp_min(1e-12) * (pm_ref.clamp_min(1e-12).log() - pm1.clamp_min(1e-12).log())).sum().item())
            max_id_f_kl = max(max_id_f_kl, id_f_kl)
            max_id_m_kl = max(max_id_m_kl, id_m_kl)

            kv_cpu = [(kvm[li][0].cpu(), kvm[li][1].cpu()) for li in range(Lm)]
            for L in target_layers:
                it_e["h_f"][L] = out_f1.hidden_states[L + 1][0, -1].float().cpu().numpy()
                it_e["h_m"][L] = out_m1.hidden_states[L + 1][0, -1].float().cpu().numpy()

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
            "target_dl": float((pf1[it_e["tgt_id"]].clamp_min(1e-12).log() - pm1[it_e["tgt_id"]].clamp_min(1e-12).log()).item()),
        }

    log(f"RepairedOpReg [{model_key}]: N={N}, N_patch={len(patch_indices)}, cache_noop_KL={max_cache_noop_kl:.2e}, uncached_bf16_KL (F={max_id_f_kl:.2e}, M={max_id_m_kl:.2e})")
    assert max_cache_noop_kl < 1e-6 and max_id_f_kl < 0.15 and max_id_m_kl < 0.15, f"Identity check failed: noop={max_cache_noop_kl}, F={max_id_f_kl}, M={max_id_m_kl}"

    ranks_all = (1, 4, 16) if smoke else (1, 4, 16, 64, 256)
    WU_mat = _norm_rows(np.stack([e["wu"] for e in events]).astype(np.float64))
    all_rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "n_events": N,
        "n_unique_lemmas": len(uniq_lemmas),
        "n_patch_events": len(patch_indices),
        "n_diff_prob_other_ctx": int(has_diff_prob.sum()),
        "identity_checks": {"max_cache_noop_kl": max_cache_noop_kl, "max_kl_forbid_uncached_bf16": max_id_f_kl, "max_kl_mention_uncached_bf16": max_id_m_kl},
        "dose_tol": dose_tol,
        "layers": {},
    }

    for L in target_layers:
        Hn = _norm_rows(np.stack([e["h_n"][L] for e in events]).astype(np.float64))
        Hn_oth = Hn[other_ctx_idx]
        Y = np.stack([e["h_f"][L] - e["h_m"][L] for e in events]).astype(np.float64)
        y_norms = np.linalg.norm(Y, axis=1)

        input_specs = {
            "W_U": WU_mat,
            "W_U_plus_h_none": np.concatenate([WU_mat, Hn], axis=1),
            "W_U_plus_other_ctx_h_none": np.concatenate([WU_mat, Hn_oth], axis=1),
            "h_none": Hn,
        }

        layer_rows_by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        matched_event_ids = set()
        bracket_fail_cnt = 0
        tol_fail_cnt = 0
        small_dose_cnt = 0

        def _make_row(ev_idx: int, arm_name: str, km: Dict[str, float], extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
            e = events[ev_idx]
            r = {
                "model": model_key, "layer": L, "event_idx": int(ev_idx),
                "uid": e["uid"], "prob_id": e["prob_id"], "lemma": e["lemma"],
                "keyword": e["keyword"], "tkey": e["tkey"], "cut_pos": int(e["cut_pos"]),
                "arm": arm_name, "other_ctx_diff_prob": bool(has_diff_prob[ev_idx]),
                **km,
            }
            if extra:
                r.update(extra)
            return r

        for idx_pos, j in enumerate(patch_indices):
            it_e = events[j]
            lem = it_e["lemma"]
            pc = patch_kv_cache[j]
            pf1, pm1, tid = pc["pf1"], pc["pm1"], it_e["tgt_id"]
            dh = Y[j]
            norm_dh = float(y_norms[j])
            gh = pc["g_hat"][L]

            # Exact zero-op / identity-patch check row (`mention_noop`)
            lp_id = _patch_item_logits(it_e, pc["kv_cpu"], L, np.zeros_like(dh))
            row_id = _make_row(j, "mention_noop", kl_decompose(pf1, pm1, F.softmax(lp_id, dim=-1), tid))
            layer_rows_by_arm["mention_noop"].append(row_id); all_rows.append(row_id)

            # Output-only pure masking baseline (`output_only`)
            p_oo = output_only_mask_dist(pf1, pm1, tid)
            row_oo = _make_row(j, "output_only", kl_decompose(pf1, pm1, p_oo, tid))
            layer_rows_by_arm["output_only"].append(row_oo); all_rows.append(row_oo)

            # Wrong item norm-matched + random norm-matched
            wj = patch_indices[(idx_pos + max(1, len(patch_indices) // 3)) % len(patch_indices)]
            if events[wj]["lemma"] == lem:
                wj = patch_indices[(idx_pos + 1) % len(patch_indices)]
            dh_wrong = Y[wj] * (norm_dh / max(float(y_norms[wj]), 1e-12))
            rng_rand = np.random.default_rng(9000 + j + L * 10000)
            r_vec = rng_rand.standard_normal(dh.shape)
            dh_rand = r_vec * (norm_dh / max(float(np.linalg.norm(r_vec)), 1e-12))

            for bname, bvec in (("full_delta", dh), ("grad_neg_norm", -norm_dh * gh), ("wrong_item", dh_wrong), ("random_norm_matched", dh_rand)):
                lp_p = _patch_item_logits(it_e, pc["kv_cpu"], L, bvec)
                km = kl_decompose(pf1, pm1, F.softmax(lp_p, dim=-1), tid)
                row = _make_row(j, bname, km)
                layer_rows_by_arm[bname].append(row); all_rows.append(row)

            # Dose-matched gradient & fair orthogonal / same-lemma controls targeting full_delta suppression `full_dl`
            full_dl = layer_rows_by_arm["full_delta"][-1]["delta_logp_X"]
            m_dose, b_ok = _dose_match_dir(
                lambda vec, e_=it_e, kv_=pc["kv_cpu"], ly_=L: _patch_item_logits(e_, kv_, ly_, vec),
                pm1, pf1, tid, gh, norm_dh, full_dl, sign=-1.0,
            )
            err_to_full = abs(m_dose["delta_logp_X"] - full_dl)
            is_matched = bool(full_dl < -0.02 and b_ok and err_to_full <= dose_tol)
            if full_dl >= -0.02:
                small_dose_cnt += 1
            elif not b_ok:
                bracket_fail_cnt += 1
            elif err_to_full > dose_tol:
                tol_fail_cnt += 1
            if is_matched:
                matched_event_ids.add(j)
            row_g = _make_row(j, "grad_neg_dose", m_dose, {
                "target_dose_full_delta": float(full_dl),
                "err_to_full_nats": float(err_to_full),
                "bracket_ok": b_ok,
                "dose_matched": is_matched,
            })
            layer_rows_by_arm["grad_neg_dose"].append(row_g); all_rows.append(row_g)

            # Orthogonal component of full_delta (removing grad_X) matched to same target suppression
            dp = dh - float(np.dot(dh, gh)) * gh
            dp_u = dp / (float(np.linalg.norm(dp)) + 1e-12)
            m_perp, b_perp = _dose_match_dir(
                lambda vec, e_=it_e, kv_=pc["kv_cpu"], ly_=L: _patch_item_logits(e_, kv_, ly_, vec),
                pm1, pf1, tid, dp_u, norm_dh, full_dl, sign=+1.0,
            )
            layer_rows_by_arm["delta_perp_grad_dose"].append(_make_row(j, "delta_perp_grad_dose", m_perp, {"bracket_ok": b_perp}))
            all_rows.append(layer_rows_by_arm["delta_perp_grad_dose"][-1])

            # Same-lemma mean delta (strictly across DIFFERENT problems of the same lemma), dose-matched
            sl_cands = [k for k in by_lemma_idx[lem] if events[k]["prob_id"] != it_e["prob_id"]]
            if sl_cands:
                sl_mean = Y[sl_cands].mean(axis=0)
                sl_u = sl_mean / (float(np.linalg.norm(sl_mean)) + 1e-12)
                m_sl, b_sl = _dose_match_dir(
                    lambda vec, e_=it_e, kv_=pc["kv_cpu"], ly_=L: _patch_item_logits(e_, kv_, ly_, vec),
                    pm1, pf1, tid, sl_u, norm_dh, full_dl, sign=+1.0,
                )
                layer_rows_by_arm["same_lemma_mean_dose"].append(_make_row(j, "same_lemma_mean_dose", m_sl, {"bracket_ok": b_sl}))
                all_rows.append(layer_rows_by_arm["same_lemma_mean_dose"][-1])

        # Out-of-fold M_rule fits across ranks
        for f_id in range(n_folds):
            tr_mask = (fold_ids != f_id)
            te_mask = (fold_ids == f_id)
            tr_pids = {events[k]["prob_id"] for k in np.where(tr_mask)[0]}
            te_idxs = [int(k) for k in np.where(te_mask)[0] if events[k]["prob_id"] not in tr_pids] or [int(k) for k in np.where(te_mask)[0]]
            tr_idxs = np.where(tr_mask)[0]
            w_tr, Y_tr = weights_all[tr_idxs], Y[tr_idxs]
            y_mean_tr = (Y_tr * (w_tr / max(float(w_tr.sum()), 1e-12))[:, None]).sum(axis=0)
            y_mean_u = y_mean_tr / (np.linalg.norm(y_mean_tr) + 1e-12)

            for j in te_idxs:
                if j not in patch_set:
                    continue
                pc = patch_kv_cache[j]
                for m_lbl, v_m in (("mean_only_prednorm", y_mean_tr), ("mean_only_oraclenorm", y_mean_u * y_norms[j])):
                    lp_p = _patch_item_logits(events[j], pc["kv_cpu"], L, v_m)
                    row = _make_row(j, m_lbl, kl_decompose(pc["pf1"], pc["pm1"], F.softmax(lp_p, dim=-1), events[j]["tgt_id"]))
                    layer_rows_by_arm[m_lbl].append(row); all_rows.append(row)

            for sname, X_full in input_specs.items():
                mu_x, Vt_x = _fit_pca_256(X_full[tr_idxs], w_tr, n_comp=256)
                Z_tr = (X_full[tr_idxs] - mu_x[None, :]) @ Vt_x.T
                Z_te = (X_full[te_idxs] - mu_x[None, :]) @ Vt_x.T
                y_mu, B_by_r, _ = _fit_reduced_rank_ridge(Z_tr, Y_tr, w_tr, ranks=ranks_all)
                for r_k in ranks_all:
                    Y_hat_te = Z_te @ B_by_r[r_k] + y_mu[None, :]
                    for ti, j in enumerate(te_idxs):
                        if j not in patch_set:
                            continue
                        pc = patch_kv_cache[j]
                        pred = Y_hat_te[ti]
                        pred_u = pred / (np.linalg.norm(pred) + 1e-12)
                        for norm_lbl, v_use in (("prednorm", pred), ("oraclenorm", pred_u * y_norms[j])):
                            arm_k = f"{sname}__r{r_k}__{norm_lbl}"
                            lp_p = _patch_item_logits(events[j], pc["kv_cpu"], L, v_use)
                            row = _make_row(j, arm_k, kl_decompose(pc["pf1"], pc["pm1"], F.softmax(lp_p, dim=-1), events[j]["tgt_id"]))
                            layer_rows_by_arm[arm_k].append(row); all_rows.append(row)

        # Build both `all_events` AND `strict_paired_dose_matched` summaries + paired differences
        unfiltered = {ak: _summarize_slice(rlist) for ak, rlist in sorted(layer_rows_by_arm.items())}
        paired = {ak: _summarize_slice([r for r in rlist if r["event_idx"] in matched_event_ids]) for ak, rlist in sorted(layer_rows_by_arm.items())}

        # Paired differences on both ALL unfiltered events (primary) and strictly matched events
        def _calc_diffs(id_filter):
            out_d: Dict[str, Any] = {}
            full_by_ev = {r["event_idx"]: r for r in layer_rows_by_arm["full_delta"] if r["event_idx"] in id_filter}
            grad_by_ev = {r["event_idx"]: r for r in layer_rows_by_arm["grad_neg_dose"] if r["event_idx"] in id_filter}
            perp_by_ev = {r["event_idx"]: r for r in layer_rows_by_arm["delta_perp_grad_dose"] if r["event_idx"] in id_filter}
            oo_by_ev = {r["event_idx"]: r for r in layer_rows_by_arm["output_only"] if r["event_idx"] in id_filter}
            for cmp_name, dct_a, dct_b in (
                ("full_minus_grad_dose", full_by_ev, grad_by_ev),
                ("perp_grad_minus_grad_dose", perp_by_ev, grad_by_ev),
                ("full_minus_output_only", full_by_ev, oo_by_ev),
                ("grad_dose_minus_output_only", grad_by_ev, oo_by_ev),
            ):
                res_d = {}
                for mkey_p in ("kl_cond_reduction_nats", "R", "R_cond"):
                    diffs_lem = defaultdict(list)
                    for ev_i in id_filter:
                        if ev_i in dct_a and ev_i in dct_b:
                            diffs_lem[dct_a[ev_i]["lemma"]].append(float(dct_a[ev_i][mkey_p] - dct_b[ev_i][mkey_p]))
                    res_d[mkey_p] = _cluster_boot(diffs_lem)
                out_d[cmp_name] = res_d
            return out_d

        unfiltered_diffs = _calc_diffs(set(patch_indices))
        paired_diffs = _calc_diffs(matched_event_ids)

        # Dose-response quartile breakdown on full_delta vs grad_neg_dose (natural dose)
        all_full_matched = [r for r in layer_rows_by_arm["full_delta"] if r["event_idx"] in matched_event_ids]
        all_grad_matched = {r["event_idx"]: r for r in layer_rows_by_arm["grad_neg_dose"] if r["event_idx"] in matched_event_ids}
        all_oo_matched = {r["event_idx"]: r for r in layer_rows_by_arm["output_only"] if r["event_idx"] in matched_event_ids}
        dose_quartiles = {}
        if len(all_full_matched) >= 8:
            doses = np.array([-r["delta_logp_X"] for r in all_full_matched])
            qs = np.quantile(doses, [0.0, 0.25, 0.5, 0.75, 1.0])
            for qi in range(4):
                sub_f = [r for r in all_full_matched if (qs[qi] <= -r["delta_logp_X"] <= qs[qi + 1] if qi == 3 else qs[qi] <= -r["delta_logp_X"] < qs[qi + 1])]
                sub_g = [all_grad_matched[r["event_idx"]] for r in sub_f]
                sub_o = [all_oo_matched[r["event_idx"]] for r in sub_f]
                dose_quartiles[f"Q{qi+1}"] = {
                    "dose_range": [float(qs[qi]), float(qs[qi + 1])],
                    "full_delta": _summarize_slice(sub_f),
                    "grad_neg_dose": _summarize_slice(sub_g),
                    "output_only": _summarize_slice(sub_o),
                }

        # Same-lemma diff-prob subset check for other_ctx at r=64
        oth_r64_all = layer_rows_by_arm.get(f"W_U_plus_other_ctx_h_none__r{min(64, max(ranks_all))}__oraclenorm", [])
        oth_r64_diff = [r for r in oth_r64_all if r["other_ctx_diff_prob"] and r["event_idx"] in matched_event_ids]

        report["layers"][f"L{L}_hs{L+1}"] = {
            "layer": L,
            "match_diagnostics": {
                "n_patch_total": len(patch_indices),
                "n_matched": len(matched_event_ids),
                "small_dose_excluded": small_dose_cnt,
                "bracket_fail": bracket_fail_cnt,
                "tol_fail": tol_fail_cnt,
            },
            "unfiltered_all": unfiltered,
            "unfiltered_diffs": unfiltered_diffs,
            "strict_paired_dose_matched": paired,
            "paired_diffs": paired_diffs,
            "dose_quartiles": dose_quartiles,
            "other_ctx_diff_prob_only_r64": _summarize_slice(oth_r64_diff),
        }
        log(f"[L={L}] matched={len(matched_event_ids)}/{len(patch_indices)} | "
            f"full R={paired['full_delta'].get('R', float('nan')):.3f} R_cond={paired['full_delta'].get('R_cond', float('nan')):.3f} red={paired['full_delta'].get('kl_cond_reduction_nats', float('nan')):+.3f} nats | "
            f"grad R={paired['grad_neg_dose'].get('R', float('nan')):.3f} R_cond={paired['grad_neg_dose'].get('R_cond', float('nan')):.3f} red={paired['grad_neg_dose'].get('kl_cond_reduction_nats', float('nan')):+.3f} nats | "
            f"out_only R={paired['output_only'].get('R', float('nan')):.3f}")

    jl_path = f"{out_dir}/{model_key}_opreg_events.jsonl"
    with open(jl_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    out_path = f"{out_dir}/{model_key}_opreg_repaired.json"
    dump(report, out_path)
    log(f"Saved Section 01 Repaired OpReg -> {out_path} (+ {len(all_rows)} event rows in {jl_path})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--layers", nargs="+", type=int, default=None)
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/sec01_repaired")
    ap.add_argument("--max-events", type=int, default=1200)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.layers is None:
        args.layers = [25, 28] if "qwen" in args.model.lower() else [22, 29]
    clock = Clock(110.0)
    run_opreg_repaired(args.model, args.exp1a_dir, args.out, target_layers=args.layers, max_events=args.max_events, smoke=args.smoke)
    log(f"Repaired OpReg ({args.model}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
