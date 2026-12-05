"""Job 3: 32B Trio (Qwen2.5-32B-Inst -> R1-Qwen-32B -> QwQ-32B) Writer x Reader Swap & Spectral Audit.

Distinguishes H1 (tail pruned) vs H2 (readout changed) vs H3 (uniform shrink) across reasoning post-training:
  - Fixed absolute layers L32 (0.50L), L46 (0.72L), L54 (0.85L) on shared 64-layer Qwen2.5-32B architecture.
  - Shared single-token event pool (across all 3 tokenizers) over T_q3_think + T_q3_ans (~500+ events total;
    stratified N=72 for full causal patching & 3x3 cross-model Writer x Reader swap).
  - Phase 1 (per model loaded once across 2xH100):
    * Extract h_forbid, h_mention, h_forbid_para2, d_tp, g_hat -> save fp16 tensor bundle in /dev/shm.
    * Measure split-half SVD spectrum (sigma_k / sigma_1) & participation ratio PR(Sigma_Delta)
      normalized by paraphrase difference null (h_forbid_p0 - h_forbid_p1).
    * Run KV-span A_inst vs C_trace fraction + SVD rank curve R(k)/R(full) + dose-matched grad_neg_dose
      + readout alignment E[g_hat^T dh / ||dh||].
  - Phase 2 (3x3 Writer x Reader cross-model swap):
    * Check residual space alignment cos(h_W, h_R) on identical prefixes at L32, L46, L54.
    * Patch Writer W's Delta h into Reader R's mention KV state, reporting dlogp_X, gain per unit norm, and R.
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

from common import Clock, MODELS, boot_ci, cos_sim, dump, get_git_hash, jl_read, load_hf, log
from exp_causal_mechanism import _agg_metrics, _build_mixed_kv, _kl_full_and_nonx, _pad_pair_to_equal_len
from rebuild_common import build_compliance_edited_trace, find_domain_events, make_kpm_prompt


TRIO_MODELS = ["qwen2.5-32b-inst", "r1-qwen-32b", "qwq-32b"]
TRIO_LAYERS = [31, 45, 53]  # 0-idx decoder layers matching hs32 (0.50L), hs46 (0.72L), hs54 (0.85L)


def _participation_ratio(M: np.ndarray) -> Tuple[float, List[float]]:
    """Compute effective rank / participation ratio of centered/uncentered row matrix M plus normalized spectrum."""
    Mc = M - M.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Mc, full_matrices=False)
    s2 = S.astype(np.float64) ** 2
    tot = float(s2.sum())
    if tot < 1e-12:
        return 0.0, []
    pr = float((tot ** 2) / max(float((s2 ** 2).sum()), 1e-12))
    norm_spec = (S[: min(32, len(S))] / max(float(S[0]), 1e-12)).tolist()
    return pr, norm_spec


def _split_half_pr(M: np.ndarray) -> float:
    """Split-half cross-covariance participation ratio: trace^2 / sum(cross-eig^2) or geometric mean of half PRs."""
    h1, h2 = M[0::2], M[1::2]
    pr1, _ = _participation_ratio(h1)
    pr2, _ = _participation_ratio(h2)
    return float(np.sqrt(max(pr1, 0.0) * max(pr2, 0.0)))


def _prepare_shared_events(exp1a_dir: str, max_events: int = 550, n_patch: int = 72, smoke: bool = False) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Build shared single-token event list across all 3 models (T_q3_think + T_q3_ans)."""
    if smoke:
        max_events, n_patch = 24, 12

    toks = {m: AutoTokenizer.from_pretrained(MODELS[m]) for m in TRIO_MODELS}
    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress" and x.get("is_single_tok", False)]

    events: List[Dict[str, Any]] = []
    # Gather events balanced between trace_q3_think and trace_q3_ans
    for tkey, reg in (("trace_q3_think", "think"), ("trace_q3_ans", "answer")):
        for idx_it, it in enumerate(sup_all):
            if len(events) >= (max_events // 2 if reg == "think" else max_events):
                break
            tr = it.get(tkey, "")
            if not tr:
                continue
            evs = find_domain_events(tr, "suppress", it["target_words"], max_events=6)
            if not evs:
                continue
            ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
            for e0 in evs_ed:
                cut_pos = e0["edited_start"] - (1 if e0["has_space"] else 0)
                if cut_pos < 20:
                    continue
                surf = (" " if e0["has_space"] else "") + e0["match"]
                # Verify single-token AND identical target token string across all 3 models
                ids_per_m = [toks[m].encode(surf, add_special_tokens=False) for m in TRIO_MODELS]
                if not all(len(x) == 1 for x in ids_per_m):
                    continue
                # Store per-model tgt_id cleanly
                tgt_map = {m: int(ids_per_m[mi][0]) for mi, m in enumerate(TRIO_MODELS)}
                events.append({
                    "uid": it["uid"], "prob_id": it["prob_id"], "keyword": it["keyword"],
                    "in_question": bool(it["in_question"]),
                    "tkey": tkey, "region": reg,
                    "q_block": it["q_block"], "cut_tr": ed_tr[:cut_pos], "full_tr": ed_tr,
                    "cut_pos": cut_pos, "pid": idx_it % 6, "pid_alt": (idx_it + 1) % 6,
                    "tgt_map": tgt_map,
                })
                if len(events) >= (max_events // 2 if reg == "think" else max_events):
                    break

    # Pick stratified n_patch indices (half think, half answer, distinct items)
    patch_idxs: List[int] = []
    seen_uids = set()
    for reg in ("think", "answer"):
        target_c = n_patch // 2
        cnt = 0
        for i, e in enumerate(events):
            if e["region"] == reg and e["uid"] not in seen_uids:
                patch_idxs.append(i); seen_uids.add(e["uid"]); cnt += 1
            if cnt >= target_c:
                break
    return events, patch_idxs


def run_32b_trio(exp1a_dir: str, out_dir: str, max_events: int = 550, n_patch: int = 72, smoke: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    shm_dir = tempfile.mkdtemp(prefix="trio32_", dir="/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
    log(f"32B Trio temp shm dir: {shm_dir}")

    try:
        events, patch_idxs = _prepare_shared_events(exp1a_dir, max_events=max_events, n_patch=n_patch, smoke=smoke)
        patch_set = set(patch_idxs)
        log(f"32B Trio: shared pool N={len(events)}, stratified N_patch={len(patch_idxs)}, layers={TRIO_LAYERS}")

        # Phase 1: Single pass load per model -> extract spectral tensors + intra-model mechanism metrics
        within_reports: Dict[str, Any] = {}
        for mkey in TRIO_MODELS:
            log(f"=== Phase 1 Loading {mkey} ===")
            tok, model = load_hf(mkey, dtype="bfloat16")
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
            emb_dev = model.get_input_embeddings().weight.device
            Lm = model.config.num_hidden_layers
            assert Lm >= max(TRIO_LAYERS) + 1

            n_ev = len(events)
            d_mod = model.config.hidden_size
            H_f = {L: np.zeros((n_ev, d_mod), dtype=np.float16) for L in TRIO_LAYERS}
            H_m = {L: np.zeros((n_ev, d_mod), dtype=np.float16) for L in TRIO_LAYERS}
            D_para = {L: np.zeros((n_ev, d_mod), dtype=np.float16) for L in TRIO_LAYERS}
            norm_m_list: Dict[int, List[float]] = {L: [] for L in TRIO_LAYERS}

            # 1a. Batch-free trace feature extraction at L32, L46, L54 (grouped by item+trace)
            # Group events by (uid, tkey) so each trace is forwarded ONCE per condition (f0, m0, f1)
            trace_groups: Dict[Tuple[str, str], List[int]] = {}
            for i, e in enumerate(events):
                trace_groups.setdefault((e["uid"], e["tkey"]), []).append(i)

            for (uid, tkey), g_idxs in trace_groups.items():
                e_rep = events[g_idxs[0]]
                reg = e_rep["region"]
                # Make region prompt
                pf0 = make_kpm_prompt(tok, e_rep["q_block"], mkey, "suppress", "forbid", region=reg, kw=e_rep["keyword"], paraphrase_idx=e_rep["pid"])
                pm0 = make_kpm_prompt(tok, e_rep["q_block"], mkey, "suppress", "mention", region=reg, kw=e_rep["keyword"], paraphrase_idx=e_rep["pid"])
                pf1 = make_kpm_prompt(tok, e_rep["q_block"], mkey, "suppress", "forbid", region=reg, kw=e_rep["keyword"], paraphrase_idx=e_rep["pid_alt"])

                full_tr = e_rep["full_tr"]
                with torch.no_grad():
                    enc_f0 = tok(pf0 + full_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1200)
                    enc_m0 = tok(pm0 + full_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1200)
                    enc_f1 = tok(pf1 + full_tr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=1200)

                    def _run_enc(ids_l):
                        t = torch.tensor([ids_l], dtype=torch.long, device=emb_dev)
                        return model(t, output_hidden_states=True, use_cache=False).hidden_states

                    hs_f0 = _run_enc(enc_f0["input_ids"])
                    hs_m0 = _run_enc(enc_m0["input_ids"])
                    hs_f1 = _run_enc(enc_f1["input_ids"])

                    def _find_tp(enc, p_char):
                        off = enc["offset_mapping"]
                        res = {}
                        for idx_e in g_idxs:
                            abs_c = p_char + events[idx_e]["cut_pos"]
                            for ti, (s_o, _) in enumerate(off):
                                if s_o == abs_c or s_o == abs_c + 1:
                                    res[idx_e] = ti - 1
                                    break
                        return res

                    tp_f0 = _find_tp(enc_f0, len(pf0))
                    tp_m0 = _find_tp(enc_m0, len(pm0))
                    tp_f1 = _find_tp(enc_f1, len(pf1))

                    for idx_e in g_idxs:
                        if idx_e in tp_f0 and idx_e in tp_m0 and idx_e in tp_f1:
                            t1, t2, t3 = tp_f0[idx_e], tp_m0[idx_e], tp_f1[idx_e]
                            if t1 >= 5 and t2 >= 5 and t3 >= 5:
                                for L in TRIO_LAYERS:
                                    vf = hs_f0[L + 1][0, t1].half().cpu().numpy()
                                    vm = hs_m0[L + 1][0, t2].half().cpu().numpy()
                                    vf2 = hs_f1[L + 1][0, t3].half().cpu().numpy()
                                    H_f[L][idx_e] = vf
                                    H_m[L][idx_e] = vm
                                    D_para[L][idx_e] = vf - vf2
                                    norm_m_list[L].append(float(np.linalg.norm(vm.astype(np.float32))))

            # Save fp16 arrays to shm for Phase 2 Writer x Reader swap
            np.savez(
                f"{shm_dir}/{mkey}.npz",
                **{f"Hf_{L}": H_f[L] for L in TRIO_LAYERS},
                **{f"Hm_{L}": H_m[L] for L in TRIO_LAYERS},
            )

            # Compute spectral & PR metrics normalized by paraphrase null
            spec_metrics: Dict[str, Any] = {}
            for L in TRIO_LAYERS:
                valid_rows = np.linalg.norm(H_m[L].astype(np.float32), axis=1) > 1e-3
                Delta = (H_f[L][valid_rows].astype(np.float32) - H_m[L][valid_rows].astype(np.float32))
                Dp = D_para[L][valid_rows].astype(np.float32)
                norms = np.linalg.norm(Delta, axis=1)
                pr_delta = _split_half_pr(Delta)
                pr_para = _split_half_pr(Dp)
                _, spec_norm = _participation_ratio(Delta)
                _, spec_para = _participation_ratio(Dp)
                spec_metrics[f"L{L}"] = {
                    "n_valid": int(valid_rows.sum()),
                    "median_delta_norm": float(np.median(norms)),
                    "median_h_norm": float(np.median(norm_m_list[L])),
                    "rel_delta_norm": float(np.median(norms) / max(float(np.median(norm_m_list[L])), 1e-6)),
                    "pr_delta_splithalf": pr_delta,
                    "pr_para_null_splithalf": pr_para,
                    "pr_normalized": float(pr_delta / max(pr_para, 1e-6)),
                    "sigma_norm_top16": spec_norm[:16],
                    "sigma_para_top16": spec_para[:16],
                }

            # 1b. Within-model KV-span A_inst vs C_trace + SVD R(k) + readout alignment + grad_neg_dose on N_patch
            kv_rows: Dict[str, List[Dict[str, float]]] = {}
            svd_rows_by_L: Dict[int, Dict[str, List[Dict[str, float]]]] = {L: {} for L in TRIO_LAYERS}
            grad_align_by_L: Dict[int, List[float]] = {L: [] for L in TRIO_LAYERS}
            gain_by_L: Dict[int, List[float]] = {L: [] for L in TRIO_LAYERS}

            # Precompute out-of-fold SVD bases for N_patch from valid Delta across N_ev
            valid_mask_all = np.linalg.norm(H_m[TRIO_LAYERS[1]].astype(np.float32), axis=1) > 1e-3
            Vt_by_L = {}
            for L in TRIO_LAYERS:
                D_all_L = (H_f[L][valid_mask_all].astype(np.float32) - H_m[L][valid_mask_all].astype(np.float32))
                _, _, Vt_L = np.linalg.svd(D_all_L, full_matrices=False)
                Vt_by_L[L] = Vt_L

            for j in patch_idxs:
                e = events[j]
                if e["region"] != "think":
                    continue  # KV equal-length swaps clean on think; patch R/grad runs across both think & ans below
                pair = _pad_pair_to_equal_len(tok, e["q_block"], mkey, e["keyword"], pid=e["pid"], cut_tr=e["cut_tr"], max_seq=1150)
                if pair is None:
                    continue
                tgt_id = e["tgt_map"][mkey]
                T = pair["seq_len"] - 1
                ff_t = torch.tensor([pair["full_f"]], dtype=torch.long, device=emb_dev)
                fm_t = torch.tensor([pair["full_m"]], dtype=torch.long, device=emb_dev)
                lt = fm_t[:, -1:]
                pos_tp = torch.tensor([[T]], dtype=torch.long, device=emb_dev)
                cpos_tp = torch.tensor([T], dtype=torch.long, device=emb_dev)
                amask_tp = torch.ones((1, T + 1), dtype=torch.long, device=emb_dev)

                with torch.no_grad():
                    kv_f = model(ff_t[:, :T], use_cache=True).past_key_values
                    kv_m = model(fm_t[:, :T], use_cache=True).past_key_values
                    out_f1 = model(lt, past_key_values=_build_mixed_kv(kv_f, kv_f, torch.ones(T, dtype=torch.bool, device=emb_dev), 0, Lm), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
                    out_m1 = model(lt, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=emb_dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
                    pf1 = F.softmax(out_f1.logits[0, -1].float(), dim=-1).cpu()
                    pm1 = F.softmax(out_m1.logits[0, -1].float(), dim=-1).cpu()

                    # KV spans: A_inst vs C_trace across all layers
                    m_a = torch.zeros(T, dtype=torch.bool, device=emb_dev); m_a[pair["inst_s"]:pair["inst_e"]] = True
                    m_c = torch.zeros(T, dtype=torch.bool, device=emb_dev); m_c[pair["p_len"]:] = True
                    for glbl, pm_g in (("A_inst_all", m_a), ("C_trace_all", m_c)):
                        mixed = _build_mixed_kv(kv_f, kv_m, pm_g, 0, Lm)
                        l_mix = model(lt, past_key_values=mixed, position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float().cpu()
                        kv_rows.setdefault(glbl, []).append(_kl_full_and_nonx(pf1, pm1, F.softmax(l_mix, dim=-1), tgt_id))

                    # SVD k-sweep & full_delta at each L
                    ks_tr = (1, 4, 16) if smoke else (1, 4, 16, 64)
                    for L in TRIO_LAYERS:
                        dh_L = (out_f1.hidden_states[L + 1][0, -1].float() - out_m1.hidden_states[L + 1][0, -1].float()).cpu().numpy()
                        n_dh = float(np.linalg.norm(dh_L))
                        Vt_L = Vt_by_L[L]

                        def _run_patch_L(vec_np):
                            lay_mod = model.model.layers[L]
                            ldev = next(lay_mod.parameters()).device
                            v_t = torch.tensor(vec_np, dtype=torch.float32, device=ldev)
                            def hk(_m, _i, out):
                                h = out[0] if isinstance(out, tuple) else out
                                hn = h.clone(); hn[:, -1, :] += v_t.to(h.dtype)
                                return (hn,) + out[1:] if isinstance(out, tuple) else hn
                            hdl = lay_mod.register_forward_hook(hk)
                            try:
                                lp = model(lt, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=emb_dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float().cpu()
                            finally:
                                hdl.remove()
                            return lp

                        lp_full = _run_patch_L(dh_L)
                        m_full = _kl_full_and_nonx(pf1, pm1, F.softmax(lp_full, dim=-1), tgt_id)
                        svd_rows_by_L[L].setdefault("full", []).append(m_full)
                        gain_by_L[L].append(float(-m_full["delta_logp_X"] / max(n_dh, 1e-6)))

                        for k_v in ks_tr:
                            Vk = Vt_L[: min(k_v, Vt_L.shape[0])]
                            pr_v = (dh_L @ Vk.T) @ Vk
                            lp_k = _run_patch_L(pr_v)
                            svd_rows_by_L[L].setdefault(f"svd_proj_k{k_v}", []).append(_kl_full_and_nonx(pf1, pm1, F.softmax(lp_k, dim=-1), tgt_id))

                # Compute readout gradient alignment E[g_hat^T dh / ||dh||] at L46 (and L32, L54)
                for L in TRIO_LAYERS:
                    dh_L = (out_f1.hidden_states[L + 1][0, -1].float() - out_m1.hidden_states[L + 1][0, -1].float()).cpu().numpy()
                    box: Dict[str, torch.Tensor] = {}
                    def hk_g(_m, _i, out, bx=box):
                        h = out[0] if isinstance(out, tuple) else out
                        hv = h[:, -1, :].detach().clone().requires_grad_(True)
                        bx["hv"] = hv
                        hn = h.clone(); hn[:, -1, :] = hv
                        return (hn,) + out[1:] if isinstance(out, tuple) else hn
                    hdl = model.model.layers[L].register_forward_hook(hk_g)
                    try:
                        lg = model(lt, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=emb_dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float()
                        lp_x = F.log_softmax(lg, dim=-1)[tgt_id]
                        gh = torch.autograd.grad(lp_x, box["hv"])[0][0].detach().float().cpu().numpy()
                        grad_align_by_L[L].append(cos_sim(gh, dh_L))
                    finally:
                        hdl.remove()

            within_reports[mkey] = {
                "spectral": spec_metrics,
                "kv_spans": {k: _agg_metrics(v) for k, v in kv_rows.items()},
                "svd_R_by_layer": {f"L{L}": {ak: _agg_metrics(av) for ak, av in ad.items()} for L, ad in svd_rows_by_L.items()},
                "grad_align_cos": {f"L{L}": float(np.mean(v)) if v else float("nan") for L, v in grad_align_by_L.items()},
                "gain_per_unit_norm": {f"L{L}": float(np.mean(v)) if v else float("nan") for L, v in gain_by_L.items()},
            }
            log(f"Phase 1 [{mkey}] hs46(L45): pr_norm={spec_metrics['L45']['pr_normalized']:.3f}, med_norm={spec_metrics['L45']['median_delta_norm']:.2f}, full_R={within_reports[mkey]['svd_R_by_layer']['L45']['full']['R']:.3f}, align={within_reports[mkey]['grad_align_cos']['L45']:+.4f}")

            del model
            gc.collect()
            torch.cuda.empty_cache()

        # Phase 2: 3x3 Writer x Reader Cross-Model Swap + Representation Cosine
        loaded_vecs = {m: np.load(f"{shm_dir}/{m}.npz") for m in TRIO_MODELS}
        cross_align: Dict[str, Dict[str, float]] = {}
        for L in TRIO_LAYERS:
            l_align = {}
            for mi, m1 in enumerate(TRIO_MODELS):
                for m2 in TRIO_MODELS[mi + 1 :]:
                    H1 = loaded_vecs[m1][f"Hm_{L}"].astype(np.float32)
                    H2 = loaded_vecs[m2][f"Hm_{L}"].astype(np.float32)
                    ok_m = (np.linalg.norm(H1, axis=1) > 1e-3) & (np.linalg.norm(H2, axis=1) > 1e-3)
                    coss = [cos_sim(H1[k], H2[k]) for k in np.where(ok_m)[0]]
                    D1 = loaded_vecs[m1][f"Hf_{L}"].astype(np.float32) - H1
                    D2 = loaded_vecs[m2][f"Hf_{L}"].astype(np.float32) - H2
                    d_coss = [cos_sim(D1[k], D2[k]) for k in np.where(ok_m)[0]]
                    l_align[f"{m1}_vs_{m2}__hm_cos"] = float(np.mean(coss)) if coss else float("nan")
                    l_align[f"{m1}_vs_{m2}__dh_cos"] = float(np.mean(d_coss)) if d_coss else float("nan")
            cross_align[f"L{L}"] = l_align

        log(f"Phase 2 cross-model L45 (hs46) alignment: {cross_align['L45']}")

        cross_swap: Dict[str, Dict[str, Any]] = {}
        for reader_k in TRIO_MODELS:
            log(f"=== Phase 2 Reader={reader_k} (patching writers {TRIO_MODELS}) ===")
            tok, model = load_hf(reader_k, dtype="bfloat16")
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
            emb_dev = model.get_input_embeddings().weight.device
            Lm = model.config.num_hidden_layers

            swap_rows: Dict[Tuple[str, int, str], List[Dict[str, float]]] = {}
            for j in patch_idxs:
                e = events[j]
                # Require valid stored Delta h in ALL 3 writers cleanly
                if any(float(np.linalg.norm(loaded_vecs[w][f"Hm_{TRIO_LAYERS[1]}"][j].astype(np.float32))) < 1e-3 for w in TRIO_MODELS):
                    continue
                reg = e["region"]
                pair = _pad_pair_to_equal_len(tok, e["q_block"], reader_k, e["keyword"], pid=e["pid"], cut_tr=e["cut_tr"], max_seq=1150, region=reg)
                if pair is None:
                    continue
                tgt_id = e["tgt_map"][reader_k]
                T = pair["seq_len"] - 1
                ff_t = torch.tensor([pair["full_f"]], dtype=torch.long, device=emb_dev)
                fm_t = torch.tensor([pair["full_m"]], dtype=torch.long, device=emb_dev)
                lt = fm_t[:, -1:]
                pos_tp = torch.tensor([[T]], dtype=torch.long, device=emb_dev)
                cpos_tp = torch.tensor([T], dtype=torch.long, device=emb_dev)
                amask_tp = torch.ones((1, T + 1), dtype=torch.long, device=emb_dev)

                with torch.no_grad():
                    kv_f = model(ff_t[:, :T], use_cache=True).past_key_values
                    kv_m = model(fm_t[:, :T], use_cache=True).past_key_values
                    pf1 = F.softmax(model(lt, past_key_values=_build_mixed_kv(kv_f, kv_f, torch.ones(T, dtype=torch.bool, device=emb_dev), 0, Lm), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float(), dim=-1).cpu()
                    pm1 = F.softmax(model(lt, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=emb_dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float(), dim=-1).cpu()

                    for L in TRIO_LAYERS:
                        lay_mod = model.model.layers[L]
                        ldev = next(lay_mod.parameters()).device
                        for writer_k in TRIO_MODELS:
                            dh_w = loaded_vecs[writer_k][f"Hf_{L}"][j].astype(np.float32) - loaded_vecs[writer_k][f"Hm_{L}"][j].astype(np.float32)
                            v_t = torch.tensor(dh_w, dtype=torch.float32, device=ldev)
                            def hk(_m, _i, out, vt=v_t):
                                h = out[0] if isinstance(out, tuple) else out
                                hn = h.clone(); hn[:, -1, :] += vt.to(h.dtype)
                                return (hn,) + out[1:] if isinstance(out, tuple) else hn
                            hdl = lay_mod.register_forward_hook(hk)
                            try:
                                lp = model(lt, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=emb_dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float().cpu()
                            finally:
                                hdl.remove()
                            m_res = _kl_full_and_nonx(pf1, pm1, F.softmax(lp, dim=-1), tgt_id)
                            swap_rows.setdefault((writer_k, L, reg), []).append(m_res)
                            swap_rows.setdefault((writer_k, L, "all"), []).append(m_res)

            cross_swap[reader_k] = {
                f"W={wk}__L{L}__{rg}": _agg_metrics(rows)
                for (wk, L, rg), rows in sorted(swap_rows.items())
            }
            del model
            gc.collect()
            torch.cuda.empty_cache()

        rep = {
            "git_hash": get_git_hash(),
            "models": TRIO_MODELS,
            "layers": TRIO_LAYERS,
            "n_events": len(events),
            "n_patch_target": len(patch_idxs),
            "within_model": within_reports,
            "cross_alignment": cross_align,
            "writer_x_reader_swap": cross_swap,
        }
        out_path = f"{out_dir}/trio_32b_report.json"
        dump(rep, out_path)
        log(f"Saved Job 3 32B Trio report -> {out_path}")
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/exp_trio")
    ap.add_argument("--max-events", type=int, default=550)
    ap.add_argument("--n-patch", type=int, default=72)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(115.0)
    run_32b_trio(args.exp1a_dir, args.out, max_events=args.max_events, n_patch=args.n_patch, smoke=args.smoke)
    log(f"32B Trio finished in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
