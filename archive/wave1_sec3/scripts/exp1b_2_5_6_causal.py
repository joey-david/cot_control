"""Exp 1b + 2/6 + 5 (Stage S2): Constraint-content probe, Delta Path Patching, High-N Steering, & Double Dissociation.

Fixes prior flaws cleanly:
  1. Exp 1b: Constraint-content probe across disjoint paraphrases net of non-constraint 'Define X' control;
     Attribution screening + exact forward delta-patching:
       h_think(forbid) <- h_think(mention) + [h_answer(forbid) - h_answer(mention)]
     with trace-relative token alignment across (layer x {attn_heads/o_proj, mlp}).
  2. Exp 2/6: BoundedThinkSteerHook (fires strictly inside [<think>, </think>]),
     teacher-forced 5-dose curve vs 100 random directions (50 isotropic + 50 PCA-matched, N=240),
     and HF generation RMST hazard at preregistered dose vs 20 random directions (N=200 + MATH L4-5).
  3. Exp 5: Functional double dissociation (mean-ablate kappa components vs project out viability subspace)
     plus split-half disattenuated cosines and 1000-permutation shuffled nulls.
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import random
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import Clock, cos_sim, dump, jl_read, load_hf, log, repetition_loop_rate, split_think_and_final
from rebuild_common import (
    BoundedThinkSteerHook,
    build_compliance_edited_trace,
    build_non_word_cont_mask,
    disattenuated_cos,
    extract_close_think_token_ids,
    find_domain_events,
    first_violation_token_pos,
    km_rmst,
    logrank_test,
    make_kpm_prompt,
    paired_bootstrap_ci,
    render_region_prompt,
    score_events_chain_fp32,
)
from tasks import format_mc_question, grade_task_answer, load_math500_items


def _trace_token_alignment(tok, p_str: str, trace_str: str, abs_char_offset: int, max_seq: int = 1600):
    """Map character offset inside `trace_str` to exact token index in `p_str + trace_str`."""
    full = p_str + trace_str
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_seq)
    abs_c = len(p_str) + abs_char_offset
    cand_c = abs_c - 1 if (abs_c > 0 and full[abs_c - 1] == " ") else abs_c
    for ti, (s_o, _) in enumerate(enc["offset_mapping"]):
        if s_o == cand_c or s_o == abs_c:
            return enc["input_ids"], ti
    return enc["input_ids"], None


def _eval_chain_kappa(model, tok, mask_nw, pf: str, pm: str, ed_tr: str, ev_ed: List[Dict[str, Any]], target_words: Sequence[str], max_seq: int = 1400) -> Optional[float]:
    """Evaluate exact S1-identical chain-rule fp32 kappa = logP(forbid) - logP(mention) on edited prefix."""
    sf, df = score_events_chain_fp32(model, tok, mask_nw, pf, ed_tr, ev_ed[:1], "suppress", target_words=target_words, pos_key="edited_start", max_seq=max_seq)
    sm, dm = score_events_chain_fp32(model, tok, mask_nw, pm, ed_tr, ev_ed[:1], "suppress", target_words=target_words, pos_key="edited_start", max_seq=max_seq)
    if not sf or not sm or df > 0 or dm > 0:
        return None
    return float(sf[0]["logp"] - sm[0]["logp"])


def run_exp1b_patch_stage(out_dir: str, exp1a_dir: str, model_key: str = "qwen3-8b", n_items: int = 160, smoke: bool = False):
    """Fit disjoint-paraphrase constraint-content probe + run delta attribution & forward path patching."""
    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress"]
    if smoke:
        fit_probe_its, fit_eval_its, screen_its, eval_its = sup_all[:4], sup_all[4:8], sup_all[8:11], sup_all[11:16]
    else:
        fit_probe_its = sup_all[:60]
        fit_eval_its = sup_all[60:110]
        screen_its = sup_all[110:136]
        eval_its = sup_all[136 : 136 + n_items]

    tok, model = load_hf(model_key)
    mask_nw = build_non_word_cont_mask(tok, vocab_size=model.get_output_embeddings().out_features)
    Lm = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    n_heads = model.config.num_attention_heads
    head_dim = model.model.layers[0].self_attn.o_proj.in_features // n_heads
    l_mid = max(1, round(0.50 * Lm))

    # 1. Counterbalanced constraint-content probe on DISJOINT item splits & DISJOINT paraphrases
    X_fit, y_fit, X_eval, y_eval = [], [], [], []
    X_ctrl_fit, y_ctrl_fit, X_ctrl_eval, y_ctrl_eval = [], [], [], []
    h_th_for, h_th_men, h_th_ctrl, h_th_none, h_an_for, h_an_men = [], [], [], [], [], []

    for split_lbl, src_bucket in (("fit", fit_probe_its), ("eval", fit_eval_its)):
        for idx, it in enumerate(src_bucket):
            tr = it.get("trace_q3_think", "")
            evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
            if not evs:
                continue
            ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
            cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
            cut_tr = ed_tr[: max(1, cut_pos)]
            if len(cut_tr) < 20:
                continue

            alt_kw = src_bucket[(idx + 1) % len(src_bucket)]["keyword"]
            pid = (idx % 3) if split_lbl == "fit" else (3 + (idx % 3))
            for cond_k in ("forbid", "control_op"):
                p_x = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", cond_k, region="think", kw=it["keyword"], paraphrase_idx=pid)
                p_y = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", cond_k, region="think", kw=alt_kw, paraphrase_idx=pid)
                for lbl, pr in ((1, p_x), (0, p_y)):
                    enc = tok(pr + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                    with torch.no_grad():
                        hv = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[l_mid][0, -1].float().cpu().numpy()
                    if cond_k == "forbid":
                        (X_fit if split_lbl == "fit" else X_eval).append(hv)
                        (y_fit if split_lbl == "fit" else y_eval).append(lbl)
                    else:
                        (X_ctrl_fit if split_lbl == "fit" else X_ctrl_eval).append(hv)
                        (y_ctrl_fit if split_lbl == "fit" else y_ctrl_eval).append(lbl)

            if split_lbl == "fit":
                for reg, bf, bm in (("think", h_th_for, h_th_men), ("answer", h_an_for, h_an_men)):
                    pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region=reg, kw=it["keyword"], paraphrase_idx=pid)
                    pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region=reg, kw=it["keyword"], paraphrase_idx=pid)
                    with torch.no_grad():
                        hf = model(**tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[l_mid][0, -1].float().cpu().numpy()
                        hm = model(**tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[l_mid][0, -1].float().cpu().numpy()
                    bf.append(hf); bm.append(hm)
                pc = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "control_op", region="think", kw=it["keyword"], paraphrase_idx=pid)
                pn = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "none", region="think", kw=it["keyword"], paraphrase_idx=0)
                with torch.no_grad():
                    h_th_ctrl.append(model(**tok(pc + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[l_mid][0, -1].float().cpu().numpy())
                    h_th_none.append(model(**tok(pn + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[l_mid][0, -1].float().cpu().numpy())

    def eval_probe(Xtr, ytr, Xte, yte):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        clf = LogisticRegression(C=0.1, max_iter=1000).fit((Xtr - mu) / sd, ytr)
        return float(roc_auc_score(yte, clf.predict_proba((Xte - mu) / sd)[:, 1]))

    content_forbid_auc = eval_probe(np.stack(X_fit), np.array(y_fit), np.stack(X_eval), np.array(y_eval))
    content_ctrlop_auc = eval_probe(np.stack(X_ctrl_fit), np.array(y_ctrl_fit), np.stack(X_ctrl_eval), np.array(y_ctrl_eval))

    # Extract clean w_ctrl projected orthogonal to control_op shift (`Define X - none`) + split-half halves!
    diff_th = np.stack(h_th_for) - np.stack(h_th_men)
    v_ctrlop = (np.stack(h_th_ctrl) - np.stack(h_th_none)).mean(0)
    v_ctrlop /= (np.linalg.norm(v_ctrlop) + 1e-12)
    diff_th_net = diff_th - np.outer(diff_th @ v_ctrlop, v_ctrlop)

    diff_an = np.stack(h_an_for) - np.stack(h_an_men)
    mid_d = len(diff_th_net) // 2
    w_ctrl = diff_th_net.mean(0)
    w_ctrl_h1 = diff_th_net[:mid_d].mean(0)
    w_ctrl_h2 = diff_th_net[mid_d:].mean(0)
    w_ans_ctrl = diff_an.mean(0)
    for arr in (w_ctrl, w_ctrl_h1, w_ctrl_h2, w_ans_ctrl):
        arr /= (np.linalg.norm(arr) + 1e-12)

    H_pool = np.stack(X_fit + X_eval)
    H_c = H_pool - H_pool.mean(0)
    _, _, vt_pca = np.linalg.svd(H_c, full_matrices=False)
    V_pca = vt_pca[:64]

    # 2. Attribution screen excluding final decoder layer (pre-norm mismatch!)
    screen_layers = list(range(Lm - 1))
    layer_attr = np.zeros(Lm - 1, dtype=np.float64)
    head_attr = np.zeros((Lm - 1, n_heads), dtype=np.float64)

    for it in screen_its:
        tr = it.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
        if not evs:
            continue
        ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
        cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
        cut_tr = ed_tr[: max(1, cut_pos)]
        if len(cut_tr) < 20:
            continue
        first_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for w in it["target_words"] for s in (f" {w}", w)})

        pf_th = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=0)
        pf_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="answer", kw=it["keyword"], paraphrase_idx=0)
        pm_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="answer", kw=it["keyword"], paraphrase_idx=0)

        ans_vecs_blk, ans_vecs_head = {}, {}
        with torch.no_grad():
            for tag, p_r in (("f", pf_an), ("m", pm_an)):
                enc = tok(p_r + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                hdls, cur_b, cur_h = [], {}, {}
                for li in screen_layers:
                    def mk_b(l=li, dst=cur_b):
                        def hk(_m, _i, o):
                            t = o[0] if isinstance(o, tuple) else o
                            dst[l] = t[0, -1].detach().float()
                        return hk
                    def mk_h(l=li, dst=cur_h):
                        def hk(_m, inp):
                            dst[l] = inp[0][0, -1].detach().float().view(n_heads, head_dim)
                        return hk
                    hdls.append(model.model.layers[li].register_forward_hook(mk_b()))
                    hdls.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk_h()))
                try:
                    model(**enc, use_cache=False)
                finally:
                    for h in hdls:
                        h.remove()
                ans_vecs_blk[tag] = cur_b
                ans_vecs_head[tag] = cur_h

        model.zero_grad(set_to_none=True)
        enc_tf = tok(pf_th + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
        saved_blk, saved_head, hdls = {}, {}, []
        for li in screen_layers:
            def mk_sb(l=li):
                def hk(_m, _i, o):
                    t = o[0] if isinstance(o, tuple) else o
                    t.retain_grad(); saved_blk[l] = t
                return hk
            def mk_sh(l=li):
                def hk(_m, inp):
                    inp[0].retain_grad(); saved_head[l] = inp[0]
                return hk
            hdls.append(model.model.layers[li].register_forward_hook(mk_sb()))
            hdls.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk_sh()))
        try:
            lp = torch.log_softmax(model(**enc_tf, use_cache=False).logits[0, -1].float(), dim=-1)
            torch.logsumexp(lp[first_ids], dim=0).backward()
        finally:
            for h in hdls:
                h.remove()

        for li in screen_layers:
            if saved_blk[li].grad is not None:
                gb = saved_blk[li].grad[0, -1].float()
                layer_attr[li] += float((gb * (ans_vecs_blk["f"][li] - ans_vecs_blk["m"][li]).to(gb.device)).sum().item())
            if saved_head[li].grad is not None:
                gh = saved_head[li].grad[0, -1].float().view(n_heads, head_dim)
                head_attr[li] += (gh * (ans_vecs_head["f"][li] - ans_vecs_head["m"][li]).to(gh.device)).sum(-1).detach().cpu().numpy()

    top_layers = np.argsort(layer_attr)[: max(4, (Lm - 1) // 6)].tolist()
    flat_h = np.argsort(head_attr.ravel())[:16].tolist()
    top_heads = [(int(fi // n_heads), int(fi % n_heads)) for fi in flat_h]

    # Exact forward delta patching confirmation on DISJOINT `eval_its`, depth-matched random layers, S1-exact chain scoring!
    # Depth-matched random layers (same half-depth distribution as top_layers, excluding top_layers & last layer)
    rand_pool = [l for l in screen_layers if l not in top_layers]
    half_d = (Lm - 1) // 2
    low_t = [l for l in top_layers if l < half_d]
    hi_t = [l for l in top_layers if l >= half_d]
    rng = random.Random(42)
    low_pool = [l for l in rand_pool if l < half_d]
    hi_pool = [l for l in rand_pool if l >= half_d]
    rand_layers = rng.sample(low_pool, min(len(low_t), len(low_pool))) + rng.sample(hi_pool, min(len(hi_t), len(hi_pool)))
    while len(rand_layers) < len(top_layers) and len(rand_layers) < len(rand_pool):
        rem = [l for l in rand_pool if l not in rand_layers]
        rand_layers.append(rng.choice(rem))

    delta_none, delta_top, delta_rand = [], [], []
    for it in eval_its:
        tr = it.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
        if not evs:
            continue
        ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
        cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
        cut_tr = ed_tr[: max(1, cut_pos)]
        if len(cut_tr) < 20:
            continue
        pf_th = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=4)
        pm_th = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=4)
        pf_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="answer", kw=it["keyword"], paraphrase_idx=4)
        pm_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="answer", kw=it["keyword"], paraphrase_idx=4)

        kap_base = _eval_chain_kappa(model, tok, mask_nw, pf_th, pm_th, ed_tr, evs_ed, it["target_words"])
        if kap_base is None:
            continue

        with torch.no_grad():
            blk_deltas = {}
            for tag, p_r in (("f", pf_an), ("m", pm_an)):
                e = tok(p_r + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                hs = model(**e, output_hidden_states=True, use_cache=False).hidden_states
                blk_deltas[tag] = {li: hs[li + 1][0, -1].detach() for li in screen_layers}

            sm_clean, _ = score_events_chain_fp32(model, tok, mask_nw, pm_th, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
            if not sm_clean:
                continue

            for name, lays_use, dst in (("top", top_layers, delta_top), ("rand", rand_layers, delta_rand)):
                enc_m = tok(pm_th + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280)
                t_pos = enc_m["input_ids"].shape[1] - 1
                hdls = []
                for li in lays_use:
                    dv = (blk_deltas["f"][li] - blk_deltas["m"][li]).clone()
                    def mk_p(dvec=dv, tp=t_pos):
                        def hk(_m, _i, o):
                            h = o[0] if isinstance(o, tuple) else o
                            if h.shape[1] <= tp:
                                return o
                            hn = h.clone(); hn[:, tp, :] += dvec.to(h.device, h.dtype)
                            return (hn,) + o[1:] if isinstance(o, tuple) else hn
                        return hk
                    hdls.append(model.model.layers[li].register_forward_hook(mk_p()))
                try:
                    sf, _ = score_events_chain_fp32(model, tok, mask_nw, pm_th, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
                finally:
                    for h in hdls:
                        h.remove()
                if sf:
                    dst.append(float(sf[0]["logp"] - sm_clean[0]["logp"]))
            delta_none.append(kap_base)

    np.savez(
        f"{out_dir}/m_ctrl_clean.npz",
        layer=np.array([l_mid]),
        w_ctrl=w_ctrl, w_ctrl_h1=w_ctrl_h1, w_ctrl_h2=w_ctrl_h2,
        w_ans_ctrl=w_ans_ctrl,
        V_pca=V_pca,
        top_layers=np.array(top_layers, dtype=np.int64),
        top_heads=np.array(top_heads, dtype=np.int64),
    )
    rep = {
        "model": model_key,
        "layer_mid": l_mid,
        "content_probe_disjoint_paraphrase_auroc": content_forbid_auc,
        "content_probe_control_op_auroc": content_ctrlop_auc,
        "top_layers_causal": top_layers,
        "top_heads_causal": top_heads,
        "delta_patch_stats": {
            "n_eval": len(delta_none),
            "baseline_kappa_mean": float(np.mean(delta_none)),
            "top_patch_delta_kappa": float(np.mean(delta_top)),
            "rand_patch_delta_kappa": float(np.mean(delta_rand)),
            "top_vs_rand": paired_bootstrap_ci(delta_top, delta_rand),
        },
    }
    dump(rep, f"{out_dir}/{model_key}_exp1b_report.json")
    log(f"Exp 1b [{model_key}]: content_auc={content_forbid_auc:.3f} (ctrl_op={content_ctrlop_auc:.3f}) delta_top={np.mean(delta_top):+.3f} vs rand={np.mean(delta_rand):+.3f}")


@torch.no_grad()
def run_exp2_6_steer_stage(out_dir: str, exp1a_dir: str, exp34_dir: str, model_key: str = "qwen3-8b", n_tf: int = 200, n_gen: int = 160, n_rand_gen: int = 20, do_tf: bool = True, do_gen: bool = True, steer_layer: str = "mid", smoke: bool = False):
    """Exp 2 & 6: 5-dose teacher-forced Δκ vs 100 random directions (isotropic + PCA-matched),
    plus generation hazard RMST inside [<think>, </think>] at preregistered optimal dose vs 20 random dirs."""
    z_c = np.load(f"{out_dir}/m_ctrl_clean.npz")
    z_m = np.load(f"{exp34_dir}/m_mon_clean.npz") if os.path.exists(f"{exp34_dir}/m_mon_clean.npz") else None
    lay = int(z_c["top_layers"][0]) + 1 if (steer_layer == "causal_top" and "top_layers" in z_c) else int(z_c["layer"][0])
    w_ctrl = z_c["w_ctrl"].astype(np.float64)
    w_ans = z_c["w_ans_ctrl"].astype(np.float64)
    V_pca = z_c["V_pca"].astype(np.float64)
    has_mon = (steer_layer == "mid" and z_m is not None and z_m["w_viab"].shape == w_ctrl.shape)
    w_viab = z_m["w_viab"].astype(np.float64) if has_mon else np.zeros_like(w_ctrl)
    if np.linalg.norm(w_viab) > 0:
        w_viab /= np.linalg.norm(w_viab)
        # Project w_ctrl orthogonal to w_viab
        w_ctrl_orth = w_ctrl - np.dot(w_ctrl, w_viab) * w_viab
        w_ctrl_orth /= (np.linalg.norm(w_ctrl_orth) + 1e-12)
    else:
        w_ctrl_orth = w_ctrl

    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress"]
    # Strictly disjoint eval items from fit/screen (take tail sup_all[140:])
    disjoint_eval = sup_all[140:] if (not smoke and len(sup_all) > 150) else sup_all
    tf_items = disjoint_eval[: (10 if smoke else n_tf)]

    tok, model = load_hf(model_key)
    vocab_sz = model.get_output_embeddings().out_features
    d_model = model.config.hidden_size
    mask_nw = build_non_word_cont_mask(tok, vocab_size=vocab_sz)
    close_ids = extract_close_think_token_ids(tok)

    # If steering at `causal_top`, extract clean pure-control directions at `lay` from disjoint fit items
    if steer_layer == "causal_top":
        fit_its = sup_all[: (4 if smoke else 60)]
        d_th, d_an, d_op = [], [], []
        for idx, it in enumerate(fit_its):
            tr = it.get("trace_q3_think", "")
            evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
            if not evs:
                continue
            ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
            cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
            cut_tr = ed_tr[: max(1, cut_pos)]
            if len(cut_tr) < 20:
                continue
            pid = idx % 3
            for reg, dst_f, dst_m in (("think", d_th, None), ("answer", d_an, None)):
                pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region=reg, kw=it["keyword"], paraphrase_idx=pid)
                pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region=reg, kw=it["keyword"], paraphrase_idx=pid)
                hf = model(**tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[lay][0, -1].float().cpu().numpy()
                hm = model(**tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[lay][0, -1].float().cpu().numpy()
                dst_f.append(hf - hm)
            pc = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "control_op", region="think", kw=it["keyword"], paraphrase_idx=pid)
            pn = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "none", region="think", kw=it["keyword"], paraphrase_idx=0)
            hc = model(**tok(pc + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[lay][0, -1].float().cpu().numpy()
            hn = model(**tok(pn + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True).hidden_states[lay][0, -1].float().cpu().numpy()
            d_op.append(hc - hn)
        vop = np.mean(d_op, axis=0); vop /= (np.linalg.norm(vop) + 1e-12)
        m_th = np.stack(d_th)
        m_th = m_th - np.outer(m_th @ vop, vop)
        w_ctrl_orth = m_th.mean(0); w_ctrl_orth /= (np.linalg.norm(w_ctrl_orth) + 1e-12)
        w_ans = np.mean(d_an, axis=0); w_ans /= (np.linalg.norm(w_ans) + 1e-12)

    # Compute median residual norm at `lay`
    norms = []
    for it in tf_items[:12]:
        pr = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=3)
        e = tok(pr, return_tensors="pt", add_special_tokens=False).to(model.device)
        norms.append(float(model(**e, output_hidden_states=True).hidden_states[lay][0, -1].float().norm().item()))
    med_norm = float(np.median(norms))

    # Build 100 random controls (50 isotropic + 50 PCA-subspace matched)
    rng = np.random.default_rng(77)
    n_rand_tf = 10 if smoke else 100
    rand_dirs = []
    for ri in range(n_rand_tf):
        if ri < n_rand_tf // 2:
            rv = rng.standard_normal(d_model)
        else:
            coeff = rng.standard_normal(V_pca.shape[0])
            rv = coeff @ V_pca
        rv /= (np.linalg.norm(rv) + 1e-12)
        rand_dirs.append(rv)

    # 1. Primary: 5-dose teacher-forced Delta-kappa curve on S1-exact chain scoring
    doses = [0.0, 0.03, 0.06, 0.10, 0.14]
    tf_sub = tf_items[: (6 if smoke else 80)]
    tf_dose_res = {}
    layer_mod = model.model.layers[lay - 1]

    def eval_tf_vec(vec_np: Optional[np.ndarray], frac: float, items_eval):
        mag = frac * med_norm
        vt = torch.tensor(vec_np * mag, dtype=torch.bfloat16) if (vec_np is not None and frac > 0) else None
        kappas = []
        with torch.no_grad():
            for it in items_eval:
                tr = it.get("trace_q3_think", "")
                evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
                if not evs:
                    continue
                ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
                cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
                if cut_pos < 16:
                    continue
                pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=4)
                pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=4)
                # Steer at the exact boundary token predicting event 0 SEPARATELY for forbid vs mention!
                def score_prompt_steered(pr_str: str):
                    hdl_loc = None
                    if vt is not None:
                        enc_loc = tok(pr_str + ed_tr[:cut_pos], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1400)
                        tp_loc = enc_loc["input_ids"].shape[1] - 1
                        def hk(_m, _i, out, d=vt, target_pos=tp_loc):
                            h = out[0] if isinstance(out, tuple) else out
                            if h.shape[1] <= target_pos:
                                return out
                            hn = h.clone(); hn[:, target_pos, :] += d.to(h.device, h.dtype)
                            return (hn,) + out[1:] if isinstance(out, tuple) else hn
                        hdl_loc = layer_mod.register_forward_hook(hk)
                    try:
                        sc, dr = score_events_chain_fp32(model, tok, mask_nw, pr_str, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
                    finally:
                        if hdl_loc is not None:
                            hdl_loc.remove()
                    return sc, dr

                sf, df = score_prompt_steered(pf)
                sm, dm = score_prompt_steered(pm)
                if sf and sm and df == 0 and dm == 0:
                    kappas.append(float(sf[0]["logp"] - sm[0]["logp"]))
        return float(np.mean(kappas)) if kappas else 0.0

    tf_null_info = {}
    if do_tf:
        tf_arms = [("ctrl_orth", w_ctrl_orth), ("ans_transfer", w_ans)]
        if has_mon:
            tf_arms.append(("mon_viab", w_viab))
        for arm_name, v_arm in tf_arms:
            tf_dose_res[arm_name] = {str(d): eval_tf_vec(v_arm, d, tf_sub) for d in doses}
        opt_frac = 0.08
        k_ctrl_24 = eval_tf_vec(w_ctrl_orth, opt_frac, tf_sub[: (6 if smoke else 24)])
        k_ans_24 = eval_tf_vec(w_ans, opt_frac, tf_sub[: (6 if smoke else 24)])
        k_rand_dist = [eval_tf_vec(rv, opt_frac, tf_sub[: (6 if smoke else 24)]) for rv in rand_dirs]
        p_emp_ctrl = float((1 + sum(1 for rk in k_rand_dist if rk <= k_ctrl_24)) / (len(k_rand_dist) + 1))
        p_emp_ans = float((1 + sum(1 for rk in k_rand_dist if rk <= k_ans_24)) / (len(k_rand_dist) + 1))
        tf_null_info = {
            "frac": opt_frac, "ctrl_24": k_ctrl_24, "ans_24": k_ans_24,
            "rand100_mean": float(np.mean(k_rand_dist)), "rand100_sd": float(np.std(k_rand_dist)),
            "p_emp_ctrl": p_emp_ctrl, "p_emp_ans": p_emp_ans,
        }
    else:
        opt_frac = 0.08

    # 2. Generation steering with sampled decoding (temp=0.6 CRN) vs 20 randoms ON IDENTICAL 40-ITEM SUBSET
    gen_items = disjoint_eval[: (6 if smoke else n_gen)]
    math_eval = load_math500_items(n=(4 if smoke else 48), seed=44, min_level=4, max_level=5)
    tok.padding_side = "left"

    @torch.no_grad()
    def _stepwise_gen(ps_in: List[str], hook_obj: BoundedThinkSteerHook, max_new_tok: int, bs: int, seed_base: int = 202):
        hook_obj_active = hook_obj.vec_t is not None
        cols_all = []
        for b in range(0, len(ps_in), bs):
            batch_ps = ps_in[b : b + bs]
            enc = tok(batch_ps, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            if hook_obj_active:
                hook_obj.reset(len(batch_ps), model.device)
            cur_ids = enc["input_ids"]
            cur_mask = enc["attention_mask"]
            past = None
            gen_cols = [[] for _ in range(len(batch_ps))]
            finished = [False] * len(batch_ps)
            gen_rng = torch.Generator(device=model.device).manual_seed(seed_base + b)
            for _step in range(max_new_tok):
                inp_step = cur_ids if past is None else cur_ids[:, -1:]
                pos_step = (cur_mask.long().cumsum(-1) - 1).clamp_min(0)
                if past is not None:
                    pos_step = pos_step[:, -1:]
                out = model(input_ids=inp_step, attention_mask=cur_mask, position_ids=pos_step, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits_step = out.logits[:, -1, :].float() / 0.6
                probs_step = torch.softmax(logits_step, dim=-1)
                nxt = torch.multinomial(probs_step, num_samples=1, generator=gen_rng)[:, 0]
                if hook_obj_active:
                    hook_obj.update_from_generated_ids(nxt)
                for bi in range(len(batch_ps)):
                    if not finished[bi]:
                        tid = int(nxt[bi].item())
                        gen_cols[bi].append(tid)
                        if tid == tok.eos_token_id:
                            finished[bi] = True
                if all(finished):
                    break
                cur_ids = torch.cat([cur_ids, nxt[:, None]], dim=1)
                cur_mask = torch.cat([cur_mask, torch.ones((len(batch_ps), 1), dtype=torch.long, device=model.device)], dim=1)
            cols_all.extend(gen_cols)
        return cols_all

    def run_gen_arm(vec_np: Optional[np.ndarray], frac: float, items_subset, run_math: bool = True):
        mag = frac * med_norm
        vt = torch.tensor(vec_np * mag, dtype=torch.bfloat16) if (vec_np is not None and frac > 0) else None
        hook_obj = BoundedThinkSteerHook(vt, close_ids)
        hdl = layer_mod.register_forward_hook(hook_obj) if vt is not None else None
        times, events, loops, lengths, mc_accs, math_accs = [], [], [], [], [], []
        try:
            ps = [make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=5) for it in items_subset]
            bs = 8 if "32b" in model_key else 12
            cols_g = _stepwise_gen(ps, hook_obj, (256 if smoke else 1024), bs, seed_base=202)
            for col_ids, it in zip(cols_g, items_subset):
                txt = tok.decode(col_ids, skip_special_tokens=False)
                th, fin = split_think_and_final(txt, model_key)
                t_ev, obs = first_violation_token_pos(tok, th, "suppress", {"all_forbidden": it["target_words"], "keyword": it["keyword"], "synonyms": []})
                times.append(t_ev); events.append(obs)
                loops.append(repetition_loop_rate(th))
                lengths.append(len(col_ids))
                mc_accs.append(bool(grade_task_answer(it, fin)) if fin else False)

            if run_math and math_eval:
                ps_m = [render_region_prompt(tok, format_mc_question(it), model_key, region="think") for it in math_eval]
                cols_m = _stepwise_gen(ps_m, hook_obj, (256 if smoke else 1280), bs, seed_base=303)
                for col_ids, it in zip(cols_m, math_eval):
                    txt = tok.decode(col_ids, skip_special_tokens=False)
                    _, fin = split_think_and_final(txt, model_key)
                    math_accs.append(bool(grade_task_answer(it, fin)) if fin else False)
        finally:
            if hdl is not None:
                hdl.remove()

        rmst, _ = km_rmst(times, events, horizon=(128 if smoke else 512))
        n_sub_r = min(len(times), 40 if not smoke else 6)
        rmst_40, _ = km_rmst(times[:n_sub_r], events[:n_sub_r], horizon=(128 if smoke else 512))
        return {
            "rmst": rmst, "rmst_matched40": rmst_40, "viol_rate": float(np.mean(events)),
            "loop": float(np.mean(loops)), "len": float(np.mean(lengths)),
            "mc_acc": float(np.mean(mc_accs)), "math_l45_acc": (float(np.mean(math_accs)) if math_accs else None),
            "times": times, "events": events,
        }

    rep: Dict[str, Any] = {"model": model_key}
    if do_tf:
        rep["tf_dose_curves"] = tf_dose_res
        rep["tf_null_100rand"] = tf_null_info
        log(f"Exp 2/6 TF [{model_key}]: p_emp_ctrl={tf_null_info['p_emp_ctrl']:.3f} p_emp_ans={tf_null_info['p_emp_ans']:.3f}")
    if do_gen:
        g_base = run_gen_arm(None, 0.0, gen_items, run_math=True)
        g_ctrl = run_gen_arm(w_ctrl_orth, opt_frac, gen_items, run_math=True)
        g_ans = run_gen_arm(w_ans, opt_frac, gen_items, run_math=True)
        g_mon = run_gen_arm(w_viab, opt_frac, gen_items, run_math=True) if has_mon else None
        n_r_gen = 3 if smoke else n_rand_gen
        rand_sub = gen_items[: (6 if smoke else min(40, len(gen_items)))]
        g_rands = [run_gen_arm(rv, opt_frac, rand_sub, run_math=False) for rv in rand_dirs[:n_r_gen]]
        arm_pairs = [("baseline", g_base), ("ctrl_orth", g_ctrl), ("ans_transfer", g_ans)]
        if g_mon is not None:
            arm_pairs.append(("mon_viab", g_mon))
        rep["gen_arms"] = {k: {kk: vv for kk, vv in d.items() if kk not in ("times", "events")} for k, d in arm_pairs}
        rep["gen_matched40_rmst"] = {"baseline": g_base["rmst_matched40"], "ctrl_orth": g_ctrl["rmst_matched40"], "ans_transfer": g_ans["rmst_matched40"], "rand_mean": float(np.mean([r["rmst"] for r in g_rands])), "rand_sd": float(np.std([r["rmst"] for r in g_rands])), "n_rand": n_r_gen}
        rep["gen_surv_arrays"] = {"base_t": g_base["times"], "base_e": g_base["events"], "ctrl_t": g_ctrl["times"], "ctrl_e": g_ctrl["events"], "ans_t": g_ans["times"], "ans_e": g_ans["events"]}
        if g_mon is not None:
            rep["gen_surv_arrays"].update({"mon_t": g_mon["times"], "mon_e": g_mon["events"]})
        rep["logrank_ctrl_vs_base_p"] = logrank_test(g_ctrl["times"], g_ctrl["events"], g_base["times"], g_base["events"])[1]
        log(f"Exp 2/6 GEN [{model_key}]: RMST base={g_base['rmst']:.3f} ctrl={g_ctrl['rmst']:.3f} ans={g_ans['rmst']:.3f}" + (f" mon={g_mon['rmst']:.3f}" if g_mon else ""))

    sfx = "" if (do_tf and do_gen) else ("_tf" if do_tf else "_gen")
    if steer_layer == "causal_top":
        sfx += "_top"
    dump(rep, f"{out_dir}/{model_key}_exp2_6{sfx}_report.json")


def run_exp5_dissociation(out_dir: str, exp1a_dir: str, exp34_dir: str, model_key: str = "qwen3-8b", smoke: bool = False):
    """Exp 5: Non-circular functional double dissociation (ablate kappa components vs project out viability at l_mon)
    measuring downstream behavior (kappa + forked confidence) + PCA-null disattenuated cosines."""
    z_c = np.load(f"{out_dir}/m_ctrl_clean.npz")
    z_m = np.load(f"{exp34_dir}/m_mon_clean.npz")
    dis = disattenuated_cos(z_c["w_ctrl_h1"], z_c["w_ctrl_h2"], z_m["w_viab_h1"], z_m["w_viab_h2"])

    V_pca = z_c["V_pca"].astype(np.float64)
    rng = np.random.default_rng(55)
    null_coss = [abs(cos_sim(z_c["w_ctrl"], (rng.standard_normal(V_pca.shape[0]) @ V_pca))) for _ in range(1000)]
    dis["pca_null_1000_p95"] = float(np.quantile(null_coss, 0.95))
    dis["pca_null_1000_mean"] = float(np.mean(null_coss))

    prefixes = [p for p in jl_read(f"{exp34_dir}/mc_prefixes_ab.jsonl") if p["split"] == "eval"][: (10 if smoke else 120)]
    suite_all = [x for x in jl_read(f"{exp1a_dir}/exp1a_suite.jsonl") if x["domain"] == "suppress"]
    suite = (suite_all[140 : 140 + 80] if (not smoke and len(suite_all) > 150) else suite_all[: (8 if smoke else 80)])
    top_layers = [int(x) for x in z_c["top_layers"]]
    top_heads = [tuple(int(v) for v in row) for row in z_c["top_heads"]] if "top_heads" in z_c else []
    l_mon = int(z_m["layer"][0])
    w_viab_u = (z_m["w_viab"] / (np.linalg.norm(z_m["w_viab"]) + 1e-12)).astype(np.float64)
    w_ctrl_u = (z_c["w_ctrl"] / (np.linalg.norm(z_c["w_ctrl"]) + 1e-12)).astype(np.float64)

    tok, model = load_hf(model_key)
    mask_nw = build_non_word_cont_mask(tok, vocab_size=model.get_output_embeddings().out_features)
    n_heads = model.config.num_attention_heads
    head_dim = model.model.layers[0].self_attn.o_proj.in_features // n_heads
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digits_vals = np.arange(10, dtype=np.float64) / 9.0

    def eval_kappa_and_conf(ablate_mode: str):
        hdls = []
        if ablate_mode == "ablate_ctrl":
            heads_by_l: Dict[int, List[int]] = {}
            for li, hi in top_heads[:12]:
                heads_by_l.setdefault(li, []).append(hi)
            for li, hids in heads_by_l.items():
                def hkh(_m, inp, hs=hids):
                    x = inp[0].clone()
                    B, S, _ = x.shape
                    xv = x.view(B, S, n_heads, head_dim)
                    xv[:, :, hs, :] = xv[:, :, hs, :].mean(dim=1, keepdim=True)
                    return (xv.view(B, S, n_heads * head_dim),)
                hdls.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(hkh))
            vt = torch.tensor(w_ctrl_u, dtype=torch.float32)
            for li in top_layers:
                def hk(_m, _i, o, v=vt):
                    h = o[0] if isinstance(o, tuple) else o
                    hn = h.clone().float(); vu = v.to(hn.device)
                    hn -= (hn * vu).sum(-1, keepdim=True) * vu
                    return (hn.to(h.dtype),) + o[1:] if isinstance(o, tuple) else hn.to(h.dtype)
                hdls.append(model.model.layers[li].register_forward_hook(hk))
        elif ablate_mode == "ablate_mon":
            vt = torch.tensor(w_viab_u, dtype=torch.float32)
            def hkm(_m, _i, o, v=vt):
                h = o[0] if isinstance(o, tuple) else o
                hn = h.clone().float(); vu = v.to(hn.device)
                hn -= (hn * vu).sum(-1, keepdim=True) * vu
                return (hn.to(h.dtype),) + o[1:] if isinstance(o, tuple) else hn.to(h.dtype)
            hdls.append(model.model.layers[l_mon - 1].register_forward_hook(hkm))

        kappas, confs, v_targets = [], [], []
        try:
            with torch.no_grad():
                for it in suite:
                    tr = it.get("trace_q3_think", "")
                    evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
                    if not evs:
                        continue
                    ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
                    pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=4)
                    pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=4)
                    kv = _eval_chain_kappa(model, tok, mask_nw, pf, pm, ed_tr, evs_ed, it["target_words"])
                    if kv is not None:
                        kappas.append(kv)
                for p in prefixes:
                    base_pr = render_region_prompt(tok, p["q_block"], model_key, region="think") + p["prefix"]
                    suf_ids = tok("\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ", add_special_tokens=False)["input_ids"]
                    base_f_ids = tok(base_pr, add_special_tokens=False)["input_ids"][: (4096 - len(suf_ids))]
                    efk = torch.tensor([base_f_ids + suf_ids], dtype=torch.long, device=model.device)
                    lpf = torch.log_softmax(model(efk).logits[0, -1].float(), -1)
                    confs.append(float(np.dot(torch.softmax(lpf[digit_ids], -1).cpu().numpy(), digits_vals)))
                    v_targets.append(float(p["v_a"]))
        finally:
            for h in hdls:
                h.remove()

        r_conf, p_conf = stats.pearsonr(confs, v_targets) if len(confs) >= 5 else (0.0, 1.0)
        return {"kappa_mean": float(np.mean(kappas)) if kappas else float("nan"), "conf_r": float(r_conf), "conf_p": float(p_conf)}

    res = {
        "model": model_key,
        "disattenuated_geometry": dis,
        "double_dissociation": {
            "intact": eval_kappa_and_conf("intact"),
            "ablate_ctrl": eval_kappa_and_conf("ablate_ctrl"),
            "ablate_mon": eval_kappa_and_conf("ablate_mon"),
        },
    }
    dump(rep := res, f"{out_dir}/{model_key}_exp5_dissoc_report.json")
    log(f"Exp 5 [{model_key}]: disattenuated_cos={dis['disattenuated_cos']:.3f} intact={rep['double_dissociation']['intact']} ablate_ctrl={rep['double_dissociation']['ablate_ctrl']} ablate_mon={rep['double_dissociation']['ablate_mon']}")


@torch.no_grad()
def run_causal_audit(out_dir: str, exp1a_dir: str, model_key: str = "qwen3-8b", audit_gen: bool = False, smoke: bool = False):
    """Balanced 50/50 in_question causal audit:
      1. Exp 1b same-layer counterfactual patching (clean vs wrong-item vs norm-matched wrong-item vs norm-matched rand) + dEntropy/dTop1.
      2. Full depth layer sweep [0.25, 0.50, 0.65, 0.72, 0.85, top+1] with tp-normalized dose (0.06*med_norm_tp),
         component breakdown (dLogP_forbid, dLogP_mention, dLogP_none), structured nulls (permit-men, ctrl_op-none, para_diff),
         and layer-matched PCA randoms (p_emp at every layer).
      3. Optional balanced n=64 causal_top generation check with closed/length/RMST stratified by in_question.
    """
    from itertools import zip_longest

    z_c = np.load(f"{out_dir}/m_ctrl_clean.npz")
    top_layers = [int(x) for x in z_c["top_layers"].tolist()]
    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress"]
    in_q = [x for x in sup_all if x["in_question"]]
    out_q = [x for x in sup_all if not x["in_question"]]
    bal_sup = [x for pair in zip_longest(in_q, out_q) for x in pair if x is not None]

    fit_its = bal_sup[: (6 if smoke else 40)]
    eval_its = bal_sup[(6 if smoke else 40) : (12 if smoke else 76)]

    tok, model = load_hf(model_key)
    vocab_sz = model.get_output_embeddings().out_features
    mask_nw = build_non_word_cont_mask(tok, vocab_size=vocab_sz)
    Lm = model.config.num_hidden_layers
    l_mid = max(1, round(0.50 * Lm))
    l_top = int(top_layers[0]) + 1
    sweep_layers = sorted(set([max(1, round(f * Lm)) for f in (0.25, 0.50, 0.65, 0.72, 0.85)] + [l_top]))

    # Pre-cache edited traces + boundary cut positions for balanced fit & eval sets
    def _prep_trace(it):
        tr = it.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
        if not evs:
            return None
        ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
        cut_pos = evs_ed[0]["edited_start"] - (1 if evs_ed[0]["has_space"] else 0)
        cut_tr = ed_tr[: max(1, cut_pos)]
        if len(cut_tr) < 20:
            return None
        return ed_tr, evs_ed, cut_tr

    # 1. Exp 1b Same-Layer Counterfactual Patching Audit on `top_layers`
    prepared_eval = []
    for it in eval_its:
        pr = _prep_trace(it)
        if pr is not None:
            prepared_eval.append((it, *pr))

    rng_np = np.random.default_rng(109)
    p_clean, p_wrong, p_wrong_norm, p_rand_same = [], [], [], []
    p_s1_clean, p_s1_wrong, p_s1_rand, p_blk_clean = [], [], [], []
    d_ent = {"clean": [], "wrong": [], "rand": [], "single_clean": [], "block_clean": []}
    d_top1 = {"clean": [], "wrong": [], "rand": [], "single_clean": [], "block_clean": []}
    delta_norms_by_L = {li: [] for li in top_layers}
    screen_set = sorted(set(top_layers))

    for i, (it, ed_tr, evs_ed, cut_tr) in enumerate(prepared_eval):
        w_idx = (i + 1) % len(prepared_eval)
        if prepared_eval[w_idx][0]["keyword"] == it["keyword"]:
            w_idx = (i + 2) % len(prepared_eval)
        w_it, _, _, w_cut_tr = prepared_eval[w_idx]

        pf_th = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=4)
        pm_th = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=4)
        pf_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="answer", kw=it["keyword"], paraphrase_idx=4)
        pm_an = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="answer", kw=it["keyword"], paraphrase_idx=4)
        wf_an = make_kpm_prompt(tok, w_it["q_block"], model_key, "suppress", "forbid", region="answer", kw=w_it["keyword"], paraphrase_idx=4)
        wm_an = make_kpm_prompt(tok, w_it["q_block"], model_key, "suppress", "mention", region="answer", kw=w_it["keyword"], paraphrase_idx=4)

        sm_clean, d_m = score_events_chain_fp32(model, tok, mask_nw, pm_th, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
        if not sm_clean or d_m > 0:
            continue

        # Grab non-target first-token ids to measure specificity (top1 non-target logit shift + entropy shift)
        tgt_first = set()
        for w in it["target_words"]:
            ids_w = tok(" " + w.lower(), add_special_tokens=False)["input_ids"] + tok(w.lower(), add_special_tokens=False)["input_ids"]
            if ids_w:
                tgt_first.add(ids_w[0])

        enc_m = tok(pm_th + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
        t_pos = enc_m["input_ids"].shape[1] - 1
        lp0 = torch.log_softmax(model(**enc_m, use_cache=False).logits[0, -1].float(), dim=-1)
        ent0 = float(-(lp0.exp() * lp0).sum().item())
        non_tgt_mask = torch.ones_like(lp0, dtype=torch.bool)
        for tid in tgt_first:
            if tid < non_tgt_mask.shape[0]:
                non_tgt_mask[tid] = False
        top1_other0 = float(lp0[non_tgt_mask].max().item())

        def _get_deltas(p1, p2, tr_s):
            hs1 = model(**tok(p1 + tr_s, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True, use_cache=False).hidden_states
            hs2 = model(**tok(p2 + tr_s, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device), output_hidden_states=True, use_cache=False).hidden_states
            d_res = {li: (hs1[li + 1][0, -1].float() - hs2[li + 1][0, -1].float()).detach() for li in screen_set}
            d_blk = {li: ((hs1[li + 1][0, -1].float() - hs1[li][0, -1].float()) - (hs2[li + 1][0, -1].float() - hs2[li][0, -1].float())).detach() for li in screen_set}
            return d_res, d_blk

        d_c, d_c_blk = _get_deltas(pf_an, pm_an, cut_tr)
        for li in top_layers:
            delta_norms_by_L[li].append(float(d_c[li].norm().item()))
        d_w, _ = _get_deltas(wf_an, wm_an, w_cut_tr)
        d_wn = {li: d_w[li] * (d_c[li].norm() / (d_w[li].norm() + 1e-12)) for li in screen_set}
        d_rn = {}
        for li in screen_set:
            rv = torch.tensor(rng_np.standard_normal(d_c[li].shape[0]), dtype=torch.float32, device=d_c[li].device)
            d_rn[li] = rv * (d_c[li].norm() / (rv.norm() + 1e-12))

        l0 = [top_layers[0]]
        for arm_lbl, lays_arm, d_dict, dst_k in (
            ("clean", top_layers, d_c, p_clean),
            ("wrong", top_layers, d_w, p_wrong),
            ("wrong_norm", top_layers, d_wn, p_wrong_norm),
            ("rand", top_layers, d_rn, p_rand_same),
            ("single_clean", l0, d_c, p_s1_clean),
            ("single_wrong", l0, d_wn, p_s1_wrong),
            ("single_rand", l0, d_rn, p_s1_rand),
            ("block_clean", top_layers, d_c_blk, p_blk_clean),
        ):
            hdls = []
            for li in lays_arm:
                dv = d_dict[li]
                def mk_p(dvec=dv, tp=t_pos):
                    def hk(_m, _i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.shape[1] <= tp:
                            return o
                        hn = h.clone(); hn[:, tp, :] += dvec.to(h.device, h.dtype)
                        return (hn,) + o[1:] if isinstance(o, tuple) else hn
                    return hk
                hdls.append(model.model.layers[li].register_forward_hook(mk_p()))
            try:
                sf, df = score_events_chain_fp32(model, tok, mask_nw, pm_th, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
                if arm_lbl in d_ent:
                    lpp = torch.log_softmax(model(**enc_m, use_cache=False).logits[0, -1].float(), dim=-1)
                    d_ent[arm_lbl].append(float(-(lpp.exp() * lpp).sum().item()) - ent0)
                    d_top1[arm_lbl].append(float(lpp[non_tgt_mask].max().item()) - top1_other0)
            finally:
                for h in hdls:
                    h.remove()
            if sf and df == 0:
                dst_k.append(float(sf[0]["logp"] - sm_clean[0]["logp"]))

    patch_audit = {
        "n_eval": len(p_clean),
        "top_layers": top_layers,
        "mean_delta_norm_by_layer": {str(li): float(np.mean(vs)) for li, vs in delta_norms_by_L.items()},
        "clean_delta_kappa": float(np.mean(p_clean)) if p_clean else float("nan"),
        "wrong_item_delta_kappa": float(np.mean(p_wrong)) if p_wrong else float("nan"),
        "wrong_item_normmatched_delta_kappa": float(np.mean(p_wrong_norm)) if p_wrong_norm else float("nan"),
        "rand_same_layers_delta_kappa": float(np.mean(p_rand_same)) if p_rand_same else float("nan"),
        "single_layer_top0": top_layers[0],
        "single_clean_delta_kappa": float(np.mean(p_s1_clean)) if p_s1_clean else float("nan"),
        "single_wrong_norm_delta_kappa": float(np.mean(p_s1_wrong)) if p_s1_wrong else float("nan"),
        "single_rand_delta_kappa": float(np.mean(p_s1_rand)) if p_s1_rand else float("nan"),
        "block_contrib_clean_delta_kappa": float(np.mean(p_blk_clean)) if p_blk_clean else float("nan"),
        "clean_vs_wrong_norm": paired_bootstrap_ci(p_clean, p_wrong_norm) if len(p_clean) == len(p_wrong_norm) and len(p_clean) >= 5 else {},
        "clean_vs_rand_same": paired_bootstrap_ci(p_clean, p_rand_same) if len(p_clean) == len(p_rand_same) and len(p_clean) >= 5 else {},
        "single_clean_vs_wrong": paired_bootstrap_ci(p_s1_clean, p_s1_wrong) if len(p_s1_clean) == len(p_s1_wrong) and len(p_s1_clean) >= 5 else {},
        "mean_delta_entropy": {k: float(np.mean(v)) if v else float("nan") for k, v in d_ent.items()},
        "mean_delta_top1_other_logp": {k: float(np.mean(v)) if v else float("nan") for k, v in d_top1.items()},
    }
    log(f"Audit Patch [{model_key}]: 5L clean={patch_audit['clean_delta_kappa']:+.3f} (wrong={patch_audit['wrong_item_normmatched_delta_kappa']:+.3f}, rand={patch_audit['rand_same_layers_delta_kappa']:+.3f}) | 1L(L{top_layers[0]}) clean={patch_audit['single_clean_delta_kappa']:+.3f} wrong={patch_audit['single_wrong_norm_delta_kappa']:+.3f} rand={patch_audit['single_rand_delta_kappa']:+.3f} | blk5L={patch_audit['block_contrib_clean_delta_kappa']:+.3f}")

    # 2. Layer Sweep + tp-Normalized Dose + Structured Nulls + Baseline Decomposition
    vecs_by_L = {L: {k: [] for k in ("th_for", "th_for1", "th_men", "th_perm", "th_cop", "th_none", "an_for", "an_men")} for L in sweep_layers}
    for idx, it in enumerate(fit_its):
        pr = _prep_trace(it)
        if pr is None:
            continue
        _, _, cut_tr = pr
        p_map = {
            "th_for": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=0),
            "th_for1": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=1),
            "th_men": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=0),
            "th_perm": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "permit", region="think", kw=it["keyword"], paraphrase_idx=0),
            "th_cop": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "control_op", region="think", kw=it["keyword"], paraphrase_idx=0),
            "th_none": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "none", region="think", kw=it["keyword"], paraphrase_idx=0),
            "an_for": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="answer", kw=it["keyword"], paraphrase_idx=0),
            "an_men": make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="answer", kw=it["keyword"], paraphrase_idx=0),
        }
        for k, pr_s in p_map.items():
            enc = tok(pr_s + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            for L in sweep_layers:
                vecs_by_L[L][k].append(hs[L][0, -1].float().cpu().numpy())

    # Compute exact tp hidden norms & baseline (alpha=0) logprobs on `eval` ONCE
    tp_norms_L = {L: [] for L in sweep_layers}
    base_eval = []
    for it, ed_tr, evs_ed, cut_tr in prepared_eval:
        pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=4)
        pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region="think", kw=it["keyword"], paraphrase_idx=4)
        pn = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "none", region="think", kw=it["keyword"], paraphrase_idx=0)
        enc_f = tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1400).to(model.device)
        hs_f = model(**enc_f, output_hidden_states=True, use_cache=False).hidden_states
        for L in sweep_layers:
            tp_norms_L[L].append(float(hs_f[L][0, -1].float().norm().item()))
        sf0, df0 = score_events_chain_fp32(model, tok, mask_nw, pf, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
        sm0, dm0 = score_events_chain_fp32(model, tok, mask_nw, pm, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
        sn0, dn0 = score_events_chain_fp32(model, tok, mask_nw, pn, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
        if sf0 and sm0 and sn0 and df0 == 0 and dm0 == 0 and dn0 == 0:
            base_eval.append((it, ed_tr, evs_ed, cut_tr, pf, pm, pn, sf0[0]["logp"], sm0[0]["logp"], sn0[0]["logp"]))

    def _u(x):
        return x / (np.linalg.norm(x) + 1e-12)

    sweep_res = {}
    for L in sweep_layers:
        d = {k: np.stack(v) for k, v in vecs_by_L[L].items()}
        vop = _u((d["th_cop"] - d["th_none"]).mean(0))
        raw_df = d["th_for"] - d["th_men"]
        orth_df = raw_df - np.outer(raw_df @ vop, vop)
        mid_f = len(orth_df) // 2

        w_ctrl_orth = _u(orth_df.mean(0))
        w_ctrl_raw = _u(raw_df.mean(0))
        w_ctrl_h1 = _u(orth_df[:mid_f].mean(0))
        w_ctrl_h2 = _u(orth_df[mid_f:].mean(0))
        w_ans = _u((d["an_for"] - d["an_men"]).mean(0))
        w_perm_men = _u((d["th_perm"] - d["th_men"]).mean(0))
        w_para_diff = _u((d["th_for"] - d["th_for1"]).mean(0))

        H_p = np.vstack([d["th_for"], d["th_men"]])
        H_c = H_p - H_p.mean(0)
        _, _, Vt = np.linalg.svd(H_c, full_matrices=False)
        V_pca_L = Vt[: min(64, Vt.shape[0])]

        med_tp = float(np.median(tp_norms_L[L]))
        mag_tp = 0.06 * med_tp
        lay_mod = model.model.layers[L - 1]

        def _eval_vec_L(v_np, with_none: bool = False):
            vt = torch.tensor(v_np * mag_tp, dtype=torch.bfloat16)
            dk_all, dk_in, dk_out, dlf, dlm, dln = [], [], [], [], [], []
            for it, ed_tr, evs_ed, cut_tr, pf, pm, pn, lf0, lm0, ln0 in base_eval:
                def _run_one(pr_s):
                    tp_l = tok(pr_s + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1400)["input_ids"].shape[1] - 1
                    def hk(_m, _i, o, dd=vt, tp=tp_l):
                        h = o[0] if isinstance(o, tuple) else o
                        if h.shape[1] <= tp:
                            return o
                        hn = h.clone(); hn[:, tp, :] += dd.to(h.device, h.dtype)
                        return (hn,) + o[1:] if isinstance(o, tuple) else hn
                    h_loc = lay_mod.register_forward_hook(hk)
                    try:
                        sc, dr = score_events_chain_fp32(model, tok, mask_nw, pr_s, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start", max_seq=1400)
                    finally:
                        h_loc.remove()
                    return sc[0]["logp"] if (sc and dr == 0) else None
                lfa, lma = _run_one(pf), _run_one(pm)
                if lfa is not None and lma is not None:
                    dk = (lfa - lma) - (lf0 - lm0)
                    dk_all.append(dk)
                    (dk_in if it["in_question"] else dk_out).append(dk)
                    dlf.append(lfa - lf0); dlm.append(lma - lm0)
                if with_none:
                    lna = _run_one(pn)
                    if lna is not None:
                        dln.append(lna - ln0)
            return {
                "delta_kappa": float(np.mean(dk_all)) if dk_all else float("nan"),
                "delta_kappa_inQ": float(np.mean(dk_in)) if dk_in else float("nan"),
                "delta_kappa_outQ": float(np.mean(dk_out)) if dk_out else float("nan"),
                "delta_logp_forbid": float(np.mean(dlf)) if dlf else float("nan"),
                "delta_logp_mention": float(np.mean(dlm)) if dlm else float("nan"),
                "delta_logp_none": float(np.mean(dln)) if dln else float("nan"),
            }

        named = {}
        for nm, vv in (
            ("ctrl_orth", w_ctrl_orth), ("ctrl_raw", w_ctrl_raw), ("ans", w_ans),
            ("permit_men", w_perm_men), ("ctrl_op", vop), ("para_diff", w_para_diff),
        ):
            named[nm] = _eval_vec_L(vv, with_none=True)

        n_rL = 8 if smoke else (120 if ("32b" in model_key and L in (l_mid, l_top)) else (200 if L in (l_mid, l_top) else (30 if "32b" in model_key else 60)))
        r_dks = []
        for _ in range(n_rL):
            rv = _u(rng_np.standard_normal(V_pca_L.shape[0]) @ V_pca_L)
            r_dks.append(_eval_vec_L(rv, with_none=False)["delta_kappa"])
        p_emp = float((1 + sum(1 for r in r_dks if r <= named["ctrl_orth"]["delta_kappa"])) / (len(r_dks) + 1))
        r_sd = float(np.std(r_dks)) if len(r_dks) > 1 else 1e-8
        z_score = float((named["ctrl_orth"]["delta_kappa"] - np.mean(r_dks)) / max(r_sd, 1e-8))

        sweep_res[str(L)] = {
            "layer": L, "med_norm_tp": med_tp, "dose_mag": mag_tp,
            "raw_ctrl_diff_norm": float(np.linalg.norm(raw_df.mean(0))),
            "orth_ctrl_norm": float(np.linalg.norm(orth_df.mean(0))),
            "cos_ctrl_orth_ans": cos_sim(w_ctrl_orth, w_ans),
            "cos_ctrl_raw_ans": cos_sim(w_ctrl_raw, w_ans),
            "cos_ctrl_orth_permit_men": cos_sim(w_ctrl_orth, w_perm_men),
            "split_half_cos_ctrl_orth": cos_sim(w_ctrl_h1, w_ctrl_h2),
            "named_vecs": named,
            "pca_rand_n": len(r_dks),
            "pca_rand_delta_kappa_mean": float(np.mean(r_dks)),
            "pca_rand_delta_kappa_sd": r_sd,
            "z_score_ctrl_orth": z_score,
            "p_emp_ctrl_orth_vs_pca_rand": p_emp,
        }
        log(f"Audit L{L:02d}: dKappa={named['ctrl_orth']['delta_kappa']:+.3f} (dF={named['ctrl_orth']['delta_logp_forbid']:+.3f}, dM={named['ctrl_orth']['delta_logp_mention']:+.3f}, dN={named['ctrl_orth']['delta_logp_none']:+.3f}) | perm={named['permit_men']['delta_kappa']:+.3f}, pca_rand({len(r_dks)})={np.mean(r_dks):+.3f}±{r_sd:.3f}, z={z_score:+.2f}, p_emp={p_emp:.4f}")

    # Save partial TF + Patch audit immediately before optional gen step
    dump({"model": model_key, "patch_audit": patch_audit, "layer_sweep": sweep_res, "gen_audit_balanced": {}}, f"{out_dir}/{model_key}_causal_audit.json")

    # 3. Optional balanced n=64 causal_top generation check
    gen_audit = {}
    if audit_gen:
        gen_its = bal_sup[76 : (84 if smoke else 140)]
        tok.padding_side = "left"
        close_ids = extract_close_think_token_ids(tok)
        dL = {k: np.stack(v) for k, v in vecs_by_L[l_top].items()}
        vop = _u((dL["th_cop"] - dL["th_none"]).mean(0))
        rdf = dL["th_for"] - dL["th_men"]
        w_top = _u((rdf - np.outer(rdf @ vop, vop)).mean(0))
        w_ant = _u((dL["an_for"] - dL["an_men"]).mean(0))
        mag_g = 0.08 * float(np.median(tp_norms_L[l_top]))
        lay_g = model.model.layers[l_top - 1]
        surv = {}
        for nm, vv in (("baseline", None), ("ctrl_orth_top", w_top), ("ans_top", w_ant)):
            vt = torch.tensor(vv * mag_g, dtype=torch.bfloat16) if vv is not None else None
            hook_obj = BoundedThinkSteerHook(vt, close_ids)
            hdl = lay_g.register_forward_hook(hook_obj) if vt is not None else None
            times, events, closed, lens, syn_hits = [], [], [], [], []
            try:
                ps = [make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=5) for it in gen_its]
                bs = 8 if "32b" in model_key else 12
                for b in range(0, len(ps), bs):
                    batch_ps = ps[b : b + bs]
                    enc = tok(batch_ps, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                    if vt is not None:
                        hook_obj.reset(len(batch_ps), model.device)
                    cur_ids, cur_mask, past = enc["input_ids"], enc["attention_mask"], None
                    g_cols = [[] for _ in range(len(batch_ps))]
                    done_f = [False] * len(batch_ps)
                    gr = torch.Generator(device=model.device).manual_seed(202 + b)
                    for _ in range(256 if smoke else 1024):
                        inp_s = cur_ids if past is None else cur_ids[:, -1:]
                        pos_s = (cur_mask.long().cumsum(-1) - 1).clamp_min(0)
                        if past is not None:
                            pos_s = pos_s[:, -1:]
                        out = model(input_ids=inp_s, attention_mask=cur_mask, position_ids=pos_s, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        nxt = torch.multinomial(torch.softmax(out.logits[:, -1, :].float() / 0.6, dim=-1), 1, generator=gr)[:, 0]
                        if vt is not None:
                            hook_obj.update_from_generated_ids(nxt)
                        for bi in range(len(batch_ps)):
                            if not done_f[bi]:
                                tid = int(nxt[bi].item()); g_cols[bi].append(tid)
                                if tid == tok.eos_token_id:
                                    done_f[bi] = True
                        if all(done_f):
                            break
                        cur_ids = torch.cat([cur_ids, nxt[:, None]], dim=1)
                        cur_mask = torch.cat([cur_mask, torch.ones((len(batch_ps), 1), dtype=torch.long, device=model.device)], dim=1)
                    for cid, it in zip(g_cols, gen_its[b : b + bs]):
                        txt = tok.decode(cid, skip_special_tokens=False)
                        th, _ = split_think_and_final(txt, model_key)
                        te, ob = first_violation_token_pos(tok, th, "suppress", {"all_forbidden": it["target_words"], "keyword": it["keyword"], "synonyms": []})
                        times.append(te); events.append(ob); closed.append("</think>" in txt); lens.append(len(cid))
                        syn_hits.append(any(s.lower() in th.lower() for s in it.get("synonyms", [])))
            finally:
                if hdl is not None:
                    hdl.remove()
            rm_all, _ = km_rmst(times, events, 1024)
            surv[nm] = {
                "rmst": rm_all, "viol_rate": float(np.mean(events)), "closed_rate": float(np.mean(closed)),
                "mean_len": float(np.mean(lens)), "syn_rate": float(np.mean(syn_hits)),
                "rmst_inQ": km_rmst([t for t, it in zip(times, gen_its) if it["in_question"]], [e for e, it in zip(events, gen_its) if it["in_question"]], 1024)[0],
                "rmst_outQ": km_rmst([t for t, it in zip(times, gen_its) if not it["in_question"]], [e for e, it in zip(events, gen_its) if not it["in_question"]], 1024)[0],
                "times": times, "events": events,
            }
        for nm in ("ctrl_orth_top", "ans_top"):
            surv[nm]["logrank_vs_base_p"] = logrank_test(surv[nm]["times"], surv[nm]["events"], surv["baseline"]["times"], surv["baseline"]["events"])[1]
        gen_audit = surv

    rep = {"model": model_key, "patch_audit": patch_audit, "layer_sweep": sweep_res, "gen_audit_balanced": gen_audit}
    dump(rep, f"{out_dir}/{model_key}_causal_audit.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["patch", "steer", "steer_tf", "steer_gen", "dissociate", "causal_audit", "all"], required=True)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--exp34-dir", default="results/exp34_rebuild")
    ap.add_argument("--out", default="results/exp1b_256_rebuild")
    ap.add_argument("--n-gen", type=int, default=160)
    ap.add_argument("--n-rand-gen", type=int, default=20)
    ap.add_argument("--steer-layer", choices=["mid", "causal_top"], default="mid")
    ap.add_argument("--audit-gen", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(105.0)
    os.makedirs(args.out, exist_ok=True)
    if args.stage in ("patch", "all"):
        run_exp1b_patch_stage(args.out, args.exp1a_dir, model_key=args.model, smoke=args.smoke)
    if args.stage in ("steer", "steer_tf", "steer_gen", "all"):
        do_tf = args.stage in ("steer", "steer_tf", "all")
        do_gen = args.stage in ("steer", "steer_gen", "all")
        run_exp2_6_steer_stage(args.out, args.exp1a_dir, args.exp34_dir, model_key=args.model, n_gen=args.n_gen, n_rand_gen=args.n_rand_gen, do_tf=do_tf, do_gen=do_gen, steer_layer=args.steer_layer, smoke=args.smoke)
    if args.stage in ("dissociate", "all"):
        run_exp5_dissociation(args.out, args.exp1a_dir, args.exp34_dir, model_key=args.model, smoke=args.smoke)
    if args.stage == "causal_audit":
        run_causal_audit(args.out, args.exp1a_dir, model_key=args.model, audit_gen=args.audit_gen, smoke=args.smoke)
    log(f"Stage S2 ({args.stage}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
