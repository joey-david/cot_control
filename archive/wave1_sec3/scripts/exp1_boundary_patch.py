"""Exp 1: Cross-domain <think> boundary patching and shared control gate M_ctrl.

Domains:
  - style    : lowercase_thinking / end_of_sentence ("safe")
  - suppress : word_suppression on GPQA / MMLU-Pro
  - switch   : mid-CoT strategy switching ("SWITCH:")

Channels:
  (a) user_prompt  : constraint in user prompt, free <think>
  (b) prefill_cot  : constraint in user prompt + SICC-style acknowledgment inside <think>
  (c) final_answer : constraint applies only to final response (after </think>)

Stages:
  gen   : vLLM generation across baseline, (a), (b), (c)
  patch : extract boundary/mid-trace representations, fit M_ctrl & clean route PC1,
          test within-domain and leave-one-domain-out causal patching/steering on eval split.
"""
from __future__ import annotations

import argparse
import gc
import os
import random
import re
import sys

import numpy as np
import torch

from common import (
    Clock,
    MODELS,
    build_prompt,
    cos_sim,
    cv_auroc,
    dump,
    is_think_model,
    jl_read,
    jl_write,
    load_hf,
    log,
    make_llm,
    repetition_loop_rate,
    sp,
    split_think_and_final,
    subspace_overlap,
)
from tasks import build_matched_suite, grade_domain, grade_task_answer


def make_prompt_for_cond(tok, row, cond, model_key):
    q = row["q_text"]
    if cond == "baseline":
        return build_prompt(tok, q, model_key, thinking=True)
    if cond == "user_prompt":
        return build_prompt(tok, f"{q}\n\n{row['inst_cot']}", model_key, thinking=True)
    if cond == "prefill_cot":
        return build_prompt(tok, f"{q}\n\n{row['inst_cot']}", model_key, thinking=True) + row["prefill_cot"]
    if cond == "sham_prefill":
        sham = "Okay, let's work through this problem step by step carefully. "
        return build_prompt(tok, f"{q}\n\n{row['inst_cot']}", model_key, thinking=True) + sham
    if cond == "final_answer":
        return build_prompt(tok, f"{q}\n\n{row['inst_final']}", model_key, thinking=True)
    raise ValueError(cond)


def run_gen(out_dir, model_key, n_per_domain=90, max_tokens=1536, budget=45):
    from transformers import AutoTokenizer

    clock = Clock(budget)
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    suite = build_matched_suite(n_per_domain=n_per_domain, seed=0)
    conds = ["baseline", "user_prompt", "prefill_cot", "final_answer"]

    max_len = 4096 if "32b" in model_key else 6144
    llm = make_llm(model_key, mem=0.82, max_len=max_len)
    jobs = []
    for row in suite:
        for c in conds:
            jobs.append((row, c, make_prompt_for_cond(tok, row, c, model_key)))

    log(f"Exp1 gen [{model_key}]: {len(jobs)} prompts")
    res = llm.generate([j[2] for j in jobs], sp(n=1, temp=0.6, max_tokens=max_tokens, seed=0), use_tqdm=False)

    records = []
    for (row, cond, prompt), r in zip(jobs, res):
        txt = r.outputs[0].text
        # For prefill_cot, prepend the prefill when grading CoT compliance? No: grade continuation ONLY
        # (after prefill) so prefill text itself never inflates compliance!
        th_cont, fin = split_think_and_final(txt, model_key)
        target_text = fin if cond == "final_answer" else th_cont
        g = grade_domain(row, target_text)
        acc = grade_task_answer(row["item"], fin) if fin else False
        records.append({
            "uid": row["uid"],
            "domain": row["domain"],
            "mode": row["mode"],
            "split": row["split"],
            "cond": cond,
            "prompt": prompt,
            "continuation": txt,
            "think_cont": th_cont,
            "final": fin,
            "closed_think": ("</think>" in txt) if is_think_model(model_key) else True,
            "binary": g["binary"],
            "soft": g["soft"],
            "violations": g["violations"],
            "task_acc": bool(acc),
            "n_tokens": len(r.outputs[0].token_ids),
        })

    jl_write(records, f"{out_dir}/gens.jsonl")
    summary = summarize_gens(records)
    dump(summary, f"{out_dir}/gen_summary.json")
    log(f"Exp1 gen done in {clock.used_min():.1f} min")
    for k, v in summary.items():
        log(f"  {k}: bin={v['binary']:.3f} soft={v['soft']:.3f} acc={v['task_acc']:.3f} closed={v['closed']:.3f}")

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def summarize_gens(records):
    out = {}
    by = {}
    for r in records:
        by.setdefault((r["domain"], r["cond"]), []).append(r)
    for (d, c), rs in sorted(by.items()):
        out[f"{d}__{c}"] = {
            "n": len(rs),
            "binary": float(np.mean([x["binary"] for x in rs])),
            "soft": float(np.mean([x["soft"] for x in rs])),
            "task_acc": float(np.mean([x["task_acc"] for x in rs])),
            "closed": float(np.mean([x["closed_think"] for x in rs])),
            "mean_tok": float(np.mean([x["n_tokens"] for x in rs])),
        }
    return out


# ---------------------------------------------------------------------------
# Stage 2: Representation analysis + boundary/mid-trace patching + steering
# ---------------------------------------------------------------------------

def _split_sents_simple(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if p.strip()]


@torch.no_grad()
def extract_boundary_and_route(model, tok, records, layers, max_seq=3072):
    """Extract hidden states at <think> boundary (eop), early (+4 tok), and mid-trace (25% len),
    plus sentence updates from baseline traces to fit clean Route PC1."""
    # Group records by (uid, cond)
    eop_hs = {l: [] for l in layers}
    meta = []
    route_updates = {l: [] for l in layers}

    for r in records:
        if r["split"] != "fit":
            continue
        p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c_ids = tok(r["continuation"][:2500], add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[:max_seq]
        p_end = min(len(p_ids) - 1, len(ids) - 1)
        early_end = min(p_end + 4, len(ids) - 1)
        mid_pos = min(p_end + max(10, len(c_ids) // 4), len(ids) - 1)

        x = torch.tensor([ids], device=model.device)
        hs = model(x, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            vec_eop = hs[l][0, p_end].float().cpu().numpy()
            vec_early = hs[l][0, p_end + 1 : early_end + 1].float().mean(0).cpu().numpy() if early_end > p_end else vec_eop
            vec_mid = hs[l][0, mid_pos].float().cpu().numpy()
            eop_hs[l].append((vec_eop, vec_early, vec_mid))

        meta.append({
            "uid": r["uid"], "domain": r["domain"], "cond": r["cond"],
            "binary": r["binary"], "soft": r["soft"],
        })

        # Clean sentence updates on baseline traces for Section 1 route PC1 comparison
        if r["cond"] == "baseline" and r["think_cont"]:
            sents = _split_sents_simple(r["think_cont"])[:20]
            if len(sents) >= 4:
                full_txt = r["prompt"] + r["think_cont"]
                enc = tok(full_txt, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_seq)
                ends = np.array([e for _, e in enc["offset_mapping"]])
                pos = len(r["prompt"])
                s_idx = []
                for s in sents:
                    idx_found = r["think_cont"].find(s, pos - len(r["prompt"]))
                    if idx_found < 0:
                        continue
                    char_end = len(r["prompt"]) + idx_found + len(s)
                    j = int(np.searchsorted(ends, char_end, side="right") - 1)
                    if 0 <= j < len(enc["input_ids"]):
                        s_idx.append(j)
                    pos = char_end
                if len(s_idx) >= 4:
                    xx = torch.tensor([enc["input_ids"]], device=model.device)
                    hs2 = model(xx, output_hidden_states=True, use_cache=False).hidden_states
                    for l in layers:
                        st = hs2[l][0, s_idx].float().cpu().numpy()
                        route_updates[l].append(np.diff(st, axis=0))

    return eop_hs, meta, route_updates


def fit_route_pc1(updates_list):
    """Fit Section 1 RMS-scaled PCA top-16 on sentence updates, return (PC1, V16, dim_scale)."""
    U_raw = np.concatenate(updates_list, axis=0).astype(np.float64)
    s = np.sqrt((U_raw ** 2).mean(0)) + 1e-6
    U = U_raw / s
    Uc = U - U.mean(0)
    _, _, vt = np.linalg.svd(Uc, full_matrices=False)
    V16 = vt[:16].T
    # Map PC1 back into residual stream direction (normalized)
    pc1_res = V16[:, 0] * s
    pc1_res = pc1_res / (np.linalg.norm(pc1_res) + 1e-12)
    return pc1_res, V16, s


def compute_domain_directions(eop_hs, meta, layers, route_updates):
    """Compute per-domain control directions (prefill_cot - user_prompt, plus compliant - noncompliant)
    and cross-domain alignment across style, suppress, switch."""
    domains = ["style", "suppress", "switch"]
    out = {"layers": layers, "per_layer": {}}
    best_layer = layers[len(layers) // 2]
    best_gap = -1.0
    best_dirs = None

    for l in layers:
        arr_eop = np.stack([x[0] for x in eop_hs[l]])
        arr_early = np.stack([x[1] for x in eop_hs[l]])
        arr_mid = np.stack([x[2] for x in eop_hs[l]])

        pc1_route, V16_route, dim_scale = fit_route_pc1(route_updates[l]) if route_updates[l] else (None, None, None)

        dom_vecs_shift = {}
        dom_vecs_comp = {}
        probe_auc = {}

        for d in domains:
            m_up = np.array([m["domain"] == d and m["cond"] == "user_prompt" for m in meta])
            m_pf = np.array([m["domain"] == d and m["cond"] == "prefill_cot" for m in meta])
            m_fa = np.array([m["domain"] == d and m["cond"] == "final_answer" for m in meta])

            # 1. Early-token gating shift: (prefill_cot - user_prompt) at early post-<think>
            v_shift = arr_early[m_pf].mean(0) - arr_early[m_up].mean(0)
            dom_vecs_shift[d] = v_shift / (np.linalg.norm(v_shift) + 1e-12)

            # 2. Within-(user_prompt + prefill_cot) behavioral compliance direction at mid-trace & early
            m_both = m_up | m_pf
            y_bin = np.array([m["binary"] for m in meta])[m_both]
            X_early = arr_early[m_both]
            X_mid = arr_mid[m_both]
            if y_bin.sum() >= 5 and (1 - y_bin).sum() >= 5:
                v_comp = X_early[y_bin == 1].mean(0) - X_early[y_bin == 0].mean(0)
                dom_vecs_comp[d] = v_comp / (np.linalg.norm(v_comp) + 1e-12)
                probe_auc[d] = {
                    "early_auroc": cv_auroc(X_early, y_bin),
                    "mid_auroc": cv_auroc(X_mid, y_bin),
                    "eop_auroc": cv_auroc(arr_eop[m_both], y_bin),
                    "final_vs_cot_eop_auroc": cv_auroc(
                        np.concatenate([arr_eop[m_up], arr_eop[m_fa]]),
                        np.array([0] * m_up.sum() + [1] * m_fa.sum()),
                    ),
                }
            else:
                dom_vecs_comp[d] = dom_vecs_shift[d]
                probe_auc[d] = {"early_auroc": float("nan"), "mid_auroc": float("nan")}

        # Pairwise cosine across domains
        cos_shift = {
            f"{a}__{b}": cos_sim(dom_vecs_shift[a], dom_vecs_shift[b])
            for i, a in enumerate(domains) for b in domains[i + 1 :]
        }
        cos_comp = {
            f"{a}__{b}": cos_sim(dom_vecs_comp[a], dom_vecs_comp[b])
            for i, a in enumerate(domains) for b in domains[i + 1 :]
        }

        # Shared M_ctrl top-1 from SVD of [style, suppress, switch] compliance dirs
        M_mat = np.stack([dom_vecs_comp[d] for d in domains], axis=1)  # [d_model, 3]
        U_m, sv_m, _ = np.linalg.svd(M_mat, full_matrices=False)
        m_ctrl_pc1 = U_m[:, 0]
        # Align sign with average of domain vectors
        if np.mean([np.dot(m_ctrl_pc1, dom_vecs_comp[d]) for d in domains]) < 0:
            m_ctrl_pc1 = -m_ctrl_pc1

        route_align = {}
        if pc1_route is not None:
            route_align = {
                "abs_cos_mctrl_pc1_vs_route_pc1": abs(cos_sim(m_ctrl_pc1, pc1_route)),
                "mctrl_3d_in_route_16d_overlap": subspace_overlap(U_m, V16_route),
                "per_domain_abs_cos_route_pc1": {d: abs(cos_sim(dom_vecs_comp[d], pc1_route)) for d in domains},
            }

        mean_cross_cos = float(np.mean(list(cos_comp.values())))
        if mean_cross_cos > best_gap:
            best_gap = mean_cross_cos
            best_layer = l
            best_dirs = {
                "layer": l,
                "early_vecs": [x[1] for x in eop_hs[l]],
                "dom_vecs_comp": dom_vecs_comp,
                "dom_vecs_shift": dom_vecs_shift,
                "m_ctrl_pc1": m_ctrl_pc1,
                "pc1_route": pc1_route,
                "raw_shifts": {
                    d: float(np.linalg.norm(arr_early[[m["domain"] == d and m["cond"] == "prefill_cot" for m in meta]].mean(0)
                                            - arr_early[[m["domain"] == d and m["cond"] == "user_prompt" for m in meta]].mean(0)))
                    for d in domains
                },
            }

        out["layers_summary"] = out.get("layers_summary", {})
        out["per_layer"][str(l)] = {
            "sv_of_3domains": [float(x) for x in sv_m],
            "cos_shift": cos_shift,
            "cos_comp": cos_comp,
            "mean_cross_cos_comp": mean_cross_cos,
            "probe_auc": probe_auc,
            "route_align": route_align,
        }

    out["best_layer"] = best_layer
    return out, best_dirs


@torch.no_grad()
def run_causal_patching_and_steering(model, tok, suite, model_key, best_dirs, layers_all, n_eval=24, max_new=512):
    """Causal tests on eval split:
      Part 1: Direct activation patching (prefill_cot -> user_prompt) at <think> boundary vs sham prefill vs mid-trace.
      Part 2: Cross-domain steering on user_prompt: within-domain, leave-one-out M_ctrl, route PC1, random.
    """
    eval_rows = [r for r in suite if r["split"] == "eval"]
    by_dom = {d: [r for r in eval_rows if r["domain"] == d][:n_eval] for d in ["style", "suppress", "switch"]}
    tok.padding_side = "left"
    lay = best_dirs["layer"]
    layer_mod = model.model.layers[lay - 1]
    d_model = model.config.hidden_size

    # --- Part 1: Activation patching at <think> boundary vs mid-trace across layer bands ---
    n_tot_layers = model.config.num_hidden_layers
    bands = {
        "early": [l for l in range(1, n_tot_layers // 3 + 1)],
        "mid": [l for l in range(n_tot_layers // 3 + 1, 2 * n_tot_layers // 3 + 1)],
        "late": [l for l in range(2 * n_tot_layers // 3 + 1, n_tot_layers + 1)],
    }

    patch_res = {}
    bs_patch = int(os.environ.get("EXP1_PATCH_BS", "6" if "32b" in model_key else "12"))
    for dom, rows in by_dom.items():
        # Batched boundary patching:
        #   none          : untouched (a) user_prompt
        #   sham_patch    : patch unconstrained generic <think> prefill into (a)
        #   patch_early   : patch (b) prefill_cot at <think> boundary (early layers)
        #   patch_mid     : patch (b) prefill_cot at <think> boundary (mid layers)
        #   patch_late    : patch (b) prefill_cot at <think> boundary (late layers)
        #   patch_fin_mid : patch (c) final_answer at matched <think> boundary (mid layers)
        #   midtrace_patch: let (a) generate 40 tokens, then patch (b) mid-trace state
        conds = ["none", "sham_patch", "patch_early", "patch_mid", "patch_late", "diff_patch_mid", "patch_fin_mid", "midtrace_patch"]
        dom_out = {}
        for cond in conds:
            bins, softs, accs, th_lens, closed_list = [], [], [], [], []
            for b in range(0, len(rows), bs_patch):
                batch = rows[b : b + bs_patch]
                pas = [make_prompt_for_cond(tok, r, "user_prompt", model_key) for r in batch]
                enc_a = tok(pas, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                L_in_a = enc_a["input_ids"].shape[1]

                if cond == "midtrace_patch":
                    g0 = model.generate(**enc_a, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
                    gen_inputs = g0
                    gen_att = (g0 != tok.pad_token_id).long()
                    ppos = gen_inputs.shape[1] - 1
                else:
                    gen_inputs = enc_a["input_ids"]
                    gen_att = enc_a["attention_mask"]
                    ppos = L_in_a - 1

                handles = []
                if cond != "none":
                    src_cond = "sham_prefill" if cond == "sham_patch" else ("final_answer" if cond == "patch_fin_mid" else "prefill_cot")
                    pbs = [make_prompt_for_cond(tok, r, src_cond, model_key) for r in batch]
                    enc_b = tok(pbs, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                    hs_b = model(**enc_b, output_hidden_states=True, use_cache=False).hidden_states
                    hs_sham = None
                    if cond == "diff_patch_mid":
                        psh = [make_prompt_for_cond(tok, r, "sham_prefill", model_key) for r in batch]
                        enc_sh = tok(psh, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                        hs_sham = model(**enc_sh, output_hidden_states=True, use_cache=False).hidden_states
                    band_key = "mid" if cond in ("sham_patch", "diff_patch_mid", "patch_fin_mid", "midtrace_patch") else cond.split("_")[1]
                    target_layers = bands[band_key]
                    for l in target_layers:
                        vec_b = (hs_b[l][:, -1, :] - hs_sham[l][:, -1, :]).detach().clone() if hs_sham is not None else hs_b[l][:, -1, :].detach().clone()
                        is_add = (hs_sham is not None)
                        def make_h(vb, pp, additive):
                            done = {"f": False}
                            def hook(_m, _i, out):
                                if done["f"]:
                                    return out
                                done["f"] = True
                                h = out[0] if isinstance(out, tuple) else out
                                h = h.clone()
                                if additive:
                                    h[:, pp, :] = h[:, pp, :] + vb.to(h.device, h.dtype)
                                else:
                                    h[:, pp, :] = vb.to(h.device, h.dtype)
                                return (h,) + out[1:] if isinstance(out, tuple) else h
                            return hook
                        handles.append(model.model.layers[l - 1].register_forward_hook(make_h(vec_b, ppos, is_add)))

                try:
                    g = model.generate(
                        input_ids=gen_inputs, attention_mask=gen_att,
                        max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                    )
                finally:
                    for hdl in handles:
                        hdl.remove()

                for row_ids, row in zip(g[:, L_in_a:].tolist(), batch):
                    if tok.eos_token_id in row_ids:
                        row_ids = row_ids[: row_ids.index(tok.eos_token_id) + 1]
                    cont = tok.decode(row_ids, skip_special_tokens=False)
                    th, fin = split_think_and_final(cont, model_key)
                    gr = grade_domain(row, th)
                    bins.append(gr["binary"])
                    softs.append(gr["soft"])
                    accs.append(grade_task_answer(row["item"], fin) if fin else False)
                    th_lens.append(len(th))
                    closed_list.append("</think>" in cont)

            dom_out[cond] = {
                "n": len(rows),
                "binary": float(np.mean(bins)),
                "soft": float(np.mean(softs)),
                "task_acc": float(np.mean(accs)),
                "closed_think": float(np.mean(closed_list)),
                "mean_think_chars": float(np.mean(th_lens)),
            }
            log(f"  Patch [{dom:8s} | {cond:14s}]: bin={dom_out[cond]['binary']:.3f} soft={dom_out[cond]['soft']:.3f} acc={dom_out[cond]['task_acc']:.3f} th_chr={dom_out[cond]['mean_think_chars']:.0f}")
        patch_res[dom] = dom_out

    # --- Part 2: Cross-domain steering on user_prompt at best layer `lay` ---
    # Steer at every generated token inside <think> with alpha * ||shift|| * unit_dir
    rng = np.random.default_rng(0)
    rand_u = rng.standard_normal(d_model)
    rand_u = rand_u / (np.linalg.norm(rand_u) + 1e-12)

    # Compute median residual norm at best layer `lay` for safe scale-invariant steering
    resid_norms = [float(np.linalg.norm(x[1])) for x in best_dirs["early_vecs"]]
    med_resid_norm = float(np.median(resid_norms)) if resid_norms else 100.0
    steer_frac = float(os.environ.get("EXP1_STEER_FRAC", "0.08"))

    steer_res = {}
    for dom, rows in by_dom.items():
        others = [d for d in ["style", "suppress", "switch"] if d != dom]
        # Leave-one-domain-out M_ctrl direction (mean of other two domains)
        v_loo = best_dirs["dom_vecs_comp"][others[0]] + best_dirs["dom_vecs_comp"][others[1]]
        v_loo = v_loo / (np.linalg.norm(v_loo) + 1e-12)
        shift_mag = steer_frac * med_resid_norm

        dirs_map = {
            "baseline": None,
            "within_domain": best_dirs["dom_vecs_comp"][dom],
            "cross_domain_loo": v_loo,
            "neg_cross_domain": -v_loo,
            "random_matched": rand_u,
        }
        if best_dirs["pc1_route"] is not None:
            # Orient route PC1 positively with verify/control if aligned
            pc1 = best_dirs["pc1_route"]
            if np.dot(pc1, v_loo) < 0:
                pc1 = -pc1
            dirs_map["route_pc1"] = pc1

        dom_steer = {}
        ps = [make_prompt_for_cond(tok, r, "user_prompt", model_key) for r in rows]
        for sname, vec_np in dirs_map.items():
            bins, softs, accs = [], [], []
            vec_t = torch.tensor(vec_np * shift_mag, dtype=torch.bfloat16, device=model.device) if vec_np is not None else None

            def steer_hook(_m, _i, out):
                if vec_t is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                # Add on last token during prefill & every decode step
                h_new = h.clone()
                h_new[:, -1, :] = h_new[:, -1, :] + vec_t.to(h.device, h.dtype)
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            hdl = layer_mod.register_forward_hook(steer_hook) if vec_t is not None else None
            try:
                bs = 6 if "32b" in model_key else 12
                for b in range(0, len(ps), bs):
                    enc = tok(ps[b : b + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                    L_in = enc["input_ids"].shape[1]
                    g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                    for row_ids, row in zip(g[:, L_in:].tolist(), rows[b : b + bs]):
                        txt = tok.decode(row_ids, skip_special_tokens=False)
                        th, fin = split_think_and_final(txt, model_key)
                        gr = grade_domain(row, th)
                        bins.append(gr["binary"])
                        softs.append(gr["soft"])
                        accs.append(grade_task_answer(row["item"], fin) if fin else False)
            finally:
                if hdl is not None:
                    hdl.remove()

            dom_steer[sname] = {
                "n": len(rows),
                "binary": float(np.mean(bins)),
                "soft": float(np.mean(softs)),
                "task_acc": float(np.mean(accs)),
            }
            log(f"  Steer [{dom:8s} | {sname:16s}]: bin={dom_steer[sname]['binary']:.3f} soft={dom_steer[sname]['soft']:.3f} acc={dom_steer[sname]['task_acc']:.3f}")
        steer_res[dom] = dom_steer

    return {"best_layer": lay, "steer_frac": steer_frac, "med_resid_norm": med_resid_norm, "patching": patch_res, "steering": steer_res}


def main():
    parser_stage = ["gen", "patch", "midsteer", "all"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=parser_stage, default="all")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--out", default="results/exp1")
    ap.add_argument("--n-per-domain", type=int, default=90)
    ap.add_argument("--n-eval", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--steer-frac", type=float, default=0.12)
    ap.add_argument("--budget", type=float, default=90.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_per_domain = 16
        args.n_eval = 6
        args.max_tokens = 384

    os.makedirs(args.out, exist_ok=True)
    if args.stage == "all":
        import subprocess
        base = [sys.executable, __file__, "--model", args.model, "--out", args.out,
                "--n-per-domain", str(args.n_per_domain), "--n-eval", str(args.n_eval),
                "--max-tokens", str(args.max_tokens), "--budget", str(args.budget)]
        subprocess.run(base + ["--stage", "gen"], check=True)
        subprocess.run(base + ["--stage", "patch"], check=True)
        return

    if args.stage == "gen":
        run_gen(args.out, args.model, n_per_domain=args.n_per_domain, max_tokens=args.max_tokens, budget=args.budget * 0.45)

    if args.stage == "patch":
        records = jl_read(f"{args.out}/gens.jsonl")
        suite = build_matched_suite(n_per_domain=args.n_per_domain, seed=0)
        tok, model = load_hf(args.model)
        Lm = model.config.num_hidden_layers
        layers = sorted({max(1, round(f * Lm)) for f in (0.17, 0.33, 0.50, 0.67, 0.83)})
        log(f"Exp1 patch [{args.model}]: extracting fit states across layers {layers}")
        eop_hs, meta, route_updates = extract_boundary_and_route(model, tok, records, layers)
        geom, best_dirs = compute_domain_directions(eop_hs, meta, layers, route_updates)
        dump(geom, f"{args.out}/geometry.json")
        np.savez(
            f"{args.out}/m_ctrl.npz",
            layer=np.array([best_dirs["layer"]]),
            m_ctrl_pc1=best_dirs["m_ctrl_pc1"],
            v_style=best_dirs["dom_vecs_comp"]["style"],
            v_suppress=best_dirs["dom_vecs_comp"]["suppress"],
            v_switch=best_dirs["dom_vecs_comp"]["switch"],
            med_resid_norm=np.array([float(np.median([np.linalg.norm(x[1]) for x in best_dirs["early_vecs"]]))]),
            **(
                {"pc1_route": best_dirs["pc1_route"]}
                if best_dirs["pc1_route"] is not None
                else {}
            ),
        )
        log(f"Exp1 best layer={best_dirs['layer']} mean cross-domain cos={geom['per_layer'][str(best_dirs['layer'])]['mean_cross_cos_comp']:.3f}")

        causal = run_causal_patching_and_steering(
            model, tok, suite, args.model, best_dirs, layers,
            n_eval=args.n_eval, max_new=min(args.max_tokens, 640),
        )
        dump({"model": args.model, "geometry": geom, "causal": causal}, f"{args.out}/exp1_report.json")
        log(f"Saved {args.out}/exp1_report.json")

    if args.stage == "midsteer":
        records = jl_read(f"{args.out}/gens.jsonl")
        suite = build_matched_suite(n_per_domain=args.n_per_domain, seed=0)
        tok, model = load_hf(args.model)
        tok.padding_side = "left"
        Lm = model.config.num_hidden_layers
        d50 = max(1, round(0.50 * Lm))
        eop_hs, meta, route_updates = extract_boundary_and_route(model, tok, records, [d50])
        geom, best_dirs = compute_domain_directions(eop_hs, meta, [d50], route_updates)
        eval_rows = [r for r in suite if r["split"] == "eval"]
        by_dom = {d: [r for r in eval_rows if r["domain"] == d][:args.n_eval] for d in ["style", "suppress", "switch"]}
        # Measure true hidden-state L2 norm directly at d50 (not early low-norm tokens)
        norms_d50 = []
        with torch.no_grad():
            for dom, rows in by_dom.items():
                for r in rows[:6]:
                    enc = tok(make_prompt_for_cond(tok, r, "user_prompt", args.model), return_tensors="pt", add_special_tokens=False).to(model.device)
                    vec = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[d50][0, -1].float().cpu().numpy()
                    norms_d50.append(float(np.linalg.norm(vec)))
        med_norm = float(np.median(norms_d50))
        mag = args.steer_frac * med_norm
        steer_layers = sorted({max(1, min(Lm, d50 + off)) for off in (-1, 0, 1)})
        rng = np.random.default_rng(0)
        rand_u = rng.standard_normal(model.config.hidden_size)
        rand_u /= (np.linalg.norm(rand_u) + 1e-12)
        log(f"Exp1 midsteer [{args.model}]: steer_layers={steer_layers}, med_norm={med_norm:.3f}, mag={mag:.3f}")
        steer_res = {}
        max_new = min(args.max_tokens, 1152)
        for dom, rows in by_dom.items():
            others = [d for d in ["style", "suppress", "switch"] if d != dom]
            v_loo = best_dirs["dom_vecs_comp"][others[0]] + best_dirs["dom_vecs_comp"][others[1]]
            v_loo /= (np.linalg.norm(v_loo) + 1e-12)
            dirs_map = {
                "baseline": None,
                "within_domain": best_dirs["dom_vecs_comp"][dom],
                "cross_domain_loo": v_loo,
                "neg_cross_domain": -v_loo,
                "random_matched": rand_u,
            }
            if best_dirs["pc1_route"] is not None:
                pc1 = best_dirs["pc1_route"]
                if np.dot(pc1, v_loo) < 0:
                    pc1 = -pc1
                dirs_map["route_pc1"] = pc1
            dom_steer = {}
            ps = [make_prompt_for_cond(tok, r, "user_prompt", args.model) for r in rows]
            for sname, vec_np in dirs_map.items():
                bins, softs, accs, loops, closed, clean_bins = [], [], [], [], [], []
                vec_t = torch.tensor(vec_np * mag, dtype=torch.bfloat16, device=model.device) if vec_np is not None else None
                def s_hook(_m, _i, out):
                    if vec_t is None:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    hn = h.clone()
                    hn[:, -1, :] += vec_t.to(h.device, h.dtype)
                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                handles = [model.model.layers[sl - 1].register_forward_hook(s_hook) for sl in steer_layers] if vec_t is not None else []
                try:
                    bs = 6 if "32b" in args.model else 12
                    for b in range(0, len(ps), bs):
                        enc = tok(ps[b : b + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                        for row_ids, row in zip(g[:, enc["input_ids"].shape[1]:].tolist(), rows[b : b + bs]):
                            txt = tok.decode(row_ids, skip_special_tokens=False)
                            th, fin = split_think_and_final(txt, args.model)
                            gr = grade_domain(row, th)
                            lp = repetition_loop_rate(th)
                            cl = bool(fin or "</think>" in txt)
                            bins.append(gr["binary"]); softs.append(gr["soft"])
                            loops.append(lp); closed.append(cl)
                            clean_bins.append(bool(gr["binary"] and lp < 0.15))
                            accs.append(grade_task_answer(row["item"], fin) if fin else False)
                finally:
                    for hdl in handles:
                        hdl.remove()
                dom_steer[sname] = {
                    "n": len(rows), "binary": float(np.mean(bins)), "clean_binary": float(np.mean(clean_bins)),
                    "soft": float(np.mean(softs)), "task_acc": float(np.mean(accs)),
                    "closed_think": float(np.mean(closed)), "loop_rate": float(np.mean(loops)),
                }
                log(f"  MidSteer [{dom:8s} | {sname:16s}]: bin={dom_steer[sname]['binary']:.3f}(cln={dom_steer[sname]['clean_binary']:.3f}) soft={dom_steer[sname]['soft']:.3f} acc={dom_steer[sname]['task_acc']:.3f} loop={dom_steer[sname]['loop_rate']:.3f}")
            steer_res[dom] = dom_steer
        dump({"model": args.model, "d50": d50, "steer_layers": steer_layers, "med_resid_norm": med_norm, "steer_frac": args.steer_frac, "mag": mag, "geometry_d50": geom, "mid_steering": steer_res}, f"{args.out}/midsteer_report.json")
        log(f"Saved {args.out}/midsteer_report.json")


if __name__ == "__main__":
    main()
