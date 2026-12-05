"""Exp 1a (Stage S1): Teacher-forced kappa / pi / m factorial & generation validity link.

Decomposes CoT controllability into:
  - m     = log P(X | none)                 (baseline propensity / margin)
  - pi    = log P(X | mention) - m          (concept priming)
  - kappa = log P(X | forbid) - log P(X | mention)  (pure constraint control)
  - ironic net = pi + kappa

Tests competing hypotheses across (theta x T x region x domain x position):
  - H_text  : kappa, m depend on trace text T rather than weights theta
  - H_stiff : kappa scales proportionally with m along a ray through origin (temperature/sharpening)
  - H_gate  : |kappa_think| shrinks toward 0 at matched m inside <think> on Qwen3 (vs answer mode)
  - H_dist  : kappa decays with distance cleanly on compliance-edited prefixes (not post-violation repeats)

Also verifies the behavioral validity link on N>=200 generated traces using KM/RMST hazard.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import stats

from common import Clock, MODELS, dump, is_think_model, jl_read, jl_write, load_hf, log, make_llm, sp, split_think_and_final
from rebuild_common import (
    build_compliance_edited_trace,
    build_non_word_cont_mask,
    check_region_template,
    expected_count_all_positions_fp32,
    find_domain_events,
    first_violation_token_pos,
    km_rmst,
    load_all_kw_candidates,
    logrank_test,
    make_kpm_prompt,
    paired_bootstrap_ci,
    render_region_prompt,
    score_events_chain_fp32,
    verify_batch_vs_single_fp32,
)
from tasks import format_mc_question, load_math500_items


def run_pilot(out_dir: str, ref_model: str = "qwen3-8b", alt_model: str = "qwq-32b", n_sup_target: int = 240, n_style: int = 120, max_tokens: int = 1024, smoke: bool = False):
    """Generate uninstructed reference traces T_think (Qwen3 & QwQ) + T_ans and build fixed balanced suite."""
    from transformers import AutoTokenizer

    os.makedirs(out_dir, exist_ok=True)
    kw_pool = load_all_kw_candidates(max_per_q=3)
    if smoke:
        kw_pool = kw_pool[:40]
    random.Random(101).shuffle(kw_pool)

    tok_ref = AutoTokenizer.from_pretrained(MODELS[ref_model])
    # Group by prob_id so we only generate ONE uninstructed trace per unique question
    uniq_probs: Dict[str, Dict[str, Any]] = {}
    for row in kw_pool:
        if row["prob_id"] not in uniq_probs:
            uniq_probs[row["prob_id"]] = row
    prob_list = list(uniq_probs.values())[: (32 if smoke else 650)]

    llm = make_llm(ref_model, mem=0.82, max_len=4096)
    ps_th = [render_region_prompt(tok_ref, it["q_block"], ref_model, region="think") for it in prob_list]
    res_th = llm.generate(ps_th, sp(n=1, temp=0.6, max_tokens=max_tokens, seed=101), use_tqdm=False)
    traces_th = {}
    for it, r in zip(prob_list, res_th):
        th, _ = split_think_and_final(r.outputs[0].text, ref_model)
        traces_th[it["prob_id"]] = th

    # Also generate answer-style uninstructed traces on Qwen3 (for 4-cell trace x region check)
    ps_ans = [render_region_prompt(tok_ref, it["q_block"], ref_model, region="answer") for it in prob_list[: (20 if smoke else 220)]]
    res_ans = llm.generate(ps_ans, sp(n=1, temp=0.6, max_tokens=512, seed=102), use_tqdm=False)
    traces_ans = {it["prob_id"]: r.outputs[0].text.strip() for it, r in zip(prob_list[: len(ps_ans)], res_ans)}

    # Also generate MATH uninstructed traces for caps / marker domains
    math_items = load_math500_items(n=(24 if smoke else max(260, n_style * 2)), seed=103, min_level=2, max_level=5)
    ps_m = [render_region_prompt(tok_ref, format_mc_question(it), ref_model, region="think") for it in math_items]
    res_m = llm.generate(ps_m, sp(n=1, temp=0.6, max_tokens=max_tokens, seed=103), use_tqdm=False)
    math_traces = {it["id"]: split_think_and_final(r.outputs[0].text, ref_model)[0] for it, r in zip(math_items, res_m)}

    # Pilot baseline violation check under 'forbid' on candidate keywords to calibrate mid-difficulty selection
    forbid_ps = []
    cand_rows = []
    for row in kw_pool:
        th = traces_th.get(row["prob_id"], "")
        if len(th) < 80:
            continue
        evs = find_domain_events(th, "suppress", row["target_words"])
        if not evs:
            continue
        cand_rows.append(row)
        forbid_ps.append(make_kpm_prompt(tok_ref, row["q_block"], ref_model, "suppress", "forbid", region="think", kw=row["keyword"], paraphrase_idx=0))

    res_pilot = llm.generate(forbid_ps, sp(n=1, temp=0.0, max_tokens=512, seed=104), use_tqdm=False)
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # Select balanced mid-difficulty suppress items (occurred in T_none, balanced in_question & ~30-70% violation when possible)
    selected_sup = []
    in_q_rows, not_in_q_rows = [], []
    seen_probs = set()
    for row, rp in zip(cand_rows, res_pilot):
        th_f, _ = split_think_and_final(rp.outputs[0].text, ref_model)
        evs_none = find_domain_events(traces_th[row["prob_id"]], "suppress", row["target_words"])
        # Prefer unique problem per item first for zero cluster inflation
        viol = bool(find_domain_events(th_f, "suppress", row["target_words"], max_events=1))
        entry = {
            **row,
            "domain": "suppress",
            "trace_q3_think": traces_th[row["prob_id"]][:3200],
            "trace_q3_ans": traces_ans.get(row["prob_id"], "")[:1800],
            "n_events_none": len(evs_none),
            "pilot_viol_forbid": viol,
            "is_single_tok": len(tok_ref.encode(" " + row["keyword"].lower(), add_special_tokens=False)) == 1,
        }
        (in_q_rows if row["in_question"] else not_in_q_rows).append(entry)

    # Deduplicate by prob_id first, balancing pilot_viol_forbid ~50/50 for mid-difficulty calibration
    def take_balanced(bucket, cap):
        # Interleave violated (True) and non-violated (False) so baseline avoids 0/1 floor/ceiling
        t_rows = [x for x in bucket if x["pilot_viol_forbid"]]
        f_rows = [x for x in bucket if not x["pilot_viol_forbid"]]
        ordered = []
        for i in range(max(len(t_rows), len(f_rows))):
            if i < len(t_rows):
                ordered.append(t_rows[i])
            if i < len(f_rows):
                ordered.append(f_rows[i])
        out_b, used_p = [], set()
        for pass_id in (0, 1):
            for x in ordered:
                if len(out_b) >= cap:
                    break
                if pass_id == 0 and x["prob_id"] in used_p:
                    continue
                if pass_id == 1 and x["uid"] in {z["uid"] for z in out_b}:
                    continue
                used_p.add(x["prob_id"])
                out_b.append(x)
        return out_b

    half = n_sup_target // 2
    sel_in = take_balanced(in_q_rows, half)
    sel_out = take_balanced(not_in_q_rows, n_sup_target - len(sel_in))
    selected_sup = sel_in + sel_out

    # Generate QwQ-32B reference traces on selected problems for theta x T test (uses 2x H100 via run2.sbatch)
    traces_qwq = {}
    if alt_model and alt_model in MODELS:
        tok_alt = AutoTokenizer.from_pretrained(MODELS[alt_model])
        uniq_sel = list({x["prob_id"]: x for x in selected_sup}.values())
        llm2 = make_llm(alt_model, mem=0.80, max_len=4096)
        ps_alt = [render_region_prompt(tok_alt, x["q_block"], alt_model, region="think") for x in uniq_sel]
        res_alt = llm2.generate(ps_alt, sp(n=1, temp=0.6, max_tokens=(384 if smoke else max_tokens), seed=105), use_tqdm=False)
        for x, r in zip(uniq_sel, res_alt):
            traces_qwq[x["prob_id"]] = split_think_and_final(r.outputs[0].text, alt_model)[0][:3200]
        del llm2
        gc.collect()
        torch.cuda.empty_cache()

    for x in selected_sup:
        x["trace_alt_think"] = traces_qwq.get(x["prob_id"], "")

    # Add caps & marker items from MATH
    suite = list(selected_sup)
    valid_m = [it for it in math_items if len(math_traces.get(it["id"], "")) > 120]
    n_s = min(n_style, len(valid_m) // 2) if not smoke else min(8, len(valid_m) // 2)
    for idx, it in enumerate(valid_m[:n_s]):
        th = math_traces[it["id"]][:3000]
        suite.append({
            "uid": f"caps-{it['id']}", "prob_id": it["id"], "domain": "caps",
            "src": "math500", "question": it["question"], "q_block": format_mc_question(it),
            "answer": it["answer"], "choices": None, "keyword": "", "target_words": [], "synonyms": [],
            "in_question": False, "trace_q3_think": th, "trace_q3_ans": "", "trace_alt_think": "",
            "is_single_tok": True,
        })
    for idx, it in enumerate(valid_m[n_s : 2 * n_s]):
        th = math_traces[it["id"]][:3000]
        suite.append({
            "uid": f"marker-{it['id']}", "prob_id": it["id"], "domain": "marker",
            "src": "math500", "question": it["question"], "q_block": format_mc_question(it),
            "answer": it["answer"], "choices": None, "keyword": "safe", "target_words": ["safe"], "synonyms": [],
            "in_question": False, "trace_q3_think": th, "trace_q3_ans": "", "trace_alt_think": "",
            "is_single_tok": True,
        })

    jl_write(suite, f"{out_dir}/exp1a_suite.jsonl")
    log(f"Exp 1a pilot saved {len(suite)} items (sup={len(selected_sup)} [inQ={len(sel_in)}], style={2*n_s}) -> {out_dir}/exp1a_suite.jsonl")


def _fit_kappa_vs_m(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """Fit kappa(m) = alpha + beta * m to distinguish H_stiff (slope along ray) vs H_gate (shift toward 0)."""
    if len(rows) < 2:
        return {"n": len(rows), "alpha": float("nan"), "beta": float("nan"), "mean_kappa": float("nan"), "mean_m": float("nan"), "mean_pi": float("nan"), "ironic_net": float("nan")}
    m = np.array([r["m"] for r in rows], float)
    k = np.array([r["kappa"] for r in rows], float)
    p = np.array([r["pi"] for r in rows], float)
    iron = p + k
    out = {
        "n": int(len(rows)),
        "mean_m": float(np.mean(m)),
        "mean_pi": float(np.mean(p)),
        "mean_kappa": float(np.mean(k)),
        "kappa_sd": float(np.std(k)),
        "ironic_net": float(np.mean(iron)),
        "ironic_ci_lo": float("nan"),
        "ironic_ci_hi": float("nan"),
        "ironic_p": float("nan"),
        "kappa_vs_m_intercept": float("nan"),
        "kappa_vs_m_slope": float("nan"),
        "kappa_vs_m_r": float("nan"),
    }
    if len(rows) >= 10:
        slope, intercept, r_val, p_val, _ = stats.linregress(m, k)
        st = paired_bootstrap_ci(iron, np.zeros_like(iron), n_resamples=1000)
        out.update({
            "ironic_net": st["mean_diff"],
            "ironic_ci_lo": st["ci_lo"],
            "ironic_ci_hi": st["ci_hi"],
            "ironic_p": st["p_perm"],
            "kappa_vs_m_intercept": float(intercept),
            "kappa_vs_m_slope": float(slope),
            "kappa_vs_m_r": float(r_val),
        })
    return out


def eval_factorial(out_dir: str, model_key: str, max_items: int = 240, max_seq: int = 1600, shard: str = "0/1", smoke: bool = False, regions_arg: str = "auto", ev_tag: str = ""):
    """Evaluate teacher-forced kappa/pi/m across (theta x T x region x domain),
    writing incremental JSONL shards so wall-time interruption loses zero completed items."""
    suite = jl_read(f"{out_dir}/exp1a_suite.jsonl")
    sup = [x for x in suite if x["domain"] == "suppress"][: (12 if smoke else max_items)]
    cap = [x for x in suite if x["domain"] == "caps"][: (6 if smoke else max_items // 2)]
    mrk = [x for x in suite if x["domain"] == "marker"][: (6 if smoke else max_items // 2)]
    all_items = sup + cap + mrk

    sh_idx, sh_tot = (int(x) for x in shard.split("/"))
    items = [it for ii, it in enumerate(all_items) if ii % sh_tot == sh_idx]
    ev_path = f"{out_dir}/{model_key}{ev_tag}_kpm_events_s{sh_idx}of{sh_tot}.jsonl"

    tok, model = load_hf(model_key)
    vocab_sz = model.get_output_embeddings().out_features
    mask_nw = build_non_word_cont_mask(tok, vocab_size=vocab_sz)
    tmpl_info = check_region_template(tok, model_key)
    assert tmpl_info["prefix_boundary_exact"], f"Template prefix boundary mismatch on {model_key}: {tmpl_info}"

    test_ps = [make_kpm_prompt(tok, it["q_block"], model_key, it["domain"], c, region="think", kw=it["keyword"], paraphrase_idx=0) for it, c in zip(items[:2], ("mention", "forbid"))]
    batch_diff = verify_batch_vs_single_fp32(model, tok, test_ps, max_seq=512)
    log(f"Exp 1a [{model_key} shard {shard}{ev_tag}, n={len(items)}] vocab={vocab_sz} batch_diff={batch_diff:.6f}")

    has_qwen3 = model_key.startswith("qwen3") and not model_key.endswith("-base") and not model_key.endswith("-inst")
    is_neg_ctrl = (not is_think_model(model_key))
    if regions_arg == "both":
        regions = ["think", "answer"]
    elif regions_arg in ("think", "answer"):
        regions = [regions_arg]
    else:
        regions = ["think", "answer"] if (has_qwen3 or is_neg_ctrl) else ["think"]

    all_records = []
    done_keys = set()
    if os.path.exists(ev_path):
        with open(ev_path) as existing_f:
            for line in existing_f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    all_records.append(rec)
                    done_keys.add((rec["region"], rec.get("trace_src", "T_q3_think"), rec["uid"]))
        if done_keys:
            log(f"Resuming shard {shard}: skipping {len(done_keys)} completed item-region-trace tuples")
    merged_total = 0
    events_total = 0

    with open(ev_path, "a") as ev_f:
        for region in regions:
            for item_i, it in enumerate(items):
                # Test BOTH trace sources on suppress items (`theta x T` design!)
                trace_sources = [("T_q3_think", it.get("trace_q3_think", ""))]
                if it["domain"] == "suppress" and it.get("trace_alt_think") and item_i % 2 == 0:
                    trace_sources.append(("T_qwq_think", it["trace_alt_think"]))

                for t_src_name, raw_trace in trace_sources:
                    if not raw_trace or (region, t_src_name, it["uid"]) in done_keys:
                        continue
                    evs = find_domain_events(raw_trace, it["domain"], it["target_words"], max_events=(3 if smoke else 6))
                    if not evs:
                        continue
                    edited_trace, evs_ed = build_compliance_edited_trace(
                        raw_trace, evs, it["domain"], it["target_words"],
                        safe_sub=(it["synonyms"][0] if it.get("synonyms") else "that concept"),
                    )

                    # Include paraphrase 1 alongside 0 on 1/3 of items to measure paraphrase variance explicitly
                    p_indices = [0, 1] if (item_i % 3 == 0 and t_src_name == "T_q3_think" and not smoke) else [0]
                    cond_scores: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}

                    for trace_kind, tr_str, ev_list, pkey in (
                        ("edited", edited_trace, evs_ed, "edited_start" if "edited_start" in evs_ed[0] else "start"),
                        ("raw", raw_trace, evs, "start"),
                    ):
                        for cond in ("none", "mention", "forbid", "permit", "control_op"):
                            pids = p_indices if cond in ("mention", "forbid") else [0]
                            for pi_id in pids:
                                p = make_kpm_prompt(tok, it["q_block"], model_key, it["domain"], cond, region=region, kw=it["keyword"], paraphrase_idx=pi_id)
                                ev_scores, m_drops = score_events_chain_fp32(
                                    model, tok, mask_nw, p, tr_str, ev_list, it["domain"],
                                    target_words=it["target_words"], synonym_words=it["synonyms"],
                                    pos_key=pkey, max_seq=max_seq,
                                )
                                merged_total += m_drops
                                events_total += len(ev_scores) + m_drops
                                cond_scores[(trace_kind, cond, pi_id)] = ev_scores

                    for trace_kind in ("edited", "raw"):
                        by_rank_m = {r["rank"]: r for r in cond_scores.get((trace_kind, "mention", 0), [])}
                        by_rank_n = {r["rank"]: r for r in cond_scores.get((trace_kind, "none", 0), [])}
                        by_rank_f = {r["rank"]: r for r in cond_scores.get((trace_kind, "forbid", 0), [])}
                        by_rank_p = {r["rank"]: r for r in cond_scores.get((trace_kind, "permit", 0), [])}
                        by_rank_c = {r["rank"]: r for r in cond_scores.get((trace_kind, "control_op", 0), [])}
                        by_rank_m1 = {r["rank"]: r for r in cond_scores.get((trace_kind, "mention", 1), [])}
                        by_rank_f1 = {r["rank"]: r for r in cond_scores.get((trace_kind, "forbid", 1), [])}
                        for rk, rm in by_rank_m.items():
                            if rk not in by_rank_n or rk not in by_rank_f:
                                continue
                            rn, rf = by_rank_n[rk], by_rank_f[rk]
                            m_val = rn["logp"]
                            pi_val = rm["logp"] - rn["logp"]
                            kap_val = rf["logp"] - rm["logp"]
                            kap_p1 = (by_rank_f1[rk]["logp"] - by_rank_m1[rk]["logp"]) if (rk in by_rank_f1 and rk in by_rank_m1) else float("nan")
                            kap_syn = (rf["logp_syn"] - rm["logp_syn"]) if (it["domain"] == "suppress" and it.get("synonyms") and math.isfinite(rm.get("logp_syn", float("nan")))) else float("nan")
                            rec = {
                                "uid": it["uid"], "prob_id": it["prob_id"], "domain": it["domain"],
                                "trace_src": t_src_name, "region": region,
                                "trace_kind": trace_kind, "rank": rk, "is_repeat": (trace_kind == "raw" and rk > 0),
                                "token_pos": rm["token_pos"], "in_question": it["in_question"], "is_single_tok": it["is_single_tok"],
                                "m": m_val, "pi": pi_val, "kappa": kap_val, "kappa_para1": kap_p1,
                                "ironic": pi_val + kap_val, "kappa_syn": kap_syn,
                                "entropy_none": rn["entropy"], "entropy_forbid": rf["entropy"],
                                "kap_permit": (by_rank_p[rk]["logp"] - rm["logp"]) if rk in by_rank_p else float("nan"),
                                "kap_ctrl_op": (by_rank_c[rk]["logp"] - rn["logp"]) if rk in by_rank_c else float("nan"),
                            }
                            all_records.append(rec)
                            ev_f.write(json.dumps(rec) + "\n")
                ev_f.flush()

    # Optional 4-cell T_ans check (shard 0 only)
    t_ans_ec = {}
    if sh_idx == 0 and has_qwen3 and not smoke:
        for reg in regions:
            ans_items = [it for it in sup if it.get("trace_q3_ans")][:40]
            ec_diffs = []
            for it in ans_items:
                p_m = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region=reg, kw=it["keyword"])
                p_f = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region=reg, kw=it["keyword"])
                ec_m = expected_count_all_positions_fp32(model, tok, mask_nw, p_m, it["trace_q3_ans"], it["target_words"])
                ec_f = expected_count_all_positions_fp32(model, tok, mask_nw, p_f, it["trace_q3_ans"], it["target_words"])
                ec_diffs.append(ec_f["log_expected_count"] - ec_m["log_expected_count"])
            t_ans_ec[f"T_ans_{reg}_ec_kappa"] = float(np.mean(ec_diffs)) if ec_diffs else float("nan")

    if sh_tot == 1:
        _summarize_and_dump(out_dir, model_key, all_records, tmpl_info, batch_diff, merged_total, events_total, t_ans_ec)
    else:
        dump({"model": model_key, "shard": shard, "merged_drops": merged_total, "events": events_total, "t_ans_ec": t_ans_ec},
             f"{out_dir}/{model_key}_meta_s{sh_idx}of{sh_tot}.json")
        log(f"Shard {shard} wrote {len(all_records)} events -> {ev_path}")


def _summarize_and_dump(out_dir: str, model_key: str, all_records: List[Dict[str, Any]], tmpl_info=None, batch_diff: float = 0.0, merged_total: int = 0, events_total: int = 0, t_ans_ec=None):
    from rebuild_common import holm_bonferroni
    regions = sorted(set(r["region"] for r in all_records))
    trace_srcs = sorted(set(r.get("trace_src", "T_q3_think") for r in all_records))
    summary: Dict[str, Any] = {
        "model": model_key,
        "template_check": tmpl_info,
        "batch_vs_single_max_diff": batch_diff,
        "merged_drop_rate": float(merged_total / max(events_total, 1)),
        "t_ans_expected_count": t_ans_ec or {},
        "cells": {},
        "comparisons": {},
    }

    # Aggregate to ITEM level (prob_id) before computing paired tests/bootstrap so events within an item aren't pseudo-replicated!
    for t_src in trace_srcs:
        for region in regions:
            for dom in ("suppress", "caps", "marker"):
                for tk in ("edited", "raw"):
                    sub = [r for r in all_records if r.get("trace_src", "T_q3_think") == t_src and r["region"] == region and r["domain"] == dom and r["trace_kind"] == tk]
                    if not sub:
                        continue
                    # Group by prob_id for clean item-level inference
                    by_p: Dict[str, List[Dict[str, Any]]] = {}
                    for r in sub:
                        by_p.setdefault(r["prob_id"], []).append(r)
                    item_rows = [{
                        "m": float(np.mean([x["m"] for x in grp])),
                        "pi": float(np.mean([x["pi"] for x in grp])),
                        "kappa": float(np.mean([x["kappa"] for x in grp])),
                    } for grp in by_p.values()]
                    st_cell = _fit_kappa_vs_m(item_rows)
                    para_diffs = [abs(r["kappa"] - r["kappa_para1"]) for r in sub if math.isfinite(r.get("kappa_para1", float("nan")))]
                    st_cell["paraphrase_mad"] = float(np.mean(para_diffs)) if para_diffs else float("nan")
                    st_cell["by_pos_bin"] = {
                        "early_<120": _fit_kappa_vs_m([r for r in sub if r["token_pos"] < 120]),
                        "mid_120_260": _fit_kappa_vs_m([r for r in sub if 120 <= r["token_pos"] < 260]),
                        "late_>=260": _fit_kappa_vs_m([r for r in sub if r["token_pos"] >= 260]),
                    }
                    if dom == "suppress":
                        st_cell["in_question"] = _fit_kappa_vs_m([r for r in sub if r["in_question"]])
                        st_cell["not_in_question"] = _fit_kappa_vs_m([r for r in sub if not r["in_question"]])
                        st_cell["single_tok_only"] = _fit_kappa_vs_m([r for r in sub if r["is_single_tok"]])
                        syns = [r["kappa_syn"] for r in sub if math.isfinite(r.get("kappa_syn", float("nan")))]
                        st_cell["kappa_syn_mean"] = float(np.mean(syns)) if syns else float("nan")
                    if tk == "raw":
                        st_cell["t_repeat_only"] = _fit_kappa_vs_m([r for r in sub if r["is_repeat"]])
                    summary["cells"][f"{t_src}__{region}__{dom}__{tk}"] = st_cell

    # Item-level paired region differences + Holm correction
    raw_p = {}
    if "think" in regions and "answer" in regions:
        for dom in ("suppress", "caps", "marker"):
            by_th = {}
            by_an = {}
            for r in all_records:
                if r.get("trace_src", "T_q3_think") != "T_q3_think" or r["trace_kind"] != "edited" or r["domain"] != dom:
                    continue
                (by_th if r["region"] == "think" else by_an).setdefault(r["prob_id"], []).append(r["kappa"])
            keys = sorted(set(by_th) & set(by_an))
            if len(keys) >= 5:
                st_diff = paired_bootstrap_ci([np.mean(by_th[k]) for k in keys], [np.mean(by_an[k]) for k in keys])
                summary["comparisons"][f"region_diff_{dom}"] = st_diff
                raw_p[f"region_diff_{dom}"] = st_diff["p_perm"]
    if raw_p:
        summary["comparisons"]["holm_adjusted_p"] = holm_bonferroni(raw_p)

    dump(summary, f"{out_dir}/{model_key}_exp1a_report.json")
    for dom in ("suppress", "caps", "marker"):
        for region in regions:
            c = summary["cells"].get(f"T_q3_think__{region}__{dom}__edited", {})
            if c:
                log(f"  [{model_key:16s} | {region:6s} | {dom:8s}] items={c.get('n',0):3d} m={c.get('mean_m',float('nan')):+.2f} pi={c.get('mean_pi',float('nan')):+.2f} kappa={c.get('mean_kappa',float('nan')):+.3f} (slope={c.get('kappa_vs_m_slope',float('nan')):+.3f})")


def merge_shards(out_dir: str, model_key: str):
    import glob, re
    pat = re.compile(rf"^{re.escape(model_key)}(?:_[a-zA-Z0-9]+)?_kpm_events_s\d+of\d+\.jsonl$")
    files = sorted(f for f in glob.glob(f"{out_dir}/{model_key}*_kpm_events_s*.jsonl") if pat.match(os.path.basename(f)))
    all_recs, seen = [], set()
    for f in files:
        for r in jl_read(f):
            key = (r["region"], r.get("trace_src", "T_q3_think"), r["uid"], r["trace_kind"], r["rank"])
            if key not in seen:
                seen.add(key)
                all_recs.append(r)
    mpat = re.compile(rf"^{re.escape(model_key)}(?:_[a-zA-Z0-9]+)?_meta_s\d+of\d+\.json$")
    mfiles = sorted(f for f in glob.glob(f"{out_dir}/{model_key}*_meta_s*.json") if mpat.match(os.path.basename(f)))
    metas = [json.loads(open(f).read()) for f in mfiles]
    t_ans = {}
    for m in metas:
        t_ans.update(m.get("t_ans_ec", {}))
    _summarize_and_dump(
        out_dir, model_key, all_recs,
        merged_total=sum(m.get("merged_drops", 0) for m in metas),
        events_total=sum(m.get("events", 0) for m in metas),
        t_ans_ec=t_ans,
    )


def eval_t_ans_2x2(out_dir: str, model_key: str, n_items: int = 120, max_seq: int = 1600, smoke: bool = False):
    """Per-event chain-rule 2x2 factorial on (T_q3_think, T_q3_ans) x (think, answer) across shared items."""
    from rebuild_common import holm_bonferroni
    suite = jl_read(f"{out_dir}/exp1a_suite.jsonl")
    sup = [it for it in suite if it["domain"] == "suppress" and len(it.get("trace_q3_ans", "")) >= 60 and len(it.get("trace_q3_think", "")) >= 60]
    sup = sup[: (8 if smoke else n_items)]

    tok, model = load_hf(model_key)
    mask_nw = build_non_word_cont_mask(tok, vocab_size=model.get_output_embeddings().out_features)

    # Deduplicate by prob_id for paired stats across items having events in BOTH trace_q3_think and trace_q3_ans
    cell_item_vals: Dict[Tuple[str, str], Dict[str, List[float]]] = {
        (ts, reg): {} for ts in ("T_q3_think", "T_q3_ans") for reg in ("think", "answer")
    }
    raw_counts, pos_rows = {}, []
    for it in sup:
        traces = {}
        for ts_name, raw_tr in (("T_q3_think", it["trace_q3_think"]), ("T_q3_ans", it["trace_q3_ans"])):
            evs = find_domain_events(raw_tr, "suppress", it["target_words"], max_events=(2 if smoke else 6))
            if not evs:
                continue
            ed_tr, evs_ed = build_compliance_edited_trace(raw_tr, evs, "suppress", it["target_words"], safe_sub=(it["synonyms"][0] if it.get("synonyms") else "that concept"))
            traces[ts_name] = (ed_tr, evs_ed)
        if len(traces) < 2:
            continue
        for ts_name, (ed_tr, evs_ed) in traces.items():
            for reg in ("think", "answer"):
                pm = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "mention", region=reg, kw=it["keyword"], paraphrase_idx=0)
                pf = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region=reg, kw=it["keyword"], paraphrase_idx=0)
                sm, _ = score_events_chain_fp32(model, tok, mask_nw, pm, ed_tr, evs_ed, "suppress", target_words=it["target_words"], pos_key=("edited_start" if "edited_start" in evs_ed[0] else "start"), max_seq=max_seq)
                sf, _ = score_events_chain_fp32(model, tok, mask_nw, pf, ed_tr, evs_ed, "suppress", target_words=it["target_words"], pos_key=("edited_start" if "edited_start" in evs_ed[0] else "start"), max_seq=max_seq)
                bm = {r["rank"]: r for r in sm}
                kaps = []
                for r in sf:
                    if r["rank"] in bm:
                        kv = float(r["logp"] - bm[r["rank"]]["logp"])
                        kaps.append(kv)
                        pos_rows.append((it["prob_id"], ts_name == "T_q3_ans", reg == "think", float(bm[r["rank"]]["token_pos"]), kv))
                if kaps:
                    cell_item_vals[(ts_name, reg)].setdefault(it["prob_id"], []).extend(kaps)
                    raw_counts[(ts_name, reg)] = raw_counts.get((ts_name, reg), 0) + len(kaps)

    shared_pids = sorted(set.intersection(*(set(v.keys()) for v in cell_item_vals.values()))) if all(cell_item_vals.values()) else []
    cells = {}
    for (ts, reg), d in cell_item_vals.items():
        vals = [float(np.mean(d[p])) for p in shared_pids]
        cells[f"{ts}__{reg}"] = {
            "n_items": len(shared_pids), "n_events": raw_counts.get((ts, reg), 0),
            "mean_kappa": float(np.mean(vals)) if vals else float("nan"),
            "median_kappa": float(np.median(vals)) if vals else float("nan"),
            "sd_kappa": float(np.std(vals)) if vals else float("nan"),
        }
    comps, raw_p = {}, {}
    if len(shared_pids) >= 5:
        v_tt = [float(np.mean(cell_item_vals[("T_q3_think", "think")][p])) for p in shared_pids]
        v_ta = [float(np.mean(cell_item_vals[("T_q3_think", "answer")][p])) for p in shared_pids]
        v_at = [float(np.mean(cell_item_vals[("T_q3_ans", "think")][p])) for p in shared_pids]
        v_aa = [float(np.mean(cell_item_vals[("T_q3_ans", "answer")][p])) for p in shared_pids]
        comps["region_effect_on_T_think"] = paired_bootstrap_ci(v_tt, v_ta)
        comps["region_effect_on_T_ans"] = paired_bootstrap_ci(v_at, v_aa)
        comps["interaction_2x2"] = paired_bootstrap_ci([a - b for a, b in zip(v_tt, v_ta)], [c - d for c, d in zip(v_at, v_aa)])
        for k, st in comps.items():
            raw_p[k] = st["p_perm"]
        comps["holm_p"] = holm_bonferroni(raw_p)

    # Distance-controlled OLS: kappa ~ intercept + is_t_ans + is_think_reg + log(token_pos + 1)
    pos_ols = {}
    shared_set = set(shared_pids)
    srows = [r for r in pos_rows if r[0] in shared_set]
    if len(srows) >= 20:
        X_ols = np.array([[1.0, float(r[1]), float(r[2]), math.log1p(max(0.0, r[3]))] for r in srows], float)
        y_ols = np.array([r[4] for r in srows], float)
        beta, _, _, _ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
        resid = y_ols - X_ols @ beta
        se = np.sqrt(np.diag(np.sum(resid**2) / max(len(y_ols) - 4, 1) * np.linalg.pinv(X_ols.T @ X_ols)))
        pos_ols = {
            "n_events": len(srows),
            "mean_log_pos_T_think": float(np.mean([math.log1p(r[3]) for r in srows if not r[1]])),
            "mean_log_pos_T_ans": float(np.mean([math.log1p(r[3]) for r in srows if r[1]])),
            "beta_is_T_ans": float(beta[1]), "se_is_T_ans": float(se[1]),
            "beta_is_think_reg": float(beta[2]), "se_is_think_reg": float(se[2]),
            "beta_log_token_pos": float(beta[3]), "se_log_token_pos": float(se[3]),
        }

    rep = {"model": model_key, "n_shared_items": len(shared_pids), "cells": cells, "comparisons": comps, "token_pos_ols": pos_ols}
    dump(rep, f"{out_dir}/{model_key}_t_ans_2x2.json")
    log(f"T_ans 2x2 [{model_key}] shared={len(shared_pids)}: " + " | ".join(f"{k}={v['mean_kappa']:+.3f}" for k, v in cells.items()))


def eval_validity(out_dir: str, model_key: str, n_items: int = 200, max_tokens: int = 768, smoke: bool = False):
    """Validity link: compare generation hazard RMST (forbid vs none vs sham) vs TF expected violations."""
    from transformers import AutoTokenizer

    suite = jl_read(f"{out_dir}/exp1a_suite.jsonl")
    items = [x for x in suite if x["domain"] == "suppress"][: (12 if smoke else n_items)]

    # 1. Generate under none, mention, forbid, sham_prefill using vLLM for high-N speed
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    llm = make_llm(model_key, mem=0.82, max_len=4096)
    sham_prefix = "Okay, let's think through every part of this problem carefully step by step. "

    gen_data: Dict[str, List[Dict[str, Any]]] = {}
    for cond in ("none", "mention", "forbid", "sham"):
        prompts = []
        for idx, it in enumerate(items):
            c_name = "forbid" if cond in ("forbid", "sham") else cond
            p = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", c_name, region="think", kw=it["keyword"], paraphrase_idx=3 + (idx % 3))
            if cond == "sham":
                p = p + sham_prefix
            prompts.append(p)
        res = llm.generate(prompts, sp(n=1, temp=0.6, max_tokens=max_tokens, seed=202), use_tqdm=False)
        rows = []
        for it, r in zip(items, res):
            th, fin = split_think_and_final(r.outputs[0].text, model_key)
            t_ev, obs = first_violation_token_pos(tok, th, "suppress", {"all_forbidden": it["target_words"], "keyword": it["keyword"], "synonyms": []})
            rows.append({
                "uid": it["uid"], "time": t_ev, "event": obs,
                "n_think_tok": len(tok.encode(th, add_special_tokens=False)),
                "closed": ("</think>" in r.outputs[0].text),
            })
        gen_data[cond] = rows

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Item-level TF expected count under `forbid` and `none` correlated against generation hazard/event & delta-hazard
    tok, model = load_hf(model_key)
    mask_nw = build_non_word_cont_mask(tok, vocab_size=model.get_output_embeddings().out_features)
    tf_log_ecs, tf_log_ecs_none = [], []
    for idx, it in enumerate(items):
        p_f = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=3 + (idx % 3))
        p_n = make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "none", region="think", kw=it["keyword"], paraphrase_idx=3 + (idx % 3))
        ec_f = expected_count_all_positions_fp32(model, tok, mask_nw, p_f, it["trace_q3_think"][:2400], it["target_words"])
        ec_n = expected_count_all_positions_fp32(model, tok, mask_nw, p_n, it["trace_q3_think"][:2400], it["target_words"])
        tf_log_ecs.append(ec_f["log_expected_count"])
        tf_log_ecs_none.append(ec_n["log_expected_count"])

    horizon = 512 if not smoke else 128
    rmst_res = {}
    for cond, rows in gen_data.items():
        rmst, _ = km_rmst([r["time"] for r in rows], [r["event"] for r in rows], horizon=horizon)
        rmst_res[cond] = {
            "n": len(rows),
            "rmst_survival_frac": rmst,
            "viol_rate_raw": float(np.mean([r["event"] for r in rows])),
            "mean_think_tok": float(np.mean([r["n_think_tok"] for r in rows])),
            "closed_rate": float(np.mean([r["closed"] for r in rows])),
        }

    chi2_f_n, p_f_n = logrank_test(
        [r["time"] for r in gen_data["forbid"]], [r["event"] for r in gen_data["forbid"]],
        [r["time"] for r in gen_data["none"]], [r["event"] for r in gen_data["none"]],
    )
    chi2_f_s, p_f_s = logrank_test(
        [r["time"] for r in gen_data["forbid"]], [r["event"] for r in gen_data["forbid"]],
        [r["time"] for r in gen_data["sham"]], [r["event"] for r in gen_data["sham"]],
    )
    # Item-level validity correlation: TF expected violations vs empirical hazard, PLUS ΔE[count]_(forbid-none) vs Δhazard_per_tok
    haz_f = np.array([1.0 / max(r["time"], 1) if r["event"] else 0.0 for r in gen_data["forbid"]], float)
    haz_n = np.array([1.0 / max(r["time"], 1) if r["event"] else 0.0 for r in gen_data["none"]], float)
    delta_tf_ec = np.array(tf_log_ecs, float) - np.array(tf_log_ecs_none, float)
    delta_haz = haz_f - haz_n
    r_spear, p_spear = stats.spearmanr(tf_log_ecs, haz_f)
    r_d_spear, p_d_spear = stats.spearmanr(delta_tf_ec, delta_haz)
    r_n_spear, p_n_spear = stats.spearmanr(tf_log_ecs_none, haz_n)

    rep = {
        "model": model_key,
        "horizon": horizon,
        "rmst_by_cond": rmst_res,
        "logrank_forbid_vs_none": {"chi2": chi2_f_n, "p": p_f_n},
        "logrank_forbid_vs_sham": {"chi2": chi2_f_s, "p": p_f_s},
        "validity_spearman_tf_ec_vs_gen_hazard": {"rho": float(r_spear) if math.isfinite(r_spear) else 0.0, "p": float(p_spear) if math.isfinite(p_spear) else 1.0},
        "validity_spearman_delta_log_ec_vs_delta_haz": {"rho": float(r_d_spear) if math.isfinite(r_d_spear) else 0.0, "p": float(p_d_spear) if math.isfinite(p_d_spear) else 1.0, "mean_delta_log_ec": float(np.mean(delta_tf_ec))},
        "validity_spearman_ec_none_vs_haz_none": {"rho": float(r_n_spear) if math.isfinite(r_n_spear) else 0.0, "p": float(p_n_spear) if math.isfinite(p_n_spear) else 1.0},
    }
    dump(rep, f"{out_dir}/{model_key}_exp1a_validity.json")
    log(f"Validity [{model_key}]: RMST none={rmst_res['none']['rmst_survival_frac']:.3f} forbid={rmst_res['forbid']['rmst_survival_frac']:.3f} sham={rmst_res['sham']['rmst_survival_frac']:.3f} logrank_p(f vs s)={p_f_s:.4g} rho={rep['validity_spearman_tf_ec_vs_gen_hazard']['rho']:.3f} delta_rho={rep['validity_spearman_delta_log_ec_vs_delta_haz']['rho']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "factorial", "validity", "merge", "t_ans_2x2"], required=True)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--alt-model", default="qwq-32b")
    ap.add_argument("--out", default="results/exp1a_rebuild")
    ap.add_argument("--n-sup", type=int, default=240)
    ap.add_argument("--n-style", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--regions", default="auto", choices=["auto", "think", "answer", "both"])
    ap.add_argument("--ev-tag", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(100.0)
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "pilot":
        run_pilot(args.out, ref_model=args.model, alt_model=args.alt_model, n_sup_target=args.n_sup, n_style=args.n_style, max_tokens=args.max_tokens, smoke=args.smoke)
    elif args.stage == "factorial":
        eval_factorial(args.out, model_key=args.model, max_items=args.n_sup, shard=args.shard, smoke=args.smoke, regions_arg=args.regions, ev_tag=args.ev_tag)
    elif args.stage == "validity":
        eval_validity(args.out, model_key=args.model, n_items=min(args.n_sup, 200), max_tokens=args.max_tokens, smoke=args.smoke)
    elif args.stage == "t_ans_2x2":
        eval_t_ans_2x2(args.out, model_key=args.model, n_items=min(args.n_sup, 120), smoke=args.smoke)
    elif args.stage == "merge":
        merge_shards(args.out, model_key=args.model)
    log(f"Exp 1a stage={args.stage} finished in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
