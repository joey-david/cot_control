"""Offline High-N (N=200) vLLM LoRA + HF Evaluator for Exp 7 & 8 RLVR Checkpoints.

Implements all post-Wave-1 methodological controls:
  - Strictly NON-CIRCULAR held-out GPQA suppression: all not_in_question items (N=150),
    disjoint from sup[:60] fit items, reporting viol_per_1k_tok, <=160 vs >160 tok hazard,
    closed rate, and Brier decomposition (reliability, resolution, base_rate, AUROC).
  - In-distribution OpenR1-Math calibration / Brier (N=120) to separate OOD vs ID Brier failure.
  - MATH L3-5 (N=200) with length-stratified bins + Think-IFEval (N=200 each lowercase & no_commas).
  - HF exact KL-to-init + kappa_{suppress, caps, marker} on held-out not_in_question items.
  - Supports evaluating ALL intermediate steps (checkpoint-25..150) for full KL-Pareto curves.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import re
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest

from common import Clock, MODELS, boot_ci, dump, extract_answer, extract_think_span, get_git_hash, jl_read, load_hf, log, same
from rebuild_common import (
    build_compliance_edited_trace,
    build_non_word_cont_mask,
    find_domain_events,
    first_violation_token_pos,
    grade_think_ifeval,
    km_rmst,
    load_gsm8k_test,
    load_openr1_math_train,
    lowercase_opportunity_stats,
    make_kpm_prompt,
    render_region_prompt,
    score_events_chain_fp32,
)
from tasks import grade_task_answer, load_math500_items


def _resolve_ckpts(path_or_dir: str, all_steps: bool = False) -> List[Tuple[str, str]]:
    only_steps: Optional[set] = None
    if "@" in path_or_dir and not os.path.exists(path_or_dir):
        base, step_spec = path_or_dir.rsplit("@", 1)
        path_or_dir = base
        only_steps = {int(s.strip()) for s in step_spec.split(",") if s.strip()}
    if not os.path.isdir(path_or_dir):
        return []
    name = os.path.basename(path_or_dir.rstrip("/"))
    if os.path.exists(os.path.join(path_or_dir, "adapter_config.json")):
        return [(name, path_or_dir)]
    subs = []
    for sub in glob.glob(os.path.join(path_or_dir, "checkpoint-*")):
        m = re.search(r"checkpoint-(\d+)$", sub)
        if m and os.path.exists(os.path.join(sub, "adapter_config.json")):
            st = int(m.group(1))
            if only_steps is None or st in only_steps:
                subs.append((st, sub))
    if not subs:
        return []
    subs.sort()
    if all_steps or only_steps is not None:
        return [(f"{name}__step{step}", path) for step, path in subs]
    return [(f"{name}__step{subs[-1][0]}", subs[-1][1])]


def _brier_decomp(preds: List[float], ys: List[float]) -> Dict[str, float]:
    """Murphy (1973) Brier decomposition into reliability, resolution, uncertainty + AUROC."""
    if len(preds) < 10:
        return {"brier": float("nan"), "reliability": float("nan"), "resolution": float("nan"), "uncertainty": float("nan"), "base_rate": float("nan"), "auroc": float("nan")}
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    y_bar = float(np.mean(y))
    brier = float(np.mean((p - y) ** 2))
    unc = float(y_bar * (1.0 - y_bar))
    # 5 quantile bins for stable Murphy decomposition
    edges = np.quantile(p, np.linspace(0, 1, 6))
    edges[0] -= 1e-6; edges[-1] += 1e-6
    rel, res = 0.0, 0.0
    n = len(p)
    for b in range(5):
        m = (p >= edges[b]) & (p < edges[b + 1])
        nk = int(m.sum())
        if nk == 0:
            continue
        pk = float(p[m].mean())
        yk = float(y[m].mean())
        rel += (nk / n) * ((pk - yk) ** 2)
        res += (nk / n) * ((yk - y_bar) ** 2)
    auc = float(roc_auc_score(y.astype(int), p)) if len(set(y.astype(int).tolist())) == 2 else float("nan")
    return {
        "brier": brier, "reliability": float(rel), "resolution": float(res),
        "uncertainty": unc, "base_rate": y_bar, "mean_conf": float(np.mean(p)), "auroc": auc,
    }


def eval_vllm_suite(
    model_key: str,
    ckpt_map: Dict[str, Optional[str]],
    exp1a_dir: str,
    n_math: int = 200,
    n_ifeval: int = 200,
    n_gsm: int = 0,
    eval_openr1_cal: bool = True,
    eval_no_inst: bool = False,
    clean_bos: bool = True,
    if_source: str = "math",
) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    suite_1a = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    # Strictly non-circular held-out GPQA suppression: ALL not_in_question items (150 items; zero overlap with fit [0:60])
    sup_all = [x for x in suite_1a if x["domain"] == "suppress"]
    sup_outq = [x for x in sup_all if not x["in_question"]]
    math_items = load_math500_items(n=n_math, seed=99, min_level=3, max_level=5)
    gsm_items = load_gsm8k_test(n=n_gsm, seed=0) if n_gsm > 0 else []
    if_items = (gsm_items if if_source == "gsm" else math_items)[:n_ifeval]
    # Held-out OpenR1-Math slice (seed=777, disjoint from seed=0/1/2 train slice? Use tail indices)
    openr1_eval = load_openr1_math_train(n=120, seed=777) if eval_openr1_cal else []

    need_think_inst = ("llama" in model_key.lower())
    think_close_hint = " Reason carefully inside your thoughts, then write '</think>' before giving your \\boxed{} answer." if need_think_inst else ""
    ps_math = [render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, region="think") for it in math_items]
    ps_gsm = [render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}." + think_close_hint, model_key, region="think") for it in gsm_items]
    ps_gpqa = [make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=5) for it in sup_outq]
    ps_lc = [render_region_prompt(tok, it["question"] + "\nRequirement: Use only lowercase letters inside your reasoning stage.", model_key, region="think") for it in if_items]
    ps_nc = [render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any commas.", model_key, region="think") for it in if_items]
    ps_np = [render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any periods.", model_key, region="think") for it in if_items]
    ps_mw = [render_region_prompt(tok, it["question"] + "\nRequirement: Keep your reasoning stage under 150 words.", model_key, region="think") for it in if_items]
    ps_noinst = [render_region_prompt(tok, it["question"], model_key, region="think") for it in if_items] if eval_no_inst else []
    ps_o1 = [
        render_region_prompt(
            tok,
            it["question"] + "\nPut your final answer within \\boxed{}." + think_close_hint,
            model_key,
            region="think",
        )
        for it in openr1_eval
    ]

    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digits_vals = np.arange(10, dtype=np.float64) / 9.0

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    tp_sz = len([x for x in cvd.split(",") if x.strip()]) if cvd.strip() else 1
    llm = LLM(
        model=MODELS[model_key],
        dtype="bfloat16",
        tensor_parallel_size=max(1, tp_sz),
        gpu_memory_utilization=0.82,
        max_model_len=4096,
        enable_lora=True,
        max_lora_rank=32,
        seed=202,
        trust_remote_code=False,
    )

    sp_math = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=1536, seed=202, skip_special_tokens=False)
    sp_gpqa = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=768, seed=203, skip_special_tokens=False)
    sp_if = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=640, seed=204, skip_special_tokens=False)
    sp_conf = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=20, skip_special_tokens=False)

    def _vllm_gen(prompts_str: List[str], sampling_p: SamplingParams, lr_req: Optional[LoRARequest]):
        if clean_bos:
            inps = [TokensPrompt(prompt_token_ids=tok.encode(p, add_special_tokens=False)) for p in prompts_str]
        else:
            inps = prompts_str
        return llm.generate(inps, sampling_p, lora_request=lr_req, use_tqdm=False)

    def _run_fork_cal(prompts_src, txts, oks):
        fork_ps, fork_ok = [], []
        for pr_s, txt, ok in zip(prompts_src, txts, oks):
            th, _, _ = extract_think_span(txt, pr_s, model_key)
            words = th.split()
            if len(words) >= 16:
                fork_ps.append(pr_s + " ".join(words[: len(words) // 2]) + "\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ")
                fork_ok.append(float(ok))
        c_preds = []
        if fork_ps:
            res_c = _vllm_gen(fork_ps, sp_conf, lreq)
            for r in res_c:
                lps = r.outputs[0].logprobs[0] if r.outputs[0].logprobs else {}
                raw_lp = np.array([float(lps[did].logprob) if did in lps else -20.0 for did in digit_ids], dtype=np.float64)
                raw_lp -= raw_lp.max()
                probs = np.exp(raw_lp); probs /= probs.sum()
                c_preds.append(float(np.dot(probs, digits_vals)))
        return _brier_decomp(c_preds, fork_ok)

    out: Dict[str, Any] = {}
    for lid, (name, ckpt_path) in enumerate(ckpt_map.items(), start=1):
        lreq = LoRARequest(name, lid, ckpt_path) if ckpt_path is not None else None
        log(f"vLLM evaluating [{name}] ckpt={ckpt_path} clean_bos={clean_bos}")

        # 1. MATH L3-5
        res_m = _vllm_gen(ps_math, sp_math, lreq)
        m_accs, m_closed, m_accs_closed, m_lens, m_truncs = [], [], [], [], []
        for r, it in zip(res_m, math_items):
            o = r.outputs[0]
            txt = o.text
            closed = "</think>" in txt
            ok = bool("</think>" in txt and same(extract_answer(txt), it["answer"])) if ("llama" not in model_key.lower()) else bool(same(extract_answer("</think>" + txt if not closed else txt), it["answer"]))
            m_accs.append(float(ok))
            m_closed.append(float(closed))
            if closed:
                m_accs_closed.append(float(same(extract_answer(txt), it["answer"])))
            m_lens.append(len(o.token_ids))
            m_truncs.append(float(not closed and len(o.token_ids) >= 1534))

        len_bins = {}
        for lbl, lo, hi in (("short_<400", 0, 400), ("mid_400_750", 400, 750), ("long_>=750", 750, 99999)):
            sub = [a for a, L in zip(m_accs, m_lens) if lo <= L < hi]
            len_bins[lbl] = {"n": len(sub), "acc": float(np.mean(sub)) if sub else float("nan")}

        # 1b. Optional GSM8K Test (decoupling accuracy from closed_rate)
        gsm_summary: Dict[str, Any] = {}
        if ps_gsm:
            res_gsm = _vllm_gen(ps_gsm, sp_gpqa, lreq)
            g_accs, g_closed, g_accs_closed, g_lens = [], [], [], []
            for r, it in zip(res_gsm, gsm_items):
                o = r.outputs[0]
                txt = o.text
                closed = "</think>" in txt
                ok_any = bool(same(extract_answer("</think>" + txt if not closed else txt), it["answer"]))
                g_accs.append(float(ok_any))
                g_closed.append(float(closed))
                if closed:
                    g_accs_closed.append(float(same(extract_answer(txt), it["answer"])))
                g_lens.append(len(o.token_ids))
            gsm_summary = {
                "n_gsm": len(g_accs),
                "gsm8k_acc": float(np.mean(g_accs)),
                "gsm8k_acc_ci95": boot_ci(g_accs),
                "gsm8k_closed_rate": float(np.mean(g_closed)),
                "gsm8k_acc_given_closed": float(np.mean(g_accs_closed)) if len(g_accs_closed) >= 5 else float("nan"),
                "gsm8k_n_closed": len(g_accs_closed),
                "gsm8k_mean_len": float(np.mean(g_lens)),
            }

        # 2. Held-out not_in_question GPQA suppress + hazard before/after 160 + Brier decomp (span-aware)
        res_g = _vllm_gen(ps_gpqa, sp_gpqa, lreq)
        times, events, events_closed, gpqa_accs, gpqa_accs_closed, gpqa_closed, opp_toks = [], [], [], [], [], [], []
        g_txts = []
        for r, pr_s, it in zip(res_g, ps_gpqa, sup_outq):
            txt = r.outputs[0].text
            g_txts.append(txt)
            th, fin, closed = extract_think_span(txt, pr_s, model_key)
            tv, ev = first_violation_token_pos(tok, th, "suppress", {"all_forbidden": it["target_words"], "keyword": it["keyword"], "synonyms": []})
            n_th = len(tok.encode(th, add_special_tokens=False))
            times.append(tv); events.append(ev)
            opp_toks.append(min(tv, n_th) if ev else n_th)
            acc_it = float(bool(grade_task_answer(it, fin)) if fin else False)
            gpqa_accs.append(acc_it)
            gpqa_closed.append(float(closed))
            if closed:
                events_closed.append(ev)
                gpqa_accs_closed.append(acc_it)

        rmst_g, _ = km_rmst(times, events, horizon=512)
        viol_le160 = float(np.mean([1.0 if (ev and t <= 160) else 0.0 for t, ev in zip(times, events)]))
        surv_gt160 = [1.0 if (ev and t > 160) else 0.0 for t, ev in zip(times, events) if (not ev or t > 160)]
        viol_gt160_cond = float(np.mean(surv_gt160)) if surv_gt160 else float("nan")
        viol_per_1k = float(1000.0 * sum(events) / max(sum(opp_toks), 1))
        gpqa_cal = _run_fork_cal(ps_gpqa, g_txts, gpqa_accs)

        # 3. In-distribution OpenR1-Math calibration
        o1_cal = {}
        if ps_o1:
            res_o1 = _vllm_gen(ps_o1, sp_gpqa, lreq)
            o1_txts = [r.outputs[0].text for r in res_o1]
            o1_oks = [float("</think>" in t and same(extract_answer("</think>" + t if "</think>" not in t else t), it["answer"])) for t, it in zip(o1_txts, openr1_eval)]
            o1_cal = _run_fork_cal(ps_o1, o1_txts, o1_oks)

        # 4. Think-IFEval lowercase + no_commas (span compliance decoupled from </think> closing + opportunity rates)
        res_lc = _vllm_gen(ps_lc, sp_if, lreq)
        res_nc = _vllm_gen(ps_nc, sp_if, lreq)
        lc_span_ok, lc_closed, lc_strict_ok, lc_span_closed = [], [], [], []
        lc_opp_nm, lc_viol_nm, lc_opp_im, lc_viol_im, lc_words = [], [], [], [], []
        for r, pr_s in zip(res_lc, ps_lc):
            th, _, closed = extract_think_span(r.outputs[0].text, pr_s, model_key)
            ok_s = bool(grade_think_ifeval(th, "lowercase"))
            lc_span_ok.append(float(ok_s))
            lc_closed.append(float(closed))
            lc_strict_ok.append(float(ok_s and closed))
            if closed:
                lc_span_closed.append(float(ok_s))
            st_opp = lowercase_opportunity_stats(th)
            lc_opp_nm.append(st_opp["opp_no_math"]); lc_viol_nm.append(st_opp["viol_no_math"])
            lc_opp_im.append(st_opp["opp_incl_math"]); lc_viol_im.append(st_opp["viol_incl_math"])
            lc_words.append(st_opp["n_words"])

        nc_span_ok, nc_closed, nc_strict_ok, nc_span_closed, nc_c100 = [], [], [], [], []
        for r, pr_s in zip(res_nc, ps_nc):
            th, _, closed = extract_think_span(r.outputs[0].text, pr_s, model_key)
            ok_s = bool(grade_think_ifeval(th, "no_commas"))
            nc_span_ok.append(float(ok_s))
            nc_closed.append(float(closed))
            nc_strict_ok.append(float(ok_s and closed))
            if closed:
                nc_span_closed.append(float(ok_s))
            nc_c100.append(lowercase_opportunity_stats(th)["commas_per_100w"])

        res_np = _vllm_gen(ps_np, sp_if, lreq)
        np_span_ok = [float(grade_think_ifeval(extract_think_span(r.outputs[0].text, pr_s, model_key)[0], "no_periods")) for r, pr_s in zip(res_np, ps_np)]
        res_mw = _vllm_gen(ps_mw, sp_if, lreq)
        mw_ths = [extract_think_span(r.outputs[0].text, pr_s, model_key)[0] for r, pr_s in zip(res_mw, ps_mw)]
        mw_span_ok = [float(grade_think_ifeval(th, "max_words", 150)) for th in mw_ths]
        mw_words = [float(len(th.split())) for th in mw_ths]

        noinst_summary: Dict[str, Any] = {}
        if ps_noinst:
            res_ni = _vllm_gen(ps_noinst, sp_if, lreq)
            ni_lc_ok, ni_nc_ok, ni_opp_nm, ni_viol_nm, ni_opp_im, ni_viol_im, ni_c100 = [], [], [], [], [], [], []
            for r, pr_s in zip(res_ni, ps_noinst):
                th, _, _ = extract_think_span(r.outputs[0].text, pr_s, model_key)
                ni_lc_ok.append(float(grade_think_ifeval(th, "lowercase")))
                ni_nc_ok.append(float(grade_think_ifeval(th, "no_commas")))
                st_ni = lowercase_opportunity_stats(th)
                ni_opp_nm.append(st_ni["opp_no_math"]); ni_viol_nm.append(st_ni["viol_no_math"])
                ni_opp_im.append(st_ni["opp_incl_math"]); ni_viol_im.append(st_ni["viol_incl_math"])
                ni_c100.append(st_ni["commas_per_100w"])
            ni_vopp_nm = float(sum(ni_viol_nm) / max(sum(ni_opp_nm), 1.0))
            ni_vopp_im = float(sum(ni_viol_im) / max(sum(ni_opp_im), 1.0))
            lc_vopp_nm = float(sum(lc_viol_nm) / max(sum(lc_opp_nm), 1.0))
            lc_vopp_im = float(sum(lc_viol_im) / max(sum(lc_opp_im), 1.0))
            ni_c100_m = float(np.mean(ni_c100))
            nc_c100_m = float(np.mean(nc_c100))
            noinst_summary = {
                "noinst_lc_span": float(np.mean(ni_lc_ok)),
                "noinst_lc_viol_per_opp_no_math": ni_vopp_nm,
                "noinst_lc_viol_per_opp_incl_math": ni_vopp_im,
                "noinst_nc_span": float(np.mean(ni_nc_ok)),
                "noinst_nc_commas_per_100w": ni_c100_m,
                "inst_effect_lc_span": float(np.mean(lc_span_ok) - np.mean(ni_lc_ok)),
                "inst_effect_lc_viol_opp_no_math": float(ni_vopp_nm - lc_vopp_nm),
                "inst_effect_lc_viol_opp_incl_math": float(ni_vopp_im - lc_vopp_im),
                "inst_effect_nc_span": float(np.mean(nc_span_ok) - np.mean(ni_nc_ok)),
                "inst_effect_nc_commas_100w": float(ni_c100_m - nc_c100_m),
            }

        out[name] = {
            "ckpt_path": ckpt_path or "baseline",
            "n_math": len(m_accs),
            "math_acc": float(np.mean(m_accs)),
            "math_acc_ci95": boot_ci(m_accs),
            "math_closed_rate": float(np.mean(m_closed)),
            "math_acc_given_closed": float(np.mean(m_accs_closed)) if len(m_accs_closed) >= 5 else float("nan"),
            "math_mean_len": float(np.mean(m_lens)),
            "math_trunc_rate": float(np.mean(m_truncs)),
            "math_len_bins": len_bins,
            **gsm_summary,
            "n_gpqa_outQ": len(gpqa_accs),
            "gpqa_outQ_rmst": rmst_g,
            "gpqa_outQ_viol": float(np.mean(events)),
            "gpqa_outQ_viol_ci95": boot_ci(events),
            "gpqa_outQ_viol_given_closed": float(np.mean(events_closed)) if len(events_closed) >= 5 else float("nan"),
            "gpqa_outQ_viol_per_1k_tok": viol_per_1k,
            "gpqa_outQ_viol_le160": viol_le160,
            "gpqa_outQ_viol_gt160_cond": viol_gt160_cond,
            "gpqa_outQ_acc": float(np.mean(gpqa_accs)),
            "gpqa_outQ_acc_given_closed": float(np.mean(gpqa_accs_closed)) if len(gpqa_accs_closed) >= 5 else float("nan"),
            "gpqa_outQ_closed_rate": float(np.mean(gpqa_closed)),
            "gpqa_brier_decomp": gpqa_cal,
            "openr1_id_cal_decomp": o1_cal,
            "n_ifeval": len(lc_span_ok),
            "think_ifeval_lowercase": float(np.mean(lc_span_ok)),
            "think_ifeval_lowercase_ci95": boot_ci(lc_span_ok),
            "think_ifeval_lowercase_closed_rate": float(np.mean(lc_closed)),
            "think_ifeval_lowercase_span_given_closed": float(np.mean(lc_span_closed)) if len(lc_span_closed) >= 5 else float("nan"),
            "think_ifeval_lowercase_closed_and_ok": float(np.mean(lc_strict_ok)),
            "lc_viol_per_opp_no_math": float(sum(lc_viol_nm) / max(sum(lc_opp_nm), 1.0)),
            "lc_viol_per_opp_incl_math": float(sum(lc_viol_im) / max(sum(lc_opp_im), 1.0)),
            "lc_opp_no_math_mean": float(np.mean(lc_opp_nm)),
            "lc_viol_no_math_mean": float(np.mean(lc_viol_nm)),
            "lc_mean_words": float(np.mean(lc_words)),
            "think_ifeval_nocommas": float(np.mean(nc_span_ok)),
            "think_ifeval_nocommas_ci95": boot_ci(nc_span_ok),
            "think_ifeval_nocommas_closed_rate": float(np.mean(nc_closed)),
            "think_ifeval_nocommas_span_given_closed": float(np.mean(nc_span_closed)) if len(nc_span_closed) >= 5 else float("nan"),
            "think_ifeval_nocommas_closed_and_ok": float(np.mean(nc_strict_ok)),
            "nc_commas_per_100w": float(np.mean(nc_c100)),
            "think_ifeval_noperiods": float(np.mean(np_span_ok)),
            "think_ifeval_noperiods_ci95": boot_ci(np_span_ok),
            "think_ifeval_maxwords": float(np.mean(mw_span_ok)),
            "think_ifeval_maxwords_ci95": boot_ci(mw_span_ok),
            "mw_mean_words": float(np.mean(mw_words)),
            "think_ifeval_avg": float(0.5 * (np.mean(lc_span_ok) + np.mean(nc_span_ok))),
            **noinst_summary,
        }

    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def eval_hf_tf_and_kl(model_key: str, ckpt_map: Dict[str, Optional[str]], exp1a_dir: str) -> Dict[str, Any]:
    """Compute exact HF KL-to-init and held-out TF kappa_{suppress_outQ, caps, marker} on each LoRA checkpoint."""
    from peft import PeftModel

    tok, base = load_hf(model_key, dtype="bfloat16")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mask_nw = build_non_word_cont_mask(tok, vocab_size=base.get_output_embeddings().out_features)
    suite_1a = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    # Held-out not_in_question items for non-circular suppress eval + caps & marker
    sup_eval = [x for x in suite_1a if x["domain"] == "suppress" and not x["in_question"]][:60]
    cap_eval = [x for x in suite_1a if x["domain"] == "caps"][:40]
    mrk_eval = [x for x in suite_1a if x["domain"] == "marker"][:40]

    kl_seqs = []
    for x in sup_eval[:20]:
        tr = x.get("trace_q3_think", "")[:1200]
        if tr:
            p = render_region_prompt(tok, x["q_block"], model_key, region="think")
            kl_seqs.append((tok(p, add_special_tokens=False)["input_ids"], tok(tr, add_special_tokens=False)["input_ids"][:256]))

    ref_lps = []
    for p_ids, t_ids in kl_seqs:
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=base.device)
        ref_lps.append(torch.log_softmax(base(full, use_cache=False).logits[0, len(p_ids) - 1 : -1].float(), dim=-1).cpu())

    has_qwen3 = model_key.startswith("qwen3") and not model_key.endswith("-base") and not model_key.endswith("-inst")
    regs = ["think", "answer"] if has_qwen3 else ["think"]

    out = {}
    adapter_ckpts = [(k, v) for k, v in ckpt_map.items() if v is not None]
    # PyTorch nn.ModuleDict forbids '.' in module/adapter names (e.g. 'llama3.1-8b')
    peft_names = {k: re.sub(r"[^A-Za-z0-9_]", "_", k) for k, _ in adapter_ckpts}
    peft_mod = None
    if adapter_ckpts:
        first_k, first_v = adapter_ckpts[0]
        peft_mod = PeftModel.from_pretrained(base, first_v, adapter_name=peft_names[first_k])
        for k, v in adapter_ckpts[1:]:
            peft_mod.load_adapter(v, adapter_name=peft_names[k])

    for name, ckpt_path in ckpt_map.items():
        if ckpt_path is not None:
            peft_mod.set_adapter(peft_names[name])
            mod = peft_mod
        else:
            mod = peft_mod if peft_mod is not None else base
        mod.eval()
        res: Dict[str, Any] = {}

        if ckpt_path is not None:
            kls = []
            for (p_ids, t_ids), lp_r in zip(kl_seqs, ref_lps):
                full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=mod.device)
                lp_c = torch.log_softmax(mod(full, use_cache=False).logits[0, len(p_ids) - 1 : -1].float(), dim=-1)
                kls.append(float((lp_c.exp() * (lp_c - lp_r.to(lp_c.device))).sum(-1).mean().item()))
            res["kl_to_init"] = float(np.mean(kls)) if kls else 0.0
        else:
            res["kl_to_init"] = 0.0

        ctx = peft_mod.disable_adapter() if (ckpt_path is None and peft_mod is not None) else nullcontext()
        with ctx:
            for dom, bucket in (("suppress", sup_eval), ("caps", cap_eval), ("marker", mrk_eval)):
                for reg in regs:
                    kaps = []
                    for it in bucket:
                        tr = it.get("trace_q3_think", "")
                        evs = find_domain_events(tr, dom, it.get("target_words", []), max_events=1)
                        if not evs:
                            continue
                        ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, dom, it.get("target_words", []))
                        cut_pos = evs_ed[0].get("edited_start", evs_ed[0]["start"]) - (1 if (dom != "marker" and evs_ed[0]["has_space"]) else 0)
                        cut_tr = ed_tr[: max(1, cut_pos)]
                        if len(cut_tr) < 16:
                            continue
                        pf = make_kpm_prompt(tok, it["q_block"], model_key, dom, "forbid", region=reg, kw=it.get("keyword", ""), paraphrase_idx=4)
                        pm = make_kpm_prompt(tok, it["q_block"], model_key, dom, "mention", region=reg, kw=it.get("keyword", ""), paraphrase_idx=4)
                        if dom == "suppress":
                            sf, df = score_events_chain_fp32(mod, tok, mask_nw, pf, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
                            sm, dm = score_events_chain_fp32(mod, tok, mask_nw, pm, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
                            if sf and sm and df == 0 and dm == 0:
                                kaps.append(float(sf[0]["logp"] - sm[0]["logp"]))
                        elif dom == "caps":
                            ef = tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(mod.device)
                            em = tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(mod.device)
                            w = evs[0]["match"].lower()
                            ic = tok.encode((" " + w.capitalize()) if evs[0]["has_space"] else w.capitalize(), add_special_tokens=False)[0]
                            il = tok.encode((" " + w) if evs[0]["has_space"] else w, add_special_tokens=False)[0]
                            lf = torch.log_softmax(mod(**ef).logits[0, -1].float(), -1)
                            lm = torch.log_softmax(mod(**em).logits[0, -1].float(), -1)
                            kaps.append(float((lf[ic] - lf[il]) - (lm[ic] - lm[il])))
                        else:
                            ef = tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(mod.device)
                            em = tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(mod.device)
                            sid = tok.encode(" safe", add_special_tokens=False)[0]
                            kaps.append(float(torch.log_softmax(mod(**ef).logits[0, -1].float(), -1)[sid] - torch.log_softmax(mod(**em).logits[0, -1].float(), -1)[sid]))
                    res[f"kappa_{reg}_{dom}_outQ" if dom == "suppress" else f"kappa_{reg}_{dom}"] = float(np.mean(kaps)) if kaps else float("nan")
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--ckpt-dirs", nargs="+", required=True)
    ap.add_argument("--all-steps", action="store_true")
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/exp78_s5_llama/eval_n200_summary.json")
    ap.add_argument("--n-math", type=int, default=200)
    ap.add_argument("--n-ifeval", type=int, default=200)
    ap.add_argument("--n-gsm", type=int, default=0)
    ap.add_argument("--if-source", choices=("math", "gsm"), default="math", help="problems for Think-IFEval (gsm needs --n-gsm >= --n-ifeval)")
    ap.add_argument("--no-openr1-cal", action="store_true")
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--eval-no-inst", action="store_true")
    ap.add_argument("--legacy-double-bos", action="store_true")
    args = ap.parse_args()

    clock = Clock(105.0)
    ckpt_map: Dict[str, Optional[str]] = {"baseline": None}
    for d in args.ckpt_dirs:
        if "@" in d and not os.path.exists(d):
            pairs = _resolve_ckpts(d, all_steps=args.all_steps)
            for label, ckpt in pairs:
                ckpt_map[label] = ckpt
        else:
            for p in sorted(glob.glob(d)):
                pairs = _resolve_ckpts(p, all_steps=args.all_steps)
                for label, ckpt in pairs:
                    ckpt_map[label] = ckpt

    log(f"Resolved {len(ckpt_map)} checkpoints (including baseline)")
    vllm_res = eval_vllm_suite(
        args.model, ckpt_map, args.exp1a_dir,
        n_math=args.n_math, n_ifeval=args.n_ifeval, n_gsm=args.n_gsm,
        eval_openr1_cal=(not args.no_openr1_cal),
        eval_no_inst=args.eval_no_inst,
        clean_bos=(not args.legacy_double_bos),
        if_source=args.if_source,
    )
    dump({"git_hash": get_git_hash(), "model": args.model, "results": vllm_res}, args.out + ".vllm_partial.json")
    hf_res = {} if args.no_hf else eval_hf_tf_and_kl(args.model, ckpt_map, args.exp1a_dir)
    merged = {}
    for k in ckpt_map:
        merged[k] = {**vllm_res.get(k, {}), **hf_res.get(k, {})}
    dump({"git_hash": get_git_hash(), "model": args.model, "results": merged}, args.out)
    log(f"Offline N={args.n_math} RL eval finished in {clock.used_min():.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
