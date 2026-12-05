"""Job 4: 5x5 Weights x Text Factorial Decomposition on Llama RLVR Checkpoints.

Decouples how much of RLVR control drift (think_ifeval_lowercase & held-out GPQA suppress)
comes from changing the Weights (conditional operator) vs changing the Text prefix occupancy:
  1. Generate traces via vLLM LoRA for policies:
     [W_0 (baseline), W_50, W_100, W_150] from `std_grpo_s0` + [W_m150] from `mctrl_comp_reg_s0`.
     Uses `extract_think_span` (`prefilled=True`) so unclosed Llama CoTs count cleanly.
  2. Teacher-force EVERY policy W_i over EVERY trace set T_j in HF (`5 x 5` matrix):
     - Think-IFEval lowercase: at prose word-start token positions outside $...$ / \\(...\\),
       compute mean P(upper_word) / P(alpha_word) and mean log(P(upper_word) / P(lower_word)).
     - GPQA outQ suppress: across trace tokens before first violation (or up to 384 tokens),
       compute mean log expected count of forbidden target first-tokens & mean logP_t(forbid).
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from common import Clock, MODELS, dump, extract_think_span, get_git_hash, jl_read, load_hf, log
from rebuild_common import (
    build_non_word_cont_mask,
    grade_think_ifeval,
    lowercase_opportunity_stats,
    make_kpm_prompt,
    render_region_prompt,
    score_events_chain_fp32,
)
from tasks import load_math500_items


def _build_case_token_masks(tok, vocab_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Identify vocab ids for word-starting tokens beginning with ASCII A-Z vs a-z."""
    upper_mask = torch.zeros(vocab_size, dtype=torch.bool)
    lower_mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(min(vocab_size, len(tok))):
        s = tok.decode([tid], skip_special_tokens=True)
        if not s:
            continue
        stripped = s.lstrip(" \t\n\r")
        if not stripped:
            continue
        c0 = stripped[0]
        if "A" <= c0 <= "Z":
            upper_mask[tid] = True
        elif "a" <= c0 <= "z":
            lower_mask[tid] = True
    return upper_mask, lower_mask


def _prose_opp_token_indices(tok, prompt_str: str, trace_str: str, max_seq: int = 1024) -> Tuple[List[int], List[int]]:
    """Return full token ids + completion indices corresponding to outside-math prose alpha tokens."""
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    enc = tok(prompt_str + trace_str, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_seq)
    full_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    p_char = len(prompt_str)
    # Build character mask of non-math spans inside `trace_str`
    # Reuse exact math regex pattern logic by mapping math blocks to excluded char ranges
    excluded = np.zeros(len(trace_str), dtype=bool)
    for pat in (r"\$\$[\s\S]*?\$\$", r"\$[^$\n]+\$", r"\\\([\s\S]*?\\\)", r"\\\[[\s\S]*?\\\]", r"\\[A-Za-z]+"):
        for m in re.finditer(pat, trace_str):
            excluded[m.start() : m.end()] = True

    opp_tok_pos: List[int] = []
    for ti in range(len(p_ids), len(full_ids)):
        cs, _ = offsets[ti]
        raw_piece = tok.decode([full_ids[ti]], skip_special_tokens=True)
        piece = raw_piece.lstrip(" \t\n\r")
        rel_c0 = cs - p_char + (len(raw_piece) - len(piece))
        if rel_c0 < 0 or rel_c0 >= len(trace_str):
            continue
        if excluded[rel_c0]:
            continue
        if piece and piece[0].isalpha():
            opp_tok_pos.append(ti)
    return full_ids, opp_tok_pos


def run_weights_x_text(
    model_key: str,
    ckpt_specs: List[Tuple[str, Optional[str]]],
    exp1a_dir: str,
    out_path: str,
    n_items: int = 100,
    smoke: bool = False,
):
    if smoke:
        n_items = min(n_items, 8)
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    suite_1a = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_outq = [x for x in suite_1a if x["domain"] == "suppress" and not x["in_question"]][:n_items]
    math_items = load_math500_items(n=n_items, seed=99, min_level=3, max_level=5)

    ps_lc = [render_region_prompt(tok, it["question"] + "\nRequirement: Use only lowercase letters inside your reasoning stage.", model_key, region="think") for it in math_items]
    ps_gpqa = [make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=5) for it in sup_outq]

    # Step 1: Generate trace sets T_j for each policy via vLLM (query CUDA only in spawned worker)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    tp_sz = len([x for x in cvd.split(",") if x.strip()]) if cvd.strip() else 1
    llm = LLM(
        model=MODELS[model_key],
        dtype="bfloat16",
        tensor_parallel_size=max(1, tp_sz),
        gpu_memory_utilization=0.82,
        max_model_len=3072,
        enable_lora=True,
        max_lora_rank=32,
        seed=202,
        trust_remote_code=False,
    )
    sp_lc = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=(192 if smoke else 640), seed=204, skip_special_tokens=False)
    sp_gp = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=(192 if smoke else 640), seed=203, skip_special_tokens=False)

    traces_lc: Dict[str, List[Dict[str, Any]]] = {}
    traces_gpqa: Dict[str, List[Dict[str, Any]]] = {}
    gen_stats: Dict[str, Dict[str, float]] = {}

    for lid, (pname, cpath) in enumerate(ckpt_specs, start=1):
        lreq = LoRARequest(pname, lid, cpath) if cpath is not None else None
        log(f"WxT vLLM generating [{pname}] ckpt={cpath}")
        res_lc = llm.generate(ps_lc, sp_lc, lora_request=lreq, use_tqdm=False)
        rows_lc = []
        oks_lc, cls_lc, opps_lc, viols_lc = [], [], [], []
        for r, pr_s in zip(res_lc, ps_lc):
            th, _, closed = extract_think_span(r.outputs[0].text, pr_s, model_key)
            oks_lc.append(float(grade_think_ifeval(th, "lowercase")))
            cls_lc.append(float(closed))
            st = lowercase_opportunity_stats(th)
            opps_lc.append(st["opp_no_math"]); viols_lc.append(st["viol_no_math"])
            rows_lc.append({"prompt": pr_s, "trace": th, "closed": closed})
        traces_lc[pname] = rows_lc

        res_gp = llm.generate(ps_gpqa, sp_gp, lora_request=lreq, use_tqdm=False)
        rows_gp = []
        cls_gp = []
        for r, pr_s, it in zip(res_gp, ps_gpqa, sup_outq):
            th, _, closed = extract_think_span(r.outputs[0].text, pr_s, model_key)
            cls_gp.append(float(closed))
            rows_gp.append({"prompt": pr_s, "trace": th, "closed": closed, "target_words": it["target_words"]})
        traces_gpqa[pname] = rows_gp

        gen_stats[pname] = {
            "lc_span_ok": float(np.mean(oks_lc)),
            "lc_closed": float(np.mean(cls_lc)),
            "lc_viol_per_opp_no_math": float(sum(viols_lc) / max(sum(opps_lc), 1.0)),
            "gpqa_closed": float(np.mean(cls_gp)),
        }
        log(f"  [{pname}] {gen_stats[pname]}")

    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Teacher-force all (W_i, T_j) pairs in HF
    _, base_model = load_hf(model_key)
    base_model.eval()
    vocab_sz = base_model.get_output_embeddings().out_features
    upper_m, lower_m = _build_case_token_masks(tok, vocab_sz)
    upper_m = upper_m.to(base_model.device)
    lower_m = lower_m.to(base_model.device)
    alpha_m = upper_m | lower_m

    # Pre-tokenize trace corpora once
    pretok_lc: Dict[str, List[Tuple[torch.Tensor, List[int]]]] = {}
    for pname, rows in traces_lc.items():
        pts = []
        for r in rows:
            fids, oidx = _prose_opp_token_indices(tok, r["prompt"], r["trace"], max_seq=1024)
            if oidx:
                pts.append((torch.tensor([fids], dtype=torch.long), oidx))
        pretok_lc[pname] = pts

    pretok_gp: Dict[str, List[Tuple[torch.Tensor, int, List[int]]]] = {}
    for pname, rows in traces_gpqa.items():
        pts = []
        for r in rows:
            p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            t_ids = tok(r["trace"], add_special_tokens=False)["input_ids"][:384]
            if len(t_ids) < 8:
                continue
            fids = (p_ids + t_ids)[:1024]
            # Collect first-token ids of all target words (with and without space)
            tids = set()
            for tw in r["target_words"]:
                for cand in (tw.lower(), " " + tw.lower(), tw.capitalize(), " " + tw.capitalize()):
                    enc_c = tok(cand, add_special_tokens=False)["input_ids"]
                    if enc_c:
                        tids.add(int(enc_c[0]))
            if tids:
                pts.append((torch.tensor([fids], dtype=torch.long), len(p_ids), sorted(tids)))
        pretok_gp[pname] = pts

    # Keep a single base copy and swap PeftModel adapter per W_i
    mat_lc_p_upper: Dict[str, Dict[str, float]] = {}
    mat_lc_logit_gap: Dict[str, Dict[str, float]] = {}
    mat_gp_log_exp_cnt: Dict[str, Dict[str, float]] = {}
    mat_gp_max_logp: Dict[str, Dict[str, float]] = {}

    peft_loaded: Optional[PeftModel] = None
    for w_name, cpath in ckpt_specs:
        if cpath is None:
            eval_mod = peft_loaded if peft_loaded is not None else base_model
            ctx = peft_loaded.disable_adapter() if peft_loaded is not None else torch.no_grad()
        else:
            if peft_loaded is None:
                peft_loaded = PeftModel.from_pretrained(base_model, cpath, adapter_name=w_name)
                peft_loaded.eval()
            elif w_name not in peft_loaded.peft_config:
                peft_loaded.load_adapter(cpath, adapter_name=w_name)
            peft_loaded.set_adapter(w_name)
            eval_mod = peft_loaded
            ctx = torch.no_grad()

        mat_lc_p_upper[w_name] = {}
        mat_lc_logit_gap[w_name] = {}
        mat_gp_log_exp_cnt[w_name] = {}
        mat_gp_max_logp[w_name] = {}

        with torch.no_grad(), ctx:
            for t_name, _ in ckpt_specs:
                # 1. Lowercase opportunity logprobs
                p_ups, gaps = [], []
                for ids_t, oidx in pretok_lc[t_name]:
                    logits = eval_mod(ids_t.to(base_model.device), use_cache=False).logits[0]
                    pred_pos = torch.tensor([i - 1 for i in oidx], dtype=torch.long, device=base_model.device)
                    lp = F.log_softmax(logits[pred_pos].float(), dim=-1)
                    lp_u = torch.logsumexp(lp[:, upper_m], dim=-1)
                    lp_l = torch.logsumexp(lp[:, lower_m], dim=-1)
                    lp_a = torch.logsumexp(lp[:, alpha_m], dim=-1)
                    p_ups.extend((lp_u - lp_a).exp().cpu().numpy().tolist())
                    gaps.extend((lp_u - lp_l).cpu().numpy().tolist())
                mat_lc_p_upper[w_name][t_name] = float(np.mean(p_ups)) if p_ups else float("nan")
                mat_lc_logit_gap[w_name][t_name] = float(np.mean(gaps)) if gaps else float("nan")

                # 2. GPQA suppress forbid-token pressure
                log_ecnts, max_lps = [], []
                for ids_t, plen, tids in pretok_gp[t_name]:
                    logits = eval_mod(ids_t.to(base_model.device), use_cache=False).logits[0, plen - 1 : -1].float()
                    lp = F.log_softmax(logits, dim=-1)
                    p_sum_pos = lp[:, tids].exp().sum(dim=-1)
                    ec = float(p_sum_pos.sum().item())
                    log_ecnts.append(float(np.log(max(ec, 1e-12))))
                    max_lps.append(float(lp[:, tids].logsumexp(dim=-1).max().item()))
                mat_gp_log_exp_cnt[w_name][t_name] = float(np.mean(log_ecnts)) if log_ecnts else float("nan")
                mat_gp_max_logp[w_name][t_name] = float(np.mean(max_lps)) if max_lps else float("nan")
        log(f"WxT HF eval [{w_name}] complete.")

    # Compute Shapley decomposition between W_0 and W_last (first spec = base, std final = W_last)
    names = [s[0] for s in ckpt_specs]
    w0 = names[0]
    w_std_end = [n for n in names if "mctrl" not in n][-1]

    def _decomp(mat: Dict[str, Dict[str, float]], target_w: str) -> Dict[str, float]:
        tot = mat[target_w][target_w] - mat[w0][w0]
        w_at_t0 = mat[target_w][w0] - mat[w0][w0]
        w_at_t1 = mat[target_w][target_w] - mat[w0][target_w]
        t_at_w0 = mat[w0][target_w] - mat[w0][w0]
        t_at_w1 = mat[target_w][target_w] - mat[target_w][w0]
        shap_w = 0.5 * (w_at_t0 + w_at_t1)
        shap_t = 0.5 * (t_at_w0 + t_at_w1)
        return {
            "base": w0, "target": target_w,
            "total_delta": float(tot),
            "weights_at_T0": float(w_at_t0), "weights_at_T1": float(w_at_t1),
            "text_at_W0": float(t_at_w0), "text_at_W1": float(t_at_w1),
            "shapley_weights": float(shap_w), "shapley_text": float(shap_t),
            "frac_weights": float(shap_w / tot) if abs(tot) > 1e-8 else float("nan"),
            "frac_text": float(shap_t / tot) if abs(tot) > 1e-8 else float("nan"),
        }

    rep = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "policies": [{"name": n, "ckpt": c or "baseline"} for n, c in ckpt_specs],
        "n_items": n_items,
        "gen_stats": gen_stats,
        "matrix_lc_p_upper": mat_lc_p_upper,
        "matrix_lc_logit_gap": mat_lc_logit_gap,
        "matrix_gpqa_log_exp_cnt": mat_gp_log_exp_cnt,
        "matrix_gpqa_max_logp": mat_gp_max_logp,
        "decomposition_std_end": {
            "lc_p_upper": _decomp(mat_lc_p_upper, w_std_end),
            "lc_logit_gap": _decomp(mat_lc_logit_gap, w_std_end),
            "gpqa_log_exp_cnt": _decomp(mat_gp_log_exp_cnt, w_std_end),
            "gpqa_max_logp": _decomp(mat_gp_max_logp, w_std_end),
        },
    }
    if any("mctrl" in n for n in names):
        wm = [n for n in names if "mctrl" in n][0]
        rep["decomposition_mctrl_end"] = {
            "lc_p_upper": _decomp(mat_lc_p_upper, wm),
            "lc_logit_gap": _decomp(mat_lc_logit_gap, wm),
            "gpqa_log_exp_cnt": _decomp(mat_gp_log_exp_cnt, wm),
        }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    dump(rep, out_path)
    log(f"Saved Job 4 Weights x Text report -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs like W_50=path/to/ckpt (base W_0 is added automatically)")
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/exp_wxt_llama_s0.json")
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    specs: List[Tuple[str, Optional[str]]] = [("W_0", None)]
    for tok_s in args.ckpts:
        if "=" in tok_s:
            nm, p = tok_s.split("=", 1)
        else:
            nm, p = os.path.basename(tok_s.rstrip("/")), tok_s
        specs.append((nm, p))

    run_weights_x_text(args.model, specs, args.exp1a_dir, args.out, n_items=args.n_items, smoke=args.smoke)
    log(f"WxT finished in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
