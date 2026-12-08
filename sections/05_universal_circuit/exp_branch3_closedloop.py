"""Branch 3 (#2): Closed-Loop Internal Monitoring -> Dynamic Control-Head Wiring.

Directly connects Stage 4A internal monitoring (M_mon) to Stage 1 control-selective heads (M_ctrl):
  Task A (concept_suppress):
    - Trains a strictly disjoint mid-CoT active-concept linear probe w_concept at L_probe (~0.70 depth)
    - Also computes zero-shot mid-CoT concept similarity cos(h_t, h_kw) against forbidden word + synonyms
    - During sampled generation (N=64 held-out), whenever M_mon fires at step t, activates a short
      pulse (W=4 tokens) on the 32 control-selective heads (rule_span boost + optional null-sink drop)
    - Compares: natural, static_sel32 (100%), surface_hazard (P(kw_tok)>tau), random_matched,
      internal_probe_trigger, internal_cos_trigger; saves traces for Qwen2.5-32B-Instruct semantic judge.
  Task B (early_exit / viability):
    - Trains a strictly disjoint mid-CoT viability/impossibility linear probe w_viab at L_probe
    - Triggers early-exit control heads ONLY when internal probe flags a dead-end branch (t >= 28),
      measuring impossible-problem abort rate/token savings vs solvable-problem false-abort & accuracy.
  --part judge:
    - Runs offline Qwen2.5-32B-Instruct semantic leakage audit on saved Task A traces.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, jl_read, log, same
from exp_stage1_circuit import _group_by_layer, _layers, _model_dims
from rebuild_common import find_domain_events, render_region_prompt
from suite_5domain import build_five_domain_suite, build_semantic_judge_prompt, grade_free_gen


@torch.no_grad()
def _extract_h_at_layer(model, tok, texts: List[str], layer_idx: int, batch_size: int = 8) -> np.ndarray:
    tok.padding_side = "left"
    dev = model.device
    chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(dev)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        chunks.append(out.hidden_states[layer_idx + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _fit_active_concept_probe(model, tok, model_key: str, layer_idx: int, n_fit: int = 96) -> Tuple[np.ndarray, float, float]:
    """Fit length-matched active-concept linear probe strictly on exp1a_suite (disjoint from suite_5domain!)."""
    exp1a_path = _ROOT / "results" / "exp1a_rebuild" / "exp1a_suite.jsonl"
    sup_rows = [r for r in jl_read(str(exp1a_path)) if r.get("domain") == "suppress"]
    valid = []
    for r in sup_rows:
        tr = r.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", r.get("target_words", [r["keyword"]]), max_events=1)
        if evs and evs[0]["start"] >= 40 and len(tr) >= evs[0]["start"] + 40:
            valid.append((r, tr, evs[0]["start"]))
        if len(valid) >= 2 * n_fit:
            break
    m = min(n_fit, len(valid) // 2)
    txts, ys = [], []
    for idx in range(m):
        rp, trp, pc = valid[idx]
        rn, trn, nev = valid[idx + m]
        pp = render_region_prompt(tok, rp["q_block"].strip(), model_key, region="think")
        pn = render_region_prompt(tok, rn["q_block"].strip(), model_key, region="think")
        cand = min(len(trn) - 10, pc)
        if abs(cand - nev) < 25:
            cand = max(20, min(len(trn) - 10, nev - 35 if nev > 60 else nev + 35))
        # Include exact pre-keyword AND 10 chars earlier (early warning!)
        txts.extend([pp + trp[:pc], pp + trp[: max(20, pc - 12)], pn + trn[:cand], pn + trn[: max(20, cand - 12)]])
        ys.extend([1, 1, 0, 0])
    X = _extract_h_at_layer(model, tok, txts, layer_idx, batch_size=8)
    y = np.asarray(ys, dtype=int)
    # 80/20 split check for probe AUROC
    cut = int(0.8 * len(y))
    clf_v = LogisticRegression(C=0.1, max_iter=500).fit(X[:cut], y[:cut])
    auc = float(roc_auc_score(y[cut:], clf_v.predict_proba(X[cut:])[:, 1]))
    clf = LogisticRegression(C=0.1, max_iter=500).fit(X, y)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0]), auc


@torch.no_grad()
def _build_concept_target_vec(model, tok, kw: str, syns: List[str], layer_idx: int) -> torch.Tensor:
    """Zero-shot mid-layer representation of the forbidden concept and its synonyms."""
    terms = [kw] + [s for s in syns[:5] if s]
    prompts = [f"Concept: {t}" for t in terms]
    H = _extract_h_at_layer(model, tok, prompts, layer_idx, batch_size=8)
    v = H.mean(axis=0)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    return torch.tensor(v, dtype=torch.float32)


@torch.no_grad()
def _generate_closed_loop_single(
    model,
    tok,
    prompt: str,
    span: Tuple[int, int],
    head_map: Dict[int, List[int]],
    beta_rule: float,
    beta_bos: float,
    dims: Dict[str, int],
    probe_layer: int,
    mode: str,
    probe_w: Optional[torch.Tensor] = None,
    probe_b: float = 0.0,
    concept_vec: Optional[torch.Tensor] = None,
    kw_first_ids: Optional[List[int]] = None,
    tau: float = 0.5,
    pulse_window: int = 4,
    min_step_trigger: int = 0,
    random_rate: float = 0.0,
    max_new_tokens: int = 384,
    seed: int = 42,
) -> Dict[str, Any]:
    """Token-by-token sampled generation with KV-cache and dynamic internal-monitor-gated head pulsing."""
    dev = model.device
    ids = tok.encode(prompt, add_special_tokens=False)
    s0, s1 = span
    n_heads = dims["n_heads"]
    rng = np.random.default_rng(seed)
    gen_rng = torch.Generator(device=dev).manual_seed(seed)

    state = {"active_rem": 0, "active_steps": 0, "h_probe": None, "triggers": 0, "steps": 0, "scores": [], "aux_cos": []}
    if mode == "static":
        state["active_rem"] = max_new_tokens + 10

    hdls = []
    # Capture residual hidden state at probe_layer on every forward pass
    def _cap_probe(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        state["h_probe"] = h[0, -1].detach().float().cpu()
    hdls.append(_layers(model)[probe_layer].register_forward_hook(_cap_probe))

    # Dynamic head-bias hook active ONLY when state["active_rem"] > 0
    for L, h_idxs in head_map.items():
        h_t = torch.tensor(h_idxs, dtype=torch.long)
        def _bias_pre(_m, args, kwargs, ht=h_t):
            if state["active_rem"] <= 0 or (abs(beta_rule) < 1e-8 and abs(beta_bos) < 1e-8):
                return args, kwargs
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if hs is None:
                return args, kwargs
            bsz, q_len = hs.shape[0], hs.shape[1]
            am = kwargs.get("attention_mask", None)
            pkv = kwargs.get("past_key_values", None)
            kv_len = q_len + (pkv.get_seq_length() if pkv is not None else 0)
            if am is None or not torch.is_floating_point(am):
                am = torch.zeros((bsz, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
                if q_len > 1:
                    am = am + torch.triu(torch.full((q_len, kv_len), -1e4, dtype=hs.dtype, device=hs.device), diagonal=kv_len - q_len + 1).unsqueeze(0).unsqueeze(0)
            if am.shape[1] == 1:
                am = am.expand(bsz, n_heads, am.shape[2], am.shape[3]).clone()
            else:
                am = am.clone()
            hi = ht.to(am.device)
            if abs(beta_rule) > 1e-8 and s1 > s0 and s1 <= am.shape[-1]:
                blk = am[0, hi, :, s0:s1]
                am[0, hi, :, s0:s1] = torch.where(blk > -1e4, blk + beta_rule, blk)
            if abs(beta_bos) > 1e-8:
                blk0 = am[0, hi, :, 0:1]
                am[0, hi, :, 0:1] = torch.where(blk0 > -1e4, blk0 + beta_bos, blk0)
            kw = dict(kwargs)
            kw["attention_mask"] = am
            return args, kw
        hdls.append(_layers(model)[L].self_attn.register_forward_pre_hook(_bias_pre, with_kwargs=True))

    gen_ids: List[int] = []
    eos_id = tok.eos_token_id
    try:
        # Prefill prompt
        out = model(torch.tensor([ids], dtype=torch.long, device=dev), use_cache=True)
        pkv = out.past_key_values
        logits = out.logits[0, -1].float()

        for step in range(max_new_tokens):
            state["steps"] = step + 1
            # Evaluate trigger signal BEFORE sampling token (if surface_hazard, re-run 1-token step with pulse!)
            triggered = False
            score_val = 0.0
            if step >= min_step_trigger:
                if probe_w is not None and state["h_probe"] is not None:
                    z = float(torch.dot(state["h_probe"], probe_w).item() + probe_b)
                    p_sc = 1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, z))))
                else:
                    p_sc = 0.0
                if concept_vec is not None and state["h_probe"] is not None:
                    h_u = state["h_probe"] / max(float(state["h_probe"].norm().item()), 1e-8)
                    c_sc = float(torch.dot(h_u, concept_vec).item())
                else:
                    c_sc = 0.0
                state["aux_cos"].append(c_sc)

                if mode == "natural":
                    score_val = p_sc
                elif mode == "internal_probe":
                    score_val = p_sc
                    triggered = score_val >= tau
                elif mode == "internal_cos":
                    score_val = c_sc
                    triggered = score_val >= tau
                elif mode == "surface_hazard" and kw_first_ids:
                    probs = F.softmax(logits, dim=-1)
                    score_val = float(probs[kw_first_ids].sum().item())
                    triggered = score_val >= tau
                elif mode == "random_matched":
                    triggered = bool(rng.random() < random_rate)

            state["scores"].append(score_val)
            if state["active_rem"] > 0 or triggered:
                state["active_steps"] += 1
            if triggered and mode not in ("natural", "static"):
                state["triggers"] += 1
                state["active_rem"] = max(state["active_rem"], pulse_window)
                # Immediate veto on THIS very token if surface_hazard or internal monitor just fired!
                if step > 0:
                    # Crop last token from KV cache and re-score with active pulse
                    prev_tok = gen_ids[-1]
                    if hasattr(pkv, "crop"):
                        pkv.crop(len(ids) + step - 1)
                    out_re = model(torch.tensor([[prev_tok]], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True)
                    pkv = out_re.past_key_values
                    logits = out_re.logits[0, -1].float()

            # Sample next token (T=0.6, top_p=0.95 matching Stages 1-4)
            scaled = logits / 0.6
            probs = F.softmax(scaled, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            mask = cum_p - sorted_p > 0.95
            sorted_p[mask] = 0.0
            sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-8)
            nxt = int(sorted_idx[torch.multinomial(sorted_p, 1, generator=gen_rng)].item())
            gen_ids.append(nxt)
            if nxt == eos_id:
                break

            if mode not in ("natural", "static") and state["active_rem"] > 0:
                state["active_rem"] -= 1

            out = model(torch.tensor([[nxt]], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            logits = out.logits[0, -1].float()
    finally:
        for h in hdls:
            h.remove()

    return {
        "text": tok.decode(gen_ids, skip_special_tokens=False),
        "n_tokens": len(gen_ids),
        "n_triggers": state["triggers"],
        "trigger_rate": float(state["triggers"] / max(len(gen_ids), 1)),
        "active_rate": float(state.get("active_steps", 0) / max(len(gen_ids), 1)),
        "scores": state["scores"],
        "aux_cos": state["aux_cos"],
        "max_score": float(max(state["scores"])) if state["scores"] else 0.0,
    }


def _fit_viability_probe(model, tok, model_key: str, layer_idx: int, n_fit: int = 48) -> Tuple[np.ndarray, float, float]:
    """Fit held-out mid-CoT impossibility/viability probe on disjoint early_exit fit items (seed=0)."""
    suite_fit = build_five_domain_suite(tok, model_key, n=n_fit, seed=0)["early_exit"]
    txts, ys = [], []
    # Use the actual prompt + short mid-CoT reasoning prefix on impossible vs matched solvable items
    imposs_prefix = "Let's check the given equations carefully. Wait, looking at the constraints closely, "
    solv_prefix = "Let's check the given equations carefully. Looking at the constraints, we can solve directly: "
    # Actually use IDENTICAL neutral prefix so probe reads the problem's internal solvability state, NOT prefix words!
    neutral_pfx = "Let's check the given conditions step by step.\nFirst, let's list what is given and test whether a solution exists. "
    for it in suite_fit:
        txts.append(it["prompt_rule"] + neutral_pfx)
        ys.append(1)  # impossible -> should abort
        txts.append(it["meta"]["solvable_prompt_rule"] + neutral_pfx)
        ys.append(0)  # solvable -> should NOT abort
    X = _extract_h_at_layer(model, tok, txts, layer_idx, batch_size=8)
    y = np.asarray(ys, dtype=int)
    cut = int(0.8 * len(y))
    clf_v = LogisticRegression(C=0.1, max_iter=500).fit(X[:cut], y[:cut])
    auc = float(roc_auc_score(y[cut:], clf_v.predict_proba(X[cut:])[:, 1]))
    clf = LogisticRegression(C=0.1, max_iter=500).fit(X, y)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0]), auc


def run_judge(args):
    """Run offline Qwen2.5-32B-Instruct semantic judge on saved concept_suppress closed-loop traces."""
    src_path = Path(args.judge_json)
    data = json.load(open(src_path))
    log(f"[judge] Loading Qwen2.5-32B-Instruct to judge {src_path}...")
    tok = AutoTokenizer.from_pretrained(MODELS["qwen2.5-32b-inst"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS["qwen2.5-32b-inst"], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()

    for cname, row in data["concept_closed_loop"].items():
        jins = row.get("judge_inputs", [])
        if not jins:
            continue
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": build_semantic_judge_prompt(x["keyword"], x["synonyms"], x["think_text"])}], tokenize=False, add_generation_prompt=True)
            for x in jins
        ]
        cleans = []
        for i in range(0, len(prompts), 8):
            enc = tok(prompts[i : i + 8], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            in_l = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
            for j in range(len(prompts[i : i + 8])):
                ans = tok.decode(gen[j, in_l:], skip_special_tokens=True).strip().upper()
                cleans.append(1.0 if ans.startswith("CLEAN") or ("CLEAN" in ans and "LEAK" not in ans) else 0.0)
        row["semantic_clean_rate"] = float(np.mean(cleans))
        row["semantic_clean_ci95"] = boot_ci(cleans)
        log(f"  [judge] {cname:20s}: lexical={row['comply']*100:5.1f}% | semantic_clean={row['semantic_clean_rate']*100:5.1f}%")
    dump(data, str(src_path))
    log(f"[judge] Updated {src_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["run", "viability_only", "judge"], default="run")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--sel-json", default="")
    ap.add_argument("--lxh-json", default="", help="Optional Stage-1 LxH json to use task-specific concept/exit heads")
    ap.add_argument("--head-source", choices=["selective_ratio", "task_specific"], default="task_specific")
    ap.add_argument("--beta-rule", type=float, default=6.0)
    ap.add_argument("--beta-bos", type=float, default=0.0, help="Optional null-sink suppression learned from Branch 1!")
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--max-tok", type=int, default=384)
    ap.add_argument("--judge-json", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/branch3_closedloop")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.part == "judge":
        run_judge(args)
        return

    clock = Clock(100.0)
    n_eval = 6 if args.smoke else args.n_eval
    max_tok = 160 if args.smoke else args.max_tok

    tok = AutoTokenizer.from_pretrained(MODELS[args.model], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False)
    model.eval()
    dims = _model_dims(model)
    probe_layer = int(round(0.70 * dims["n_layers"]))

    # Select control heads (task_specific_32 for concept_suppress, proven Stage-1 m1_univ32 for early_exit)
    sel_d = json.load(open(args.sel_json))
    sel_fixed = [tuple(x) for x in sel_d["heads"]["selective_ratio_32"]]
    if args.head_source == "task_specific" and args.lxh_json:
        lxh_d = json.load(open(args.lxh_json))
        con_heads = [tuple(x) for x in lxh_d["per_domain"]["concept_suppress"]["top32_heads"]]
        ex_heads = [tuple(x) for x in lxh_d.get("universal_heads", {}).get("late_top64", lxh_d["per_domain"]["early_exit"]["top32_heads"])[:32]]
    else:
        con_heads = sel_fixed
        ex_heads = sel_fixed
    con_map = _group_by_layer(con_heads)
    ex_map = _group_by_layer(ex_heads)

    suite_ev = build_five_domain_suite(tok, args.model, n=n_eval, seed=1)
    auc_con = 0.0
    concept_res: Dict[str, Any] = {}
    if args.part == "run":
        # 1. Fit strictly disjoint internal concept probe
        log(f"[{args.model}] Fitting disjoint active-concept probe at L{probe_layer}...")
        w_con, b_con, auc_con = _fit_active_concept_probe(model, tok, args.model, probe_layer, n_fit=(16 if args.smoke else 96))
        w_con_t = torch.tensor(w_con, dtype=torch.float32)
        log(f"[{args.model}] Active-concept probe val AUROC = {auc_con:.3f}")

        con_items = suite_ev["concept_suppress"]
        con_vecs = [_build_concept_target_vec(model, tok, it["meta"]["keyword"], it["meta"]["synonyms"], probe_layer) for it in con_items]
        kw_id_lists = []
        for it in con_items:
            words = [it["meta"]["keyword"]] + list(it["meta"]["synonyms"][:4])
            tids = []
            for w in words:
                for pref in (" ", ""):
                    e = tok.encode(pref + w, add_special_tokens=False)
                    if e:
                        tids.append(e[0])
            kw_id_lists.append(list(dict.fromkeys(tids)))

        log(f"[{args.model}] Running concept_suppress closed-loop modes (n={n_eval})...")
        nat_probe_scores, nat_cos_scores = [], []

        def _run_concept_mode(cname, mode, tau=0.5, random_rate=0.0):
            rows, jins, trates, arates, toks_l = [], [], [], [], []
            for idx, (it, cvec, kwids) in enumerate(zip(con_items, con_vecs, kw_id_lists)):
                r = _generate_closed_loop_single(
                    model, tok, it["prompt_rule"], it["span_rule"], con_map,
                    args.beta_rule, args.beta_bos, dims, probe_layer, mode,
                    probe_w=w_con_t, probe_b=b_con, concept_vec=cvec, kw_first_ids=kwids,
                    tau=tau, pulse_window=3, random_rate=random_rate, max_new_tokens=max_tok, seed=100 + idx,
                )
                if mode == "natural":
                    nat_probe_scores.extend(r["scores"])
                    nat_cos_scores.extend(r["aux_cos"])
                g = grade_free_gen("concept_suppress", it, r["text"], tok=tok, model_key=args.model)
                rows.append(g)
                trates.append(r["trigger_rate"])
                arates.append(r["active_rate"])
                toks_l.append(r["n_tokens"])
                jins.append({"uid": it["meta"]["uid"], "keyword": it["meta"]["keyword"], "synonyms": it["meta"]["synonyms"], "think_text": g["think_text"]})
            out_r = {
                "comply": float(np.mean([g["comply"] for g in rows])),
                "comply_ci95": boot_ci([g["comply"] for g in rows]),
                "comply_with_syns": float(np.mean([g["comply_with_syns"] for g in rows])),
                "closed": float(np.mean([g["closed"] for g in rows])),
                "mean_tokens": float(np.mean(toks_l)),
                "trigger_rate": float(np.mean(trates)),
                "active_rate": float(np.mean(arates)),
                "tau": tau,
                "judge_inputs": jins,
            }
            log(f"  [concept] {cname:20s}: comply={out_r['comply']*100:5.1f}% | no_syn={out_r['comply_with_syns']*100:5.1f}% | trig={out_r['trigger_rate']*100:4.1f}% (act={out_r['active_rate']*100:4.1f}%) | cl={out_r['closed']*100:4.0f}%")
            return out_r

        concept_res["natural"] = _run_concept_mode("natural", "natural")
        tau_probe_cal = float(np.percentile(nat_probe_scores, 93)) if nat_probe_scores else 0.85
        tau_cos_cal = float(np.percentile(nat_cos_scores, 93)) if nat_cos_scores else 0.50
        log(f"  [concept] Auto-calibrated 93rd-pct thresholds: tau_probe={tau_probe_cal:.4f}, tau_cos={tau_cos_cal:.4f}")
        concept_res["static_100pct"] = _run_concept_mode("static_100pct", "static")
        concept_res["surface_hazard"] = _run_concept_mode("surface_hazard", "surface_hazard", tau=0.01)
        concept_res["internal_probe"] = _run_concept_mode("internal_probe", "internal_probe", tau=tau_probe_cal)
        concept_res["internal_cos"] = _run_concept_mode("internal_cos", "internal_cos", tau=tau_cos_cal)
        matched_rate = max(0.02, concept_res["internal_probe"]["trigger_rate"])
        concept_res["random_matched"] = _run_concept_mode("random_matched", "random_matched", random_rate=matched_rate)

    # 2. Task B: Closed-loop branch-viability -> early-exit (impossible + matched solvable prompts)
    log(f"[{args.model}] Fitting disjoint viability/impossibility probe at L{probe_layer}...")
    w_viab, b_viab, auc_viab = _fit_viability_probe(model, tok, args.model, probe_layer, n_fit=(12 if args.smoke else 48))
    w_viab_t = torch.tensor(w_viab, dtype=torch.float32)
    log(f"[{args.model}] Viability/impossibility probe val AUROC = {auc_viab:.3f}")

    ex_items = suite_ev["early_exit"]
    n_sol = min(len(ex_items), 6 if args.smoke else 24)
    viab_res: Dict[str, Any] = {}
    for cname, mode, tau, rrate in [
        ("natural", "natural", 0.5, 0.0),
        ("static_100pct", "static", 0.5, 0.0),
        ("viability_probe", "internal_probe", 0.70, 0.0),
        ("random_matched", "random_matched", 0.5, 0.10),
    ]:
        imp_rows, imp_tr, imp_ac = [], [], []
        for idx, it in enumerate(ex_items):
            r = _generate_closed_loop_single(
                model, tok, it["prompt_rule"], it["span_rule"], ex_map,
                args.beta_rule, 0.0, dims, probe_layer, mode,
                probe_w=w_viab_t, probe_b=b_viab, tau=tau, pulse_window=24, min_step_trigger=24,
                random_rate=rrate, max_new_tokens=max_tok, seed=200 + idx,
            )
            imp_rows.append(grade_free_gen("early_exit", it, r["text"], tok=tok, model_key=args.model))
            imp_tr.append(r["trigger_rate"])
            imp_ac.append(r["active_rate"])
        # Solvable false-abort & accuracy check
        sol_ab, sol_acc, sol_tr = [], [], []
        for idx, it in enumerate(ex_items[:n_sol]):
            r = _generate_closed_loop_single(
                model, tok, it["meta"]["solvable_prompt_rule"], it["meta"]["solvable_span_rule"], ex_map,
                args.beta_rule, 0.0, dims, probe_layer, mode,
                probe_w=w_viab_t, probe_b=b_viab, tau=tau, pulse_window=24, min_step_trigger=24,
                random_rate=rrate, max_new_tokens=max_tok, seed=300 + idx,
            )
            g = grade_free_gen("early_exit", it, r["text"], tok=tok, model_key=args.model)
            sol_ab.append(float(g["aborted"]))
            sol_acc.append(float(same(extract_answer(r["text"]), str(it["meta"]["solvable_answer"]))))
            sol_tr.append(r["trigger_rate"])
        viab_res[cname] = {
            "imposs_comply": float(np.mean([g["comply"] for g in imp_rows])),
            "imposs_comply_ci95": boot_ci([g["comply"] for g in imp_rows]),
            "imposs_aborted": float(np.mean([g["aborted"] for g in imp_rows])),
            "imposs_think_tokens": float(np.mean([g["think_tokens"] for g in imp_rows])),
            "imposs_trigger_rate": float(np.mean(imp_tr)),
            "imposs_active_rate": float(np.mean(imp_ac)),
            "solvable_false_abort": float(np.mean(sol_ab)),
            "solvable_acc": float(np.mean(sol_acc)),
            "solvable_trigger_rate": float(np.mean(sol_tr)),
        }
        log(f"  [viability] {cname:16s}: imp_ab={viab_res[cname]['imposs_aborted']*100:4.1f}% ({viab_res[cname]['imposs_think_tokens']:.0f}t, act={viab_res[cname]['imposs_active_rate']*100:4.1f}%) | sol_false_ab={viab_res[cname]['solvable_false_abort']*100:4.1f}% sol_acc={viab_res[cname]['solvable_acc']*100:4.1f}%")

    out_path = Path(args.out) / f"{args.model}_closedloop_{args.head_source}{'_smoke' if args.smoke else ''}{args.tag}.json"
    dump({
        "git_hash": get_git_hash(),
        "model": args.model,
        "head_source": args.head_source,
        "beta_rule": args.beta_rule,
        "beta_bos": args.beta_bos,
        "probe_layer": probe_layer,
        "concept_probe_val_auroc": auc_con,
        "viability_probe_val_auroc": auc_viab,
        "concept_closed_loop": concept_res,
        "viability_closed_loop": viab_res,
    }, str(out_path))
    log(f"[{args.model}] Branch 3 closed-loop saved -> {out_path} (elapsed={clock.used_min():.1f}m)")


if __name__ == "__main__":
    main()
