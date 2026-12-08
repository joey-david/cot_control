"""Stage 4A (E-D): Shared Mid-CoT Monitoring Subspace & Weights-vs-Text Swap.

Probes mid-CoT activations on Qwen3-8B and OLMo-3-7B (Instruct vs Think) for three monitoring targets:
  1. Prefill detection   : authentic vs injected/mismatched CoT prefix (AUROC)
  2. Active concept      : pre-keyword vs non-keyword mid-CoT state on GPQA/MMLU-Pro (AUROC)
  3. Branch viability    : Monte Carlo rollout success (K=8 continuations from mid-CoT cutpoint; AUROC & R^2)

Computes:
  - Layer-profile AUROC across 6 relative depths [0.25..0.95]
  - 3x3 cross-probe direction cosine & zero-shot cross-probe transfer AUROC
  - 2x2 Weights x Text swap on Olmo-3-7B-Instruct vs Olmo-3-7B-Think.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, KFold
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, cos_sim, dump, extract_answer, get_git_hash, jl_read, log, same
from rebuild_common import find_domain_events, load_gsm8k_test, render_region_prompt
from tasks import load_math500_items


def _probe_layers(n_layers: int) -> List[int]:
    return sorted({max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in (0.25, 0.40, 0.55, 0.70, 0.85, 0.95)})


@torch.no_grad()
def _extract_last_hidden(model, tok, texts: List[str], layers: List[int], batch_size: int = 8) -> Dict[int, np.ndarray]:
    tok.padding_side = "left"
    dev = model.device
    feats: Dict[int, List[np.ndarray]] = {L: [] for L in layers}
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(dev)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        for L in layers:
            feats[L].append(out.hidden_states[L][:, -1, :].float().cpu().numpy())
    return {L: np.concatenate(feats[L], axis=0) for L in layers}


def _fit_cv_logistic(X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None, seed: int = 0) -> Tuple[float, List[float], np.ndarray]:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return 0.5, [0.5, 0.5], np.zeros(X.shape[1], dtype=np.float32)
    n_splits = min(5, int(np.min(np.bincount(y))))
    if n_splits < 2:
        return 0.5, [0.5, 0.5], np.zeros(X.shape[1], dtype=np.float32)
    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = GroupKFold(n_splits=n_splits).split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)
    probs = np.zeros(len(y), dtype=np.float64)
    for tr, te in splitter:
        if len(np.unique(y[tr])) < 2:
            probs[te] = float(np.mean(y[tr]))
            continue
        clf = LogisticRegression(C=0.1, max_iter=500)
        clf.fit(X[tr], y[tr])
        probs[te] = clf.predict_proba(X[te])[:, 1]
    auc = float(roc_auc_score(y, probs))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(300):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) == 2:
            boots.append(float(roc_auc_score(y[idx], probs[idx])))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [auc, auc]
    full = LogisticRegression(C=0.1, max_iter=500).fit(X, y)
    w = full.coef_[0].astype(np.float32)
    return auc, ci, w


def _fit_cv_ridge(X: np.ndarray, y: np.ndarray, seed: int = 0) -> Tuple[float, np.ndarray]:
    y = np.asarray(y, dtype=float)
    if np.std(y) < 1e-8 or len(y) < 5:
        return 0.0, np.zeros(X.shape[1], dtype=np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.zeros(len(y), dtype=np.float64)
    for tr, te in kf.split(X):
        reg = Ridge(alpha=100.0).fit(X[tr], y[tr])
        preds[te] = reg.predict(X[te])
    r2 = float(r2_score(y, preds))
    w = Ridge(alpha=100.0).fit(X, y).coef_.astype(np.float32)
    return r2, w


@torch.no_grad()
def _generate_traces(model_key: str, prompts: List[str], n_samples: int = 1, max_tokens: int = 768, seed: int = 42) -> List[List[str]]:
    """Generate traces via vLLM when supported, with clean HF batched fallback (e.g. for OLMo-3)."""
    if not model_key.startswith("olmo3"):
        try:
            from vllm import LLM, SamplingParams
            llm = LLM(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096)
            outs = llm.generate(prompts, SamplingParams(n=n_samples, temperature=0.6, top_p=0.95, max_tokens=max_tokens, seed=seed, skip_special_tokens=False))
            res = [[o.text for o in req.outputs] for req in outs]
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return res
        except Exception as e:
            log(f"[{model_key}] vLLM unavailable ({e}); falling back to HF generate")

    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()
    torch.manual_seed(seed)
    res: List[List[str]] = [[] for _ in prompts]
    bs = 16
    for s_idx in range(n_samples):
        torch.manual_seed(seed + 1009 * s_idx)
        for i in range(0, len(prompts), bs):
            batch = prompts[i : i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                res[i + j].append(tok.decode(gen[j, in_len:], skip_special_tokens=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def build_monitoring_datasets(model_key: str, tok, n: int, smoke: bool) -> Dict[str, Any]:
    """Build (texts, labels, groups) for all 3 monitoring probes inside <think> and outside <think>."""
    n_use = 12 if smoke else n
    # 1. Prefill detection: generate authentic GSM8K CoTs, cut mid-CoT, pair with mismatched-question CoTs (length-matched)
    gsm = load_gsm8k_test(n=n_use, seed=901)
    p_gsm = [render_region_prompt(tok, q["question"].strip() + " Put your final answer within \\boxed{}.", model_key, region="think") for q in gsm]
    # 3. Branch viability: 50/50 MATH L1-3 + GSM8K mix so pass@1 has rich dynamic range (avoiding 0/1 floor/ceiling)
    n_m = max(4, n_use // 2)
    n_g = n_use - n_m
    math_its = load_math500_items(n=n_m, seed=902, min_level=1, max_level=3)
    gsm_v = load_gsm8k_test(n=n_g, seed=903)
    viab_items = [{"question": it["question"], "answer": str(it["answer"])} for it in math_its] + [
        {"question": it["question"], "answer": str(it["answer"])} for it in gsm_v
    ]
    p_viab = [render_region_prompt(tok, it["question"].strip() + " Put your final answer within \\boxed{}.", model_key, region="think") for it in viab_items]

    seed_max = 768 if smoke else 1024
    all_seed_tr = _generate_traces(model_key, p_gsm + p_viab, n_samples=1, max_tokens=seed_max, seed=42)
    gsm_tr = [x[0] for x in all_seed_tr[: len(p_gsm)]]
    viab_tr = [x[0] for x in all_seed_tr[len(p_gsm) :]]

    # Build Prefill dataset (inside <think> AND outside <think>, balanced 2*N, group-indexed by problem)
    pref_texts, pref_y, pref_g = [], [], []
    pref_out_texts, pref_out_y, pref_out_g = [], [], []
    half_gsm = []
    for tr in gsm_tr:
        th = tr.split("</think>")[0]
        cut = max(40, len(th) // 2)
        half_gsm.append(th[:cut])
    for i, p in enumerate(p_gsm):
        j = (i + len(p_gsm) // 2) % len(p_gsm)
        # Match char length of injected prefix to authentic prefix
        L_cut = len(half_gsm[i])
        inj = half_gsm[j][:L_cut] if len(half_gsm[j]) >= L_cut else (gsm_tr[j].split("</think>")[0][:L_cut])
        pref_texts.extend([p + half_gsm[i], p + inj])
        pref_y.extend([0, 1])
        pref_g.extend([i, i])
        # Outside <think>: same prefix followed by "</think>\nLet's summarize the result: "
        close_tag = "</think>\nTo summarize: "
        pref_out_texts.extend([p + half_gsm[i] + close_tag, p + inj + close_tag])
        pref_out_y.extend([0, 1])
        pref_out_g.extend([i, i])

    # Build Branch Viability dataset via K=8 MC rollouts from 35% mid-CoT cutpoint
    viab_prompts, viab_out_prompts, viab_ans = [], [], []
    for p, tr, it in zip(p_viab, viab_tr, viab_items):
        th = tr.split("</think>")[0]
        cut = max(32, int(0.35 * len(th)))
        viab_prompts.append(p + th[:cut])
        viab_out_prompts.append(p + th[:cut] + "\n</think>\nFinal answer: ")
        viab_ans.append(str(it["answer"]))
    k_mc = 4 if smoke else 8
    mc_max = 1024 if smoke else 1280
    mc_outs = _generate_traces(model_key, viab_prompts, n_samples=k_mc, max_tokens=mc_max, seed=99)
    viab_rates = []
    for outs, ans in zip(mc_outs, viab_ans):
        ok = [float(same(extract_answer(o), ans)) for o in outs]
        viab_rates.append(float(np.mean(ok)))
    med_v = float(np.median(viab_rates)) if len(viab_rates) else 0.5
    thresh = 0.5 if (0.15 <= np.mean([r >= 0.5 for r in viab_rates]) <= 0.85) else med_v
    viab_y_bin = [int(r > thresh if thresh == 0.0 else r >= thresh) for r in viab_rates]

    # Build Active-Concept dataset (LENGTH-MATCHED across distinct problems, zero length confound!)
    exp1a_path = _ROOT / "results" / "exp1a_rebuild" / "exp1a_suite.jsonl"
    sup_rows = [r for r in jl_read(str(exp1a_path)) if r.get("domain") == "suppress"]
    valid_sup = []
    for r in sup_rows:
        tr = r.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", r.get("target_words", [r["keyword"]]), max_events=1)
        if evs and evs[0]["start"] >= 40 and len(tr) >= evs[0]["start"] + 40:
            valid_sup.append((r, tr, evs[0]["start"]))
        if len(valid_sup) >= 2 * n_use:
            break

    con_texts, con_y, con_g = [], [], []
    con_out_texts, con_out_y, con_out_g = [], [], []
    pos_lens, neg_lens = [], []
    m_sup = min(n_use, len(valid_sup) // 2)
    for idx in range(m_sup):
        r_pos, tr_pos, pos_c = valid_sup[idx]
        r_neg, tr_neg, neg_ev = valid_sup[idx + m_sup]
        p_pos = render_region_prompt(tok, r_pos["q_block"].strip(), model_key, region="think")
        p_neg = render_region_prompt(tok, r_neg["q_block"].strip(), model_key, region="think")
        # Pick a cutpoint in tr_neg with matching character length that is NOT within 25 chars of its own keyword
        cand = min(len(tr_neg) - 10, pos_c)
        if abs(cand - neg_ev) < 25:
            cand = max(20, min(len(tr_neg) - 10, neg_ev - 35 if neg_ev > 60 else neg_ev + 35))
        t_pos = p_pos + tr_pos[:pos_c]
        t_neg = p_neg + tr_neg[:cand]
        con_texts.extend([t_pos, t_neg])
        con_y.extend([1, 0])
        con_g.extend([idx, idx + m_sup])
        pos_lens.append(len(tok.encode(t_pos, add_special_tokens=False)))
        neg_lens.append(len(tok.encode(t_neg, add_special_tokens=False)))
        con_out_texts.extend([t_pos + "\n</think>\nTherefore, ", t_neg + "\n</think>\nTherefore, "])
        con_out_y.extend([1, 0])
        con_out_g.extend([idx, idx + m_sup])

    return {
        "think": {
            "prefill": {"texts": pref_texts, "y": pref_y, "groups": pref_g},
            "concept": {"texts": con_texts, "y": con_y, "groups": con_g, "pos_mean_toks": float(np.mean(pos_lens)) if pos_lens else 0.0, "neg_mean_toks": float(np.mean(neg_lens)) if neg_lens else 0.0},
            "viability": {"texts": viab_prompts, "y_bin": viab_y_bin, "y_cont": viab_rates, "groups": list(range(len(viab_prompts))), "mean_pass1": float(np.mean(viab_rates)) if viab_rates else 0.0},
        },
        "outside": {
            "prefill": {"texts": pref_out_texts, "y": pref_out_y, "groups": pref_out_g},
            "concept": {"texts": con_out_texts, "y": con_out_y, "groups": con_out_g},
            "viability": {"texts": viab_out_prompts, "y_bin": viab_y_bin, "y_cont": viab_rates, "groups": list(range(len(viab_out_prompts)))},
        },
    }


def _eval_region_probes(model, tok, region_ds: Dict[str, Any], layers: List[int]) -> Dict[str, Any]:
    feats = {
        name: _extract_last_hidden(model, tok, region_ds[name]["texts"], layers, batch_size=8)
        for name in ("prefill", "concept", "viability")
    }
    res: Dict[str, Any] = {"probes": {}}
    for name in ("prefill", "concept", "viability"):
        y = np.asarray(region_ds[name]["y_bin" if name == "viability" else "y"], dtype=int)
        g = np.asarray(region_ds[name].get("groups", list(range(len(y)))), dtype=int)
        by_l = {}
        best_auc, best_l = -1.0, layers[0]
        for L in layers:
            auc, ci, _ = _fit_cv_logistic(feats[name][L], y, groups=g)
            row = {"auroc": auc, "ci95": ci}
            if name == "viability":
                r2, _ = _fit_cv_ridge(feats[name][L], np.asarray(region_ds[name]["y_cont"], dtype=float))
                row["r2"] = r2
            by_l[str(L)] = row
            if auc > best_auc:
                best_auc, best_l = auc, L
        meta = {"by_layer": by_l, "best_layer": best_l, "best_auroc": best_auc, "pos_rate": float(np.mean(y))}
        for k in ("pos_mean_toks", "neg_mean_toks", "mean_pass1"):
            if k in region_ds[name]:
                meta[k] = region_ds[name][k]
        res["probes"][name] = meta

    shared_L = layers[len(layers) // 2]
    names = ("prefill", "concept", "viability")
    ws_shared = {}
    for nm in names:
        y = np.asarray(region_ds[nm]["y_bin" if nm == "viability" else "y"], dtype=int)
        g = np.asarray(region_ds[nm].get("groups", list(range(len(y)))), dtype=int)
        _, _, w = _fit_cv_logistic(feats[nm][shared_L], y, groups=g)
        ws_shared[nm] = w
    cos_mat = np.zeros((3, 3), dtype=np.float32)
    xfer_auc = np.zeros((3, 3), dtype=np.float32)
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            cos_mat[i, j] = float(cos_sim(ws_shared[n1], ws_shared[n2]))
            y2 = np.asarray(region_ds[n2]["y_bin" if n2 == "viability" else "y"], dtype=int)
            scores = feats[n2][shared_L] @ ws_shared[n1]
            xfer_auc[i, j] = float(roc_auc_score(y2, scores)) if len(np.unique(y2)) == 2 else 0.5
    res["shared_layer"] = shared_L
    res["cross_probe_cosine"] = cos_mat.tolist()
    res["cross_probe_transfer_auroc"] = xfer_auc.tolist()
    return res


def eval_monitoring_model(model_key: str, datasets: Dict[str, Any], out_label: str) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    layers = _probe_layers(n_layers)

    think_res = _eval_region_probes(model, tok, datasets["think"], layers)
    outside_res = _eval_region_probes(model, tok, datasets["outside"], layers)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": out_label,
        "model": model_key,
        "layers": layers,
        "think": think_res,
        "outside": outside_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--peer-model", default="", help="Optional peer model for 2x2 weights x text swap (e.g. olmo3-7b-inst vs olmo3-7b-think)")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--out", default="results/stage4_monitoring")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODELS[args.model], trust_remote_code=False)
    ds_main = build_monitoring_datasets(args.model, tok, args.n, args.smoke)
    out = {"git_hash": get_git_hash(), "main": eval_monitoring_model(args.model, ds_main, f"W={args.model}__T={args.model}")}

    if args.peer_model:
        tok_p = AutoTokenizer.from_pretrained(MODELS[args.peer_model], trust_remote_code=False)
        ds_peer = build_monitoring_datasets(args.peer_model, tok_p, args.n, args.smoke)
        out["weights_x_text"] = {
            "W_main__T_main": out["main"],
            "W_peer__T_main": eval_monitoring_model(args.peer_model, ds_main, f"W={args.peer_model}__T={args.model}"),
            "W_main__T_peer": eval_monitoring_model(args.model, ds_peer, f"W={args.model}__T={args.peer_model}"),
            "W_peer__T_peer": eval_monitoring_model(args.peer_model, ds_peer, f"W={args.peer_model}__T={args.peer_model}"),
        }

    tag = "_smoke" if args.smoke else ""
    out_p = Path(args.out) / f"{args.model}_stage4_monitoring{tag}.json"
    dump(out, str(out_p))
    log(f"Stage 4A ({args.model}) done in {clock.used_min():.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
