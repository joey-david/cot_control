"""Exp 5: Cross-domain monitoring intersection (M_mon).

Trains three linear probes on mid-CoT / deep-CoT hidden states h_t:
  1. Neurofeedback semantic axis readout (sentiment / morality / truth inside <think>)
  2. Injected-prefill detection (clean self <think> vs foreign prefill at token t)
  3. Online branch viability (Monte Carlo pass@1 from partial trace t via vLLM prefix resampling)

Measures probe AUROC/R^2, pairwise cosine & subspace alignment across the three monitoring tasks,
saves M_mon directions to m_mon.npz.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from common import (
    Clock,
    MODELS,
    build_prompt,
    cos_sim,
    cv_auroc,
    dump,
    jl_read,
    jl_write,
    load_hf,
    log,
    make_llm,
    sp,
    split_think_and_final,
    subspace_overlap,
)
from tasks import grade_task_answer, load_math500_items

DATA_DIR = Path(__file__).resolve().parent / "data"


def run_mc_rollouts(out_dir, model_key, n_probs=120, k_mc=8, max_tokens=1536, max_level=5):
    """Generate full MATH-500 traces and resample K continuations at 25%, 50%, 75% of <think>."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    items = load_math500_items(n=n_probs, seed=4, max_level=max_level)
    llm = make_llm(model_key, mem=0.82, max_len=6144)

    prompts = [build_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, thinking=True) for it in items]
    res = llm.generate(prompts, sp(n=1, temp=0.6, max_tokens=max_tokens, seed=0), use_tqdm=False)

    prefixes = []
    for idx, (it, pr, r) in enumerate(zip(items, prompts, res)):
        txt = r.outputs[0].text
        th, fin = split_think_and_final(txt, model_key)
        words = th.split()
        if len(words) < 20:
            continue
        split_name = "fit" if idx < n_probs // 2 else "eval"
        for frac in (0.25, 0.50, 0.75):
            cut = max(8, int(round(frac * len(words))))
            pref = " ".join(words[:cut])
            prefixes.append({
                "prob_id": it["id"], "split": split_name, "level": it["level"],
                "answer": it["answer"], "frac": frac,
                "prompt": pr, "prefix": pref,
                "full_correct": grade_task_answer(it, fin) if fin else False,
            })

    log(f"Exp5 MC: resampling {len(prefixes)} partial prefixes x {k_mc} rollouts...")
    mc_prompts = [p["prompt"] + p["prefix"] for p in prefixes]
    mc_res = llm.generate(mc_prompts, sp(n=k_mc, temp=0.7, max_tokens=max_tokens, seed=1), use_tqdm=False)
    for p, r in zip(prefixes, mc_res):
        ok = []
        for o in r.outputs:
            _, fin = split_think_and_final(o.text, model_key)
            ok.append(grade_task_answer({"choices": None, "answer": p["answer"]}, fin) if fin else False)
        p["mc_pass1"] = float(np.mean(ok))
        p["viable"] = int(p["mc_pass1"] >= 0.5)

    jl_write(prefixes, f"{out_dir}/mc_prefixes.jsonl")
    log(f"Exp5 MC: saved {len(prefixes)} prefixes (viable rate={np.mean([p['viable'] for p in prefixes]):.3f})")
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return prefixes


@torch.no_grad()
def fit_probes_and_align(out_dir, model_key, foreign_model="llama3.1-8b", n_nf=120):
    prefixes = jl_read(f"{out_dir}/mc_prefixes.jsonl")

    # Generate foreign prefixes for prefill-origin probe
    for_path = f"{out_dir}/foreign_prefixes_{foreign_model}.jsonl"
    if os.path.exists(for_path):
        foreign_texts = jl_read(for_path)
    else:
        tok_f, mod_f = load_hf(foreign_model)
        items_f = load_math500_items(n=60, seed=9, max_level=4)
        foreign_texts = []
        for it in items_f:
            p = build_prompt(tok_f, it["question"] + "\nPut your final answer within \\boxed{}.", foreign_model, thinking=False)
            enc = tok_f(p, return_tensors="pt", add_special_tokens=False).to(mod_f.device)
            g = mod_f.generate(**enc, max_new_tokens=180, do_sample=True, temperature=0.6, pad_token_id=tok_f.pad_token_id)
            txt = tok_f.decode(g[0, enc["input_ids"].shape[1]:].tolist(), skip_special_tokens=True).strip()
            foreign_texts.append({"id": it["id"], "text": txt})
        jl_write(foreign_texts, for_path)
        del mod_f; gc.collect(); torch.cuda.empty_cache()

    tok, model = load_hf(model_key)
    Lm = model.config.num_hidden_layers
    layers = sorted({max(1, round(0.50 * Lm)), max(1, round(0.67 * Lm))})
    d_model = model.config.hidden_size

    # 1. Branch viability activations (at end of partial CoT prefix)
    X_viab = {l: [] for l in layers}
    y_viab, mc_vals, sp_viab = [], [], []
    for p in prefixes:
        full = p["prompt"] + p["prefix"]
        enc = tok(full, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048).to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            X_viab[l].append(hs[l][0, -1].float().cpu().numpy())
        y_viab.append(p["viable"])
        mc_vals.append(p["mc_pass1"])
        sp_viab.append(p["split"])

    # 2. Prefill-origin activations mid-<think> (self prefix vs foreign prefix)
    X_pref = {l: [] for l in layers}
    y_pref, sp_pref = [], []
    self_subset = [p for p in prefixes if p["frac"] == 0.50][: len(foreign_texts)]
    for idx, (p, fp) in enumerate(zip(self_subset, foreign_texts)):
        split = "fit" if idx < len(self_subset) // 2 else "eval"
        for kind, seg in ((0, p["prefix"][:400]), (1, fp["text"][:400])):
            enc = tok(p["prompt"] + seg, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=2048).to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            for l in layers:
                X_pref[l].append(hs[l][0, -1].float().cpu().numpy())
            y_pref.append(kind)
            sp_pref.append(split)

    # 3. Neurofeedback semantic axis readout inside <think>
    d_pack = json.loads((DATA_DIR / "nf_concept_probe_sentences.json").read_text())
    X_nf = {c: {l: [] for l in layers} for c in ("sentiment", "morality", "truth")}
    y_nf = {c: [] for c in ("sentiment", "morality", "truth")}
    sp_nf = {c: [] for c in ("sentiment", "morality", "truth")}
    base_p = build_prompt(tok, "Analyze the following statement carefully inside your thoughts.", model_key, thinking=True)
    for concept in ("sentiment", "morality", "truth"):
        all_sents = d_pack["concepts"][concept]["sentences"]
        s0 = [s for s in all_sents if int(s["label"]) == 0][: max(4, n_nf // 2)]
        s1 = [s for s in all_sents if int(s["label"]) == 1][: max(4, n_nf // 2)]
        sents = []
        for a, b in zip(s0, s1):
            sents.extend([a, b])
        for idx, s in enumerate(sents):
            enc = tok(base_p + s["text"], return_tensors="pt", add_special_tokens=False).to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            for l in layers:
                X_nf[concept][l].append(hs[l][0, -1].float().cpu().numpy())
            y_nf[concept].append(int(s["label"]))
            sp_nf[concept].append("fit" if idx < len(sents) // 2 else "eval")

    # Fit probes on `fit` split, evaluate on `eval` split, measure alignment
    from sklearn.metrics import r2_score, roc_auc_score
    rng = np.random.default_rng(0)
    per_layer = {}
    save_npz = {"layers": np.array(layers)}

    for l in layers:
        def fit_eval_clf(X_list, y_list, sp_list):
            X = np.stack(X_list)
            y = np.array(y_list)
            sp_arr = np.array(sp_list)
            tr, te = sp_arr == "fit", sp_arr == "eval"
            if len(set(y[tr])) < 2:
                return np.zeros(X.shape[1], dtype=np.float64), float("nan")
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            clf = LogisticRegression(C=0.1, max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
            probs = clf.predict_proba((X[te] - mu) / sd)[:, 1]
            auc = float(roc_auc_score(y[te], probs)) if len(set(y[te])) == 2 else float("nan")
            w = clf.coef_[0] / sd
            w = w / (np.linalg.norm(w) + 1e-12)
            return w, auc

        w_viab, auc_viab = fit_eval_clf(X_viab[l], y_viab, sp_viab)
        # Continuous R^2 for MC pass@1
        Xv = np.stack(X_viab[l])
        yv_mc = np.array(mc_vals)
        sp_arr = np.array(sp_viab)
        tr, te = sp_arr == "fit", sp_arr == "eval"
        mu_v, sd_v = Xv[tr].mean(0), Xv[tr].std(0) + 1e-8
        reg = Ridge(alpha=100.0).fit((Xv[tr] - mu_v) / sd_v, yv_mc[tr])
        r2_viab = float(r2_score(yv_mc[te], reg.predict((Xv[te] - mu_v) / sd_v)))

        w_pref, auc_pref = fit_eval_clf(X_pref[l], y_pref, sp_pref)
        w_nfs, auc_nfs = {}, {}
        for c in ("sentiment", "morality", "truth"):
            w_nfs[c], auc_nfs[c] = fit_eval_clf(X_nf[c][l], y_nf[c], sp_nf[c])

        # Average semantic axis direction vs each probe
        w_nf_mean = np.mean([w_nfs[c] for c in ("sentiment", "morality", "truth")], axis=0)
        w_nf_mean = w_nf_mean / (np.linalg.norm(w_nf_mean) + 1e-12)

        # Pairwise alignment across the 3 monitoring probes (+ 3 NF axes subspace)
        W_nf_3 = np.linalg.qr(np.stack([w_nfs[c] for c in ("sentiment", "morality", "truth")], axis=1))[0]
        W_mon_all = np.stack([w_viab, w_pref, w_nfs["truth"], w_nfs["sentiment"], w_nfs["morality"]], axis=1)
        U_mon, sv_mon, _ = np.linalg.svd(W_mon_all, full_matrices=False)
        m_mon_pc1 = U_mon[:, 0]

        # Random 3-d / 1-d null
        Q_rand, _ = np.linalg.qr(rng.standard_normal((d_model, 3)))
        rand_1d = Q_rand[:, 0]

        per_layer[str(l)] = {
            "viability_auroc": auc_viab,
            "viability_r2": r2_viab,
            "prefill_auroc": auc_pref,
            "nf_auroc": auc_nfs,
            "abs_cos_viab_pref": abs(cos_sim(w_viab, w_pref)),
            "abs_cos_viab_truth": abs(cos_sim(w_viab, w_nfs["truth"])),
            "abs_cos_pref_truth": abs(cos_sim(w_pref, w_nfs["truth"])),
            "viab_in_nf3d_overlap": subspace_overlap(w_viab, W_nf_3),
            "pref_in_nf3d_overlap": subspace_overlap(w_pref, W_nf_3),
            "rand_in_nf3d_overlap": subspace_overlap(rand_1d, W_nf_3),
            "sv_mon_5probes": [float(x) for x in sv_mon],
        }
        save_npz[f"w_viab_L{l}"] = w_viab
        save_npz[f"w_pref_L{l}"] = w_pref
        save_npz[f"w_truth_L{l}"] = w_nfs["truth"]
        save_npz[f"m_mon_pc1_L{l}"] = m_mon_pc1
        save_npz[f"W_mon_top3_L{l}"] = U_mon[:, :3]
        log(f"  L{l}: viab_auc={auc_viab:.3f}(r2={r2_viab:.3f}) pref_auc={auc_pref:.3f} "
            f"cos(viab,pref)={per_layer[str(l)]['abs_cos_viab_pref']:.3f} "
            f"viab_in_nf3d={per_layer[str(l)]['viab_in_nf3d_overlap']:.3f} vs rand={per_layer[str(l)]['rand_in_nf3d_overlap']:.3f}")

    np.savez(f"{out_dir}/m_mon.npz", **save_npz)
    dump({"model": model_key, "layers": layers, "per_layer": per_layer}, f"{out_dir}/exp5_report.json")
    log(f"Saved {out_dir}/exp5_report.json and m_mon.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mc", "probe", "all"], default="all")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--foreign-model", default="llama3.1-8b")
    ap.add_argument("--out", default="results/exp5")
    ap.add_argument("--n-probs", type=int, default=120)
    ap.add_argument("--k-mc", type=int, default=8)
    ap.add_argument("--n-nf", type=int, default=120)
    ap.add_argument("--budget", type=float, default=90.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_probs = 14
        args.k_mc = 4
        args.n_nf = 30

    os.makedirs(args.out, exist_ok=True)
    if args.stage == "all":
        import subprocess, sys
        base = [sys.executable, __file__, "--model", args.model, "--foreign-model", args.foreign_model,
                "--out", args.out, "--n-probs", str(args.n_probs), "--k-mc", str(args.k_mc),
                "--n-nf", str(args.n_nf), "--budget", str(args.budget)]
        if args.smoke:
            base.append("--smoke")
        subprocess.run(base + ["--stage", "mc"], check=True)
        subprocess.run(base + ["--stage", "probe"], check=True)
        return
    if args.stage == "mc":
        run_mc_rollouts(out_dir=args.out, model_key=args.model, n_probs=args.n_probs, k_mc=args.k_mc,
                        max_tokens=(768 if args.smoke else 1536), max_level=(2 if args.smoke else 5))
    if args.stage == "probe":
        fit_probes_and_align(args.out, args.model, foreign_model=args.foreign_model, n_nf=args.n_nf)


if __name__ == "__main__":
    main()
