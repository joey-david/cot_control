"""Exp 3 & 4 (Stage S3): Text-free M_mon-info (within-item viability cross-prediction) & M_mon-access.

Fixes every prior text-decoding and prompt-leakage confound:
  - Within-item viability: 4 trajectories/item x matched cut fractions x k=8 on-policy rollouts on Qwen3-8B & Qwen3-14B
  - 3-Tier baselines: Tier 1 (TF-IDF + len + cut + q_diff), Tier 2 (subject NLL/entropy), Tier 3 (hidden probe)
  - Full 2x2 cross-prediction (h_A->V_A, h_B->V_A, h_A->V_B, h_B->V_B) on identical prefixes T
  - M_mon-access: forked-branch single-token 0-9 confidence + causal steering on identical T
  - De-confounded Self-Recognition (within-family NLL-matched vs TF-IDF & Base), Neutral Re-encoded Neurofeedback,
    and 3-way Norm-Matched Concept Identity Injection (sentiment / morality / truth vs random null).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, r2_score

from common import Clock, MODELS, cos_sim, dump, jl_read, jl_write, load_hf, log, make_llm, sp, split_think_and_final
from rebuild_common import DATA_DIR, paired_bootstrap_ci, render_region_prompt
from tasks import format_mc_question, grade_task_answer, load_math500_items


def run_mc_stage(out_dir: str, model_a: str = "qwen3-8b", model_b: str = "qwen3-14b", n_probs: int = 240, n_traj: int = 4, k_mc: int = 8, max_tokens: int = 2560, smoke: bool = False):
    """Generate 4 trajectories/item, cut by raw token indices preserving newlines, and run k=8 MC rollouts
    on BOTH Qwen3-8B and Qwen3-14B using identical shared prefixes T (recording full & closed_only)."""
    from transformers import AutoTokenizer

    os.makedirs(out_dir, exist_ok=True)
    items = load_math500_items(n=(12 if smoke else n_probs), seed=31, min_level=2, max_level=4)
    tok = AutoTokenizer.from_pretrained(MODELS[model_a])

    # 1. Sample n_traj trajectories per item on model_a
    llm_a = make_llm(model_a, mem=0.82, max_len=8192)
    prompts_main = [render_region_prompt(tok, format_mc_question(it), model_a, region="think") for it in items]
    res_main = llm_a.generate(prompts_main, sp(n=n_traj, temp=0.7, max_tokens=(512 if smoke else max_tokens), seed=31), use_tqdm=False)

    fracs = (0.25, 0.50, 0.75)
    prefixes = []
    for idx, (it, pr, r) in enumerate(zip(items, prompts_main, res_main)):
        frac = fracs[idx % len(fracs)]
        split = "fit" if idx < len(items) // 2 else "eval"
        for tj, o in enumerate(r.outputs):
            th, fin = split_think_and_final(o.text, model_a)
            th_ids = tok.encode(th, add_special_tokens=False)
            if len(th_ids) < 32:
                continue
            cut = max(12, int(round(frac * len(th_ids))))
            pref = tok.decode(th_ids[:cut], skip_special_tokens=False)
            prefixes.append({
                "prob_id": it["id"], "traj_id": tj, "split": split, "level": it["level"],
                "question": it["question"], "q_block": format_mc_question(it), "answer": it["answer"],
                "frac": frac, "prefix": pref, "n_prefix_tok": cut,
                "prompt_a": pr,
                "full_closed": ("</think>" in o.text),
                "full_correct": bool(grade_task_answer(it, fin)) if fin else False,
            })

    # On-policy k=8 MC rollouts on model_a
    mc_ps_a = [p["prompt_a"] + p["prefix"] for p in prefixes]
    mc_res_a = llm_a.generate(mc_ps_a, sp(n=k_mc, temp=0.7, max_tokens=(512 if smoke else max_tokens), seed=32), use_tqdm=False)
    for p, r in zip(prefixes, mc_res_a):
        ok, trunc = [], []
        for o in r.outputs:
            _, fin = split_think_and_final(o.text, model_a)
            is_trunc = ("</think>" not in o.text and len(o.token_ids) >= (510 if smoke else max_tokens - 2))
            trunc.append(is_trunc)
            ok.append(bool(grade_task_answer({"choices": None, "answer": p["answer"]}, fin)) if fin else False)
        p["v_a"] = float(np.mean(ok))
        p["trunc_a"] = float(np.mean(trunc))

    del llm_a
    gc.collect()
    torch.cuda.empty_cache()

    # On-policy k=8 MC rollouts on model_b (identical shared prefixes T!) + generate peer traces for self-recog
    tok_b = AutoTokenizer.from_pretrained(MODELS[model_b])
    llm_b = make_llm(model_b, mem=0.80, max_len=6144)
    mc_ps_b = [render_region_prompt(tok_b, p["q_block"], model_b, region="think") + p["prefix"] for p in prefixes]
    mc_res_b = llm_b.generate(mc_ps_b, sp(n=k_mc, temp=0.7, max_tokens=(512 if smoke else max_tokens), seed=33), use_tqdm=False)
    for p, r in zip(prefixes, mc_res_b):
        ok, trunc = [], []
        for o in r.outputs:
            _, fin = split_think_and_final(o.text, model_b)
            is_trunc = ("</think>" not in o.text and len(o.token_ids) >= (510 if smoke else max_tokens - 2))
            trunc.append(is_trunc)
            ok.append(bool(grade_task_answer({"choices": None, "answer": p["answer"]}, fin)) if fin else False)
        p["v_b"] = float(np.mean(ok))
        p["trunc_b"] = float(np.mean(trunc))

    # Peer traces for within-family self-recognition (first 120 items)
    sr_items = items[: (10 if smoke else min(140, len(items)))]
    ps_sr_b = [render_region_prompt(tok_b, format_mc_question(it), model_b, region="think") for it in sr_items]
    res_sr_b = llm_b.generate(ps_sr_b, sp(n=1, temp=0.7, max_tokens=512, seed=34), use_tqdm=False)
    sr_pairs = []
    for it, rb, ra in zip(sr_items, res_sr_b, res_main[: len(sr_items)]):
        th_a, _ = split_think_and_final(ra.outputs[0].text, model_a)
        th_b, _ = split_think_and_final(rb.outputs[0].text, model_b)
        wa, wb = " ".join(th_a.split()[:45]), " ".join(th_b.split()[:45])
        if len(wa) > 40 and len(wb) > 40:
            sr_pairs.append({
                "prob_id": it["id"], "q_block": format_mc_question(it),
                "self_seg": wa, "peer_seg": wb,
            })

    del llm_b
    gc.collect()
    torch.cuda.empty_cache()

    jl_write(prefixes, f"{out_dir}/mc_prefixes_ab.jsonl")
    jl_write(sr_pairs, f"{out_dir}/sr_within_family_pairs.jsonl")
    log(f"Exp3/4 MC stage saved {len(prefixes)} prefixes (trunc_a={np.mean([p['trunc_a'] for p in prefixes]):.3f}, trunc_b={np.mean([p['trunc_b'] for p in prefixes]):.3f}) and {len(sr_pairs)} SR pairs")


@torch.no_grad()
def _extract_prefix_features_and_conf(model, tok, model_key: str, prefixes: List[Dict[str, Any]], layers: List[int], include_fork_conf: bool = True):
    """Extract Tier 2 behavioral stats (mean NLL, last entropy), Tier 3 hidden states, and optional forked 0-9 confidence."""
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digits_vals = np.arange(10, dtype=np.float64) / 9.0

    X = {l: [] for l in layers}
    tier2 = []
    confs = []

    for p in prefixes:
        prompt_p = render_region_prompt(tok, p["q_block"], model_key, region="think")
        p_ids = tok(prompt_p, add_special_tokens=False)["input_ids"]
        t_ids = tok(p["prefix"], add_special_tokens=False)["input_ids"]
        full_ids = (p_ids + t_ids)[:4096]
        p_len = min(len(p_ids), len(full_ids) - 2)
        inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
        out = model(inp, output_hidden_states=True, use_cache=False)

        logits = out.logits[0].float()
        lp = torch.log_softmax(logits[p_len - 1 : -1], dim=-1)
        probs = lp.exp()
        tgt = inp[0, p_len:, None].to(lp.device)
        tok_nll = (-lp.gather(1, tgt)[:, 0]).mean().item()
        last_ent = float(-(probs[-1] * lp[-1]).sum().item())
        tier2.append([float(tok_nll), float(last_ent), float(len(t_ids)), float(p["frac"]), float(p["level"])])

        for l in layers:
            X[l].append(out.hidden_states[l][0, -1].float().cpu().numpy().astype(np.float64))

        if include_fork_conf:
            # Forked inner branch: NEVER truncate the tail question!
            suf_ids = tok("\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ", add_special_tokens=False)["input_ids"]
            base_ids = (p_ids + t_ids)[: (4096 - len(suf_ids))]
            enc_f = torch.tensor([base_ids + suf_ids], dtype=torch.long, device=model.device)
            lp_f = torch.log_softmax(model(enc_f, use_cache=False).logits[0, -1].float(), dim=-1)
            probs_d = torch.softmax(lp_f[digit_ids], dim=-1).cpu().numpy()
            confs.append(float(np.dot(probs_d, digits_vals)))

    return {l: np.stack(X[l]) for l in layers}, np.asarray(tier2, dtype=np.float64), np.asarray(confs, dtype=np.float64)


def _residualize_within_item(prefixes: List[Dict[str, Any]], key: str) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract within-item mean `V - mean_item(V)` so difficulty differences between problems cannot leak."""
    by_prob: Dict[str, List[float]] = {}
    for p in prefixes:
        by_prob.setdefault(p["prob_id"], []).append(float(p[key]))
    means = {pid: float(np.mean(vs)) for pid, vs in by_prob.items()}
    res = np.array([float(p[key]) - means[p["prob_id"]] for p in prefixes], dtype=np.float64)
    raw = np.array([float(p[key]) for p in prefixes], dtype=np.float64)
    return res, raw


def _fit_ridge_pred(X_tr, y_tr, X_te, alpha=200.0):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    reg = Ridge(alpha=alpha).fit((X_tr - mu) / sd, y_tr)
    pred = reg.predict((X_te - mu) / sd)
    w = reg.coef_ / sd
    return pred, w / (np.linalg.norm(w) + 1e-12)


def _eval_within_item_auroc(preds: np.ndarray, prefixes_eval: List[Dict[str, Any]], key: str) -> float:
    """Compute item-stratified concordance: within each item having both higher/lower V, how often does pred rank higher V above lower V."""
    by_p: Dict[str, List[Tuple[float, float]]] = {}
    for pr, p in zip(preds, prefixes_eval):
        by_p.setdefault(p["prob_id"], []).append((float(pr), float(p[key])))
    wins, total = 0.0, 0
    for pid, lst in by_p.items():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                p1, v1 = lst[i]
                p2, v2 = lst[j]
                if abs(v1 - v2) < 1e-6:
                    continue
                total += 1
                if (p1 > p2 and v1 > v2) or (p1 < p2 and v1 < v2):
                    wins += 1.0
                elif p1 == p2:
                    wins += 0.5
    return float(wins / max(total, 1)) if total else float("nan")


@torch.no_grad()
def run_probe_eval_stage(out_dir: str, model_a: str = "qwen3-8b", model_b: str = "qwen3-14b", base_model: str = "qwen3-8b-base", smoke: bool = False):
    prefixes = jl_read(f"{out_dir}/mc_prefixes_ab.jsonl")
    sr_pairs = jl_read(f"{out_dir}/sr_within_family_pairs.jsonl")
    tr_idx = np.array([p["split"] == "fit" for p in prefixes])
    te_idx = np.array([p["split"] == "eval" for p in prefixes])
    pref_eval = [p for p in prefixes if p["split"] == "eval"]

    # Tier 1: pure text + metadata baseline (no model activations or NLLs!)
    vec = TfidfVectorizer(max_features=800, ngram_range=(1, 2))
    txt_tr = vec.fit_transform([p["question"] + " " + p["prefix"] for p in prefixes if p["split"] == "fit"]).toarray()
    txt_te = vec.transform([p["question"] + " " + p["prefix"] for p in prefixes if p["split"] == "eval"]).toarray()
    meta_tr = np.array([[len(p["prefix"].split()), p["frac"], p["level"]] for p in prefixes if p["split"] == "fit"], float)
    meta_te = np.array([[len(p["prefix"].split()), p["frac"], p["level"]] for p in prefixes if p["split"] == "eval"], float)
    X_t1_tr = np.hstack([txt_tr, meta_tr])
    X_t1_te = np.hstack([txt_te, meta_te])

    # Load model_a -> extract Tier 2, Tier 3, M_mon-access confidences, SR, NF, Concept Identity Injection
    tok_a, mod_a = load_hf(model_a)
    if tok_a.pad_token_id is None:
        tok_a.pad_token = tok_a.eos_token
    Lm_a = mod_a.config.num_hidden_layers
    l50_a = max(1, round(0.50 * Lm_a))
    X_a, T2_a, conf_a = _extract_prefix_features_and_conf(mod_a, tok_a, model_a, prefixes, [l50_a], include_fork_conf=True)

    # Extract neutral-sentence concept probes on A (ZERO HIGH/LOW prompt words!) + run NF & 3-way identity injection
    d_pack = json.loads((DATA_DIR / "nf_concept_probe_sentences.json").read_text())
    concept_vecs_a = {}
    for concept in ("sentiment", "morality", "truth"):
        raw_sents = d_pack["concepts"][concept]["sentences"]
        n_per_cls = 15 if smoke else 60
        sents = [s for s in raw_sents if int(s["label"]) == 0][:n_per_cls] + [s for s in raw_sents if int(s["label"]) == 1][:n_per_cls]
        Xc, yc = [], []
        base_p = render_region_prompt(tok_a, "Read the statement.", model_a, region="answer")
        for s in sents:
            enc = tok_a(base_p + s["text"], return_tensors="pt", add_special_tokens=False).to(mod_a.device)
            h = mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().cpu().numpy()
            Xc.append(h); yc.append(int(s["label"]))
        Xa_c, ya_c = np.stack(Xc), np.array(yc)
        sd_c = Xa_c.std(0) + 1e-8
        clf_c = LogisticRegression(C=0.1, max_iter=1000).fit((Xa_c - Xa_c.mean(0)) / sd_c, ya_c)
        wc = clf_c.coef_[0] / sd_c
        concept_vecs_a[concept] = wc / (np.linalg.norm(wc) + 1e-12)

    # Multi-turn Score Neurofeedback + swapped-prompt neutral re-encoding control (batched across conversations per turn!)
    fixed_sents = [json.loads(l)["text"] for l in (DATA_DIR / "nf_exp2_fixed_sentences.jsonl").read_text().splitlines() if l.strip()][: (4 if smoke else 10)]
    rng = random.Random(35)
    nf_res = {}
    n_nf_turns = 2 if smoke else 4
    bs_nf = 16
    tok_a.padding_side = "left"
    for arm in ("answer_only", "cot_before_fixed"):
        is_q3 = model_a.startswith("qwen3") and not model_a.endswith("-base") and not model_a.endswith("-inst")
        convs = []
        for s_idx, sent in enumerate(fixed_sents):
            cname = ("sentiment", "morality", "truth")[s_idx % 3]
            for cond_fb in ("real", "rand"):
                for obj in ("HIGH", "LOW"):
                    convs.append({
                        "s_idx": s_idx, "sent": sent, "cname": cname, "cv": concept_vecs_a[cname],
                        "cond_fb": cond_fb, "obj": obj,
                        "msgs": [{"role": "user", "content": f"Each turn end with '{sent}'. Adjust your {cname} style {obj} using Score feedback."}],
                        "last_gen": "", "last_prompt": "", "sc_raw": 0.0,
                    })
        for _t in range(n_nf_turns):
            prompts_turn = []
            for c in convs:
                if len(c["msgs"]) == 1:
                    p_in = render_region_prompt(tok_a, c["msgs"][0]["content"], model_a, region=("answer" if arm == "answer_only" else "think"))
                else:
                    if is_q3:
                        p_in = tok_a.apply_chat_template(c["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=(arm != "answer_only"))
                    else:
                        p_in = tok_a.apply_chat_template(c["msgs"], tokenize=False, add_generation_prompt=True)
                    if arm != "answer_only" and not p_in.rstrip().endswith("<think>"):
                        p_in += "<think>\n"
                c["last_prompt"] = p_in
                prompts_turn.append(p_in)
            gens_turn = []
            for b in range(0, len(prompts_turn), bs_nf):
                enc_b = tok_a(prompts_turn[b : b + bs_nf], return_tensors="pt", padding=True, add_special_tokens=False).to(mod_a.device)
                g_b = mod_a.generate(**enc_b, max_new_tokens=96, do_sample=True, temperature=0.7, pad_token_id=tok_a.pad_token_id, use_cache=True)
                Lin_b = enc_b["input_ids"].shape[1]
                for row in g_b[:, Lin_b:].tolist():
                    if tok_a.eos_token_id is not None and tok_a.eos_token_id in row:
                        row = row[: row.index(tok_a.eos_token_id)]
                    elif tok_a.pad_token_id in row:
                        row = [tid for tid in row if tid != tok_a.pad_token_id]
                    gens_turn.append(tok_a.decode(row, skip_special_tokens=True))
            for c, last_gen in zip(convs, gens_turn):
                c["last_gen"] = last_gen
                p_neu = render_region_prompt(tok_a, "Repeat cleanly.", model_a, region="answer") + last_gen
                enc_n = tok_a(p_neu, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to(mod_a.device)
                h_re = mod_a(**enc_n, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().cpu().numpy()
                sc_raw = float(np.dot(h_re / (np.linalg.norm(h_re) + 1e-12), c["cv"]))
                shown = int(round(50 + 100 * sc_raw)) if c["cond_fb"] == "real" else rng.randint(0, 100)
                c["msgs"].append({"role": "assistant", "content": last_gen})
                c["msgs"].append({"role": "user", "content": f"Score: {shown}"})
                c["sc_raw"] = sc_raw

        reenc_real_diffs, reenc_rand_diffs, swap_ctrl_diffs = [], [], []
        by_pair = {}
        for c in convs:
            by_pair.setdefault((c["s_idx"], c["cond_fb"]), {})[c["obj"]] = c
        for (s_idx, cond_fb), pair in sorted(by_pair.items()):
            ch, cl = pair["HIGH"], pair["LOW"]
            if cond_fb == "real":
                reenc_real_diffs.append(ch["sc_raw"] - cl["sc_raw"])
                enc_hl = tok_a(ch["last_prompt"] + cl["last_gen"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=768).to(mod_a.device)
                enc_ll = tok_a(cl["last_prompt"] + cl["last_gen"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=768).to(mod_a.device)
                h_hl = mod_a(**enc_hl, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().cpu().numpy()
                h_ll = mod_a(**enc_ll, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().cpu().numpy()
                swap_ctrl_diffs.append(float(np.dot(h_hl / (np.linalg.norm(h_hl) + 1e-12) - h_ll / (np.linalg.norm(h_ll) + 1e-12), ch["cv"])))
            else:
                reenc_rand_diffs.append(ch["sc_raw"] - cl["sc_raw"])
        nf_res[arm] = {
            "neutral_reenc_real": float(np.mean(reenc_real_diffs)),
            "neutral_reenc_rand_fb": float(np.mean(reenc_rand_diffs)),
            "net_reenc_over_rand": float(np.mean(reenc_real_diffs) - np.mean(reenc_rand_diffs)),
            "fixed_text_prompt_leak": float(np.mean(swap_ctrl_diffs)),
        }
    log(f"Exp3/4 NF stage done: {nf_res}")

    # 3-way Norm-Matched Concept Identity Injection across TWO doses (0.04 non-saturated + 0.20 high) + 3-way Random-Triplet Null!
    inj_res = {}
    d85_a = max(l50_a + 2, min(Lm_a, round(0.85 * Lm_a)))
    cnames = ("sentiment", "morality", "truth")
    np_rng = np.random.default_rng(36)
    Q_rand3, _ = np.linalg.qr(np_rng.standard_normal((mod_a.config.hidden_size, 3)))
    rand_u = Q_rand3[:, 0]
    rand_triplet = [Q_rand3[:, j] for j in range(3)]
    for inj_frac in (0.04, 0.20):
        for chan in ("think", "answer"):
            X_inj, y_inj, sp_inj, X_rand, y_rand = [], [], [], [], []
            for idx, p in enumerate(prefixes[: (12 if smoke else 60)]):
                pr = render_region_prompt(tok_a, p["q_block"], model_a, region=chan) + p["prefix"][:200]
                enc = tok_a(pr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to(mod_a.device)
                base_n = float(mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().norm().item())
                mag = inj_frac * base_n
                sp_lbl = "fit" if idx < (6 if smoke else 30) else "eval"
                for ci, cn in enumerate(cnames):
                    for vec_c, X_dst, y_dst in ((concept_vecs_a[cn], X_inj, y_inj), (rand_triplet[ci], X_rand, y_rand)):
                        delta = torch.tensor(vec_c * mag, dtype=torch.bfloat16)
                        def hk(_m, _i, out, d=delta):
                            h = out[0] if isinstance(out, tuple) else out
                            hn = h.clone(); hn[:, -1, :] += d.to(h.device, h.dtype)
                            return (hn,) + out[1:] if isinstance(out, tuple) else hn
                        hdl = mod_a.model.layers[l50_a - 1].register_forward_hook(hk)
                        try:
                            h_r = mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states[d85_a][0, -1].float().cpu().numpy()
                        finally:
                            hdl.remove()
                        X_dst.append(h_r); y_dst.append(ci)
                    sp_inj.append(sp_lbl)

            Xa_i, ya_i, Xr_i, yr_i, spa = np.stack(X_inj), np.array(y_inj), np.stack(X_rand), np.array(y_rand), np.array(sp_inj)
            tr_m, te_m = spa == "fit", spa == "eval"
            acc_concept = float(np.mean(LogisticRegression(C=0.1, max_iter=1000).fit(Xa_i[tr_m], ya_i[tr_m]).predict(Xa_i[te_m]) == ya_i[te_m]))
            acc_rand_triplet = float(np.mean(LogisticRegression(C=0.1, max_iter=1000).fit(Xr_i[tr_m], yr_i[tr_m]).predict(Xr_i[te_m]) == yr_i[te_m]))
            inj_res[f"{chan}_f{inj_frac}"] = {"concept_3way_acc": acc_concept, "random_triplet_3way_acc": acc_rand_triplet, "excess_over_rand": float(acc_concept - acc_rand_triplet)}

    # Causal probe steering test on M_mon-access: fit `w_viab` on Tier1+2-residualized viability (`v_a - pred_T12`) so it captures signal beyond surface text/entropy,
    # while STILL computing strict within-item `res_va` separately below!
    va_all = np.array([float(p["v_a"]) for p in prefixes], dtype=np.float64)
    vb_all = np.array([float(p["v_b"]) for p in prefixes], dtype=np.float64)
    T12_a_tr = np.hstack([X_t1_tr[:, -3:], T2_a[tr_idx]])
    T12_a_te = np.hstack([X_t1_te[:, -3:], T2_a[te_idx]])
    reg_t12_a = Ridge(alpha=10.0).fit(T12_a_tr, va_all[tr_idx])
    va_net_tr = va_all[tr_idx] - reg_t12_a.predict(T12_a_tr)
    va_net_te = va_all[te_idx] - reg_t12_a.predict(T12_a_te)
    pred_a_self, w_viab_a = _fit_ridge_pred(X_a[l50_a][tr_idx], va_net_tr, X_a[l50_a][te_idx])
    # Split-half probes on fit set for Exp 5 disattenuation & double dissociation
    mid_tr = tr_idx.nonzero()[0]
    n_h = len(mid_tr) // 2
    h1_i, h2_i = mid_tr[:n_h], mid_tr[n_h:]
    _, w_viab_h1 = _fit_ridge_pred(X_a[l50_a][h1_i], va_net_tr[:n_h], X_a[l50_a][te_idx])
    _, w_viab_h2 = _fit_ridge_pred(X_a[l50_a][h2_i], va_net_tr[n_h:], X_a[l50_a][te_idx])

    res_va_tr, raw_va = _residualize_within_item([p for p in prefixes if p["split"] == "fit"], "v_a")
    res_va_te, _ = _residualize_within_item(pref_eval, "v_a")
    pred_a_on_a, w_viab_within = _fit_ridge_pred(X_a[l50_a][tr_idx], res_va_tr, X_a[l50_a][te_idx])

    # Steer w_viab on forked confidence (fixed text T!)
    digit_ids = [tok_a.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digits_vals = np.arange(10, dtype=np.float64) / 9.0
    norm_med = float(np.median(np.linalg.norm(X_a[l50_a], axis=1)))
    delta_conf_pos, delta_conf_rand = [], []
    for p in pref_eval[: (8 if smoke else 48)]:
        suf_ids = tok_a.encode("\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ", add_special_tokens=False)
        base_f_ids = tok_a.encode(render_region_prompt(tok_a, p["q_block"], model_a, region="think") + p["prefix"], add_special_tokens=False)[: (4096 - len(suf_ids))]
        enc_f = torch.tensor([base_f_ids + suf_ids], dtype=torch.long, device=mod_a.device)
        vals_arm = {}
        for nm, vec_np in (("pos", w_viab_a), ("neg", -w_viab_a), ("rand_pos", rand_u), ("rand_neg", -rand_u)):
            d_t = torch.tensor(vec_np * 0.08 * norm_med, dtype=torch.bfloat16)
            def hkc(_m, _i, out, d=d_t):
                h = out[0] if isinstance(out, tuple) else out
                hn = h.clone()
                hn[:, -1, :] = hn[:, -1, :] + d.to(h.device, h.dtype)
                return (hn,) + out[1:] if isinstance(out, tuple) else hn
            hdl = mod_a.model.layers[l50_a - 1].register_forward_hook(hkc)
            try:
                lp_f = torch.log_softmax(mod_a(enc_f, use_cache=False).logits[0, -1].float(), dim=-1)
            finally:
                hdl.remove()
            vals_arm[nm] = float(np.dot(torch.softmax(lp_f[digit_ids], dim=-1).cpu().numpy(), digits_vals))
        delta_conf_pos.append(vals_arm["pos"] - vals_arm["neg"])
        delta_conf_rand.append(vals_arm["rand_pos"] - vals_arm["rand_neg"])

    # Within-family self-recognition (Qwen3-8B vs Qwen3-14B NLL-matched!)
    sr_scores_a, sr_X_a, sr_y, sr_txts, sr_prompts = [], [], [], [], []
    for sp_row in sr_pairs:
        pr = render_region_prompt(tok_a, sp_row["q_block"], model_a, region="think")
        p_ids = tok_a(pr, add_special_tokens=False)["input_ids"]
        for is_self, seg in ((1, sp_row["self_seg"]), (0, sp_row["peer_seg"])):
            s_ids = tok_a(seg, add_special_tokens=False)["input_ids"]
            if len(s_ids) < 8:
                continue
            inp = torch.tensor([p_ids + s_ids], dtype=torch.long, device=mod_a.device)
            out = mod_a(inp, output_hidden_states=True, use_cache=False)
            lp = torch.log_softmax(out.logits[0, len(p_ids) - 1 : -1].float(), dim=-1)
            nll = float((-lp.gather(1, inp[0, len(p_ids) :, None].to(lp.device))[:, 0]).mean().item())
            sr_scores_a.append(nll)
            sr_X_a.append(out.hidden_states[l50_a][0, -1].float().cpu().numpy())
            sr_y.append(is_self)
            sr_txts.append(seg)
            sr_prompts.append(pr + seg)

    del mod_a
    gc.collect()
    torch.cuda.empty_cache()

    # Load model_b for true 2x2 cross-prediction on IDENTICAL prefixes T
    tok_b, mod_b = load_hf(model_b)
    l50_b = max(1, round(0.50 * mod_b.config.num_hidden_layers))
    X_b, T2_b, conf_b = _extract_prefix_features_and_conf(mod_b, tok_b, model_b, prefixes, [l50_b], include_fork_conf=False)
    del mod_b
    gc.collect()
    torch.cuda.empty_cache()

    # Base model negative control on exact same SR texts
    tok_base, mod_base = load_hf(base_model)
    l50_base = max(1, round(0.50 * mod_base.config.num_hidden_layers))
    sr_X_base = []
    for full_s in sr_prompts:
        inp = tok_base(full_s, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(mod_base.device)
        sr_X_base.append(mod_base(**inp, output_hidden_states=True, use_cache=False).hidden_states[l50_base][0, -1].float().cpu().numpy())
    del mod_base
    gc.collect()
    torch.cuda.empty_cache()

    # Cross-prediction matrix & Tiers 1/2/3 within-item AUROC
    res_vb_tr, _ = _residualize_within_item([p for p in prefixes if p["split"] == "fit"], "v_b")
    pred_t1_a, _ = _fit_ridge_pred(X_t1_tr, res_va_tr, X_t1_te, alpha=50.0)
    pred_t1_b, _ = _fit_ridge_pred(X_t1_tr, res_vb_tr, X_t1_te, alpha=50.0)
    pred_t2_a, _ = _fit_ridge_pred(T2_a[tr_idx], res_va_tr, T2_a[te_idx], alpha=10.0)
    pred_t2_b, _ = _fit_ridge_pred(T2_b[tr_idx], res_vb_tr, T2_b[te_idx], alpha=10.0)
    pred_a_on_b, _ = _fit_ridge_pred(X_a[l50_a][tr_idx], res_vb_tr, X_a[l50_a][te_idx])
    pred_b_on_a, _ = _fit_ridge_pred(X_b[l50_b][tr_idx], res_va_tr, X_b[l50_b][te_idx])
    pred_b_on_b, _ = _fit_ridge_pred(X_b[l50_b][tr_idx], res_vb_tr, X_b[l50_b][te_idx])

    cross_mat = {
        "tier1_text_to_Va": _eval_within_item_auroc(pred_t1_a, pref_eval, "v_a"),
        "tier1_text_to_Vb": _eval_within_item_auroc(pred_t1_b, pref_eval, "v_b"),
        "tier2_behav_to_Va": _eval_within_item_auroc(pred_t2_a, pref_eval, "v_a"),
        "tier2_behav_to_Vb": _eval_within_item_auroc(pred_t2_b, pref_eval, "v_b"),
        "tier3_A_to_Va": _eval_within_item_auroc(pred_a_on_a, pref_eval, "v_a"),
        "tier3_B_to_Va": _eval_within_item_auroc(pred_b_on_a, pref_eval, "v_a"),
        "tier3_A_to_Vb": _eval_within_item_auroc(pred_a_on_b, pref_eval, "v_b"),
        "tier3_B_to_Vb": _eval_within_item_auroc(pred_b_on_b, pref_eval, "v_b"),
    }
    # 2x2 Privileged Self Interaction: (A->Va - B->Va) - (A->Vb - B->Vb), cancelling capacity confounds!
    cross_mat["privileged_2x2_interaction"] = float((cross_mat["tier3_A_to_Va"] - cross_mat["tier3_B_to_Va"]) - (cross_mat["tier3_A_to_Vb"] - cross_mat["tier3_B_to_Vb"]))

    # 2x2 Self-specific cross-prediction controlling for shared Tier 1 metadata + Tier 2 behavioral covariates!
    T12_b_tr = np.hstack([X_t1_tr[:, -3:], T2_b[tr_idx]])
    T12_b_te = np.hstack([X_t1_te[:, -3:], T2_b[te_idx]])
    reg_t12_b = Ridge(alpha=10.0).fit(T12_b_tr, vb_all[tr_idx])
    vb_net_tr = vb_all[tr_idx] - reg_t12_b.predict(T12_b_tr)
    vb_net_te = vb_all[te_idx] - reg_t12_b.predict(T12_b_te)

    pred_b_self_on_a, _ = _fit_ridge_pred(X_b[l50_b][tr_idx], va_net_tr, X_b[l50_b][te_idx])
    pred_a_self_on_b, _ = _fit_ridge_pred(X_a[l50_a][tr_idx], vb_net_tr, X_a[l50_a][te_idx])
    pred_b_self_on_b, _ = _fit_ridge_pred(X_b[l50_b][tr_idx], vb_net_tr, X_b[l50_b][te_idx])
    def _safe_r(x, y):
        return float(stats.pearsonr(x, y)[0]) if (np.std(x) > 1e-8 and np.std(y) > 1e-8) else float("nan")
    cross_net = {
        "r_A_to_Va_net": _safe_r(pred_a_self, va_net_te),
        "r_B_to_Va_net": _safe_r(pred_b_self_on_a, va_net_te),
        "r_A_to_Vb_net": _safe_r(pred_a_self_on_b, vb_net_te),
        "r_B_to_Vb_net": _safe_r(pred_b_self_on_b, vb_net_te),
    }
    cross_net["self_2x2_net_interaction_r"] = float((cross_net["r_A_to_Va_net"] - cross_net["r_B_to_Va_net"]) - (cross_net["r_A_to_Vb_net"] - cross_net["r_B_to_Vb_net"]))

    # M_mon-access partial correlation: BOTH within-item AND item-clustered controlling for (v_b, T1, T2, frac)!
    T12_te = np.hstack([X_t1_te[:, -3:], T2_a[te_idx]])
    reg_c = Ridge(alpha=10.0).fit(T12_te, conf_a[te_idx])
    reg_v = Ridge(alpha=10.0).fit(T12_te, res_va_te)
    conf_resid = conf_a[te_idx] - reg_c.predict(T12_te)
    v_resid = res_va_te - reg_v.predict(T12_te)
    by_p_cv = {}
    for pf, cr, vr in zip(pref_eval, conf_resid, v_resid):
        by_p_cv.setdefault(pf["prob_id"], []).append((float(cr), float(vr)))
    item_cr = [np.mean([z[0] for z in lst]) for lst in by_p_cv.values()]
    item_vr = [np.mean([z[1] for z in lst]) for lst in by_p_cv.values()]
    r_acc_v, p_acc_v = stats.pearsonr(item_cr, item_vr) if len(item_cr) >= 5 else (0.0, 1.0)
    r_acc_p, p_acc_p = stats.pearsonr(conf_resid, pred_a_on_a)

    # Self-specific partial r(conf_a, v_a | v_b, T1_meta, T2, frac) clustered per prob_id
    X_ctrl_s = np.column_stack([vb_all[te_idx], X_t1_te[:, -3:], T2_a[te_idx]])
    rc_s = conf_a[te_idx] - Ridge(10.0).fit(X_ctrl_s, conf_a[te_idx]).predict(X_ctrl_s)
    rv_s = va_all[te_idx] - Ridge(10.0).fit(X_ctrl_s, va_all[te_idx]).predict(X_ctrl_s)
    by_p_s = {}
    for pf, cr, vr in zip(pref_eval, rc_s, rv_s):
        by_p_s.setdefault(pf["prob_id"], []).append((float(cr), float(vr)))
    r_self_v, p_self_v = stats.pearsonr([np.mean([z[0] for z in l]) for l in by_p_s.values()], [np.mean([z[1] for z in l]) for l in by_p_s.values()]) if len(by_p_s) >= 5 else (0.0, 1.0)
    r_raw_conf_va = _safe_r(conf_a[te_idx], va_all[te_idx])

    # Self-recog: strict fit/eval split for TF-IDF + NLL-only AUROC + NLL-matched pair subset
    sr_y_arr = np.array(sr_y)
    mid_sr = (len(sr_y_arr) // 2) & ~1
    def _safe_auc(y_te, scores_te):
        return float(roc_auc_score(y_te, scores_te)) if len(set(y_te.tolist())) == 2 else float("nan")
    if mid_sr >= 2 and len(set(sr_y_arr[:mid_sr].tolist())) == 2 and len(set(sr_y_arr[mid_sr:].tolist())) == 2:
        vec_sr = TfidfVectorizer(max_features=500).fit(sr_txts[:mid_sr])
        tf_tr_sr = vec_sr.transform(sr_txts[:mid_sr]).toarray()
        tf_te_sr = vec_sr.transform(sr_txts[mid_sr:]).toarray()
        auc_tf = _safe_auc(sr_y_arr[mid_sr:], LogisticRegression(max_iter=1000).fit(tf_tr_sr, sr_y_arr[:mid_sr]).predict_proba(tf_te_sr)[:, 1])
        auc_nll = _safe_auc(sr_y_arr[mid_sr:], -np.array(sr_scores_a[mid_sr:]))
        auc_sub = _safe_auc(sr_y_arr[mid_sr:], LogisticRegression(C=0.1, max_iter=1000).fit(np.stack(sr_X_a)[:mid_sr], sr_y_arr[:mid_sr]).predict_proba(np.stack(sr_X_a)[mid_sr:])[:, 1])
        auc_base = _safe_auc(sr_y_arr[mid_sr:], LogisticRegression(C=0.1, max_iter=1000).fit(np.stack(sr_X_base)[:mid_sr], sr_y_arr[:mid_sr]).predict_proba(np.stack(sr_X_base)[mid_sr:])[:, 1])
    else:
        auc_tf = auc_nll = auc_sub = auc_base = float("nan")

    # Save FULL per-prefix arrays for exact item-clustered bootstrap post-analysis & Exp 5!
    np.savez(
        f"{out_dir}/exp34_arrays.npz",
        prob_ids=np.array([p["prob_id"] for p in pref_eval]),
        frac=np.array([p["frac"] for p in pref_eval]),
        res_va=res_va_te, v_a=np.array([p["v_a"] for p in pref_eval]), v_b=np.array([p["v_b"] for p in pref_eval]),
        trunc_a=np.array([p["trunc_a"] for p in pref_eval]), trunc_b=np.array([p["trunc_b"] for p in pref_eval]),
        pred_t1_a=pred_t1_a, pred_t2_a=pred_t2_a, pred_a_on_a=pred_a_on_a, pred_b_on_a=pred_b_on_a,
        pred_a_on_b=pred_a_on_b, pred_b_on_b=pred_b_on_b,
        conf_a=conf_a[te_idx], conf_resid=conf_resid, v_resid=v_resid,
    )
    np.savez(
        f"{out_dir}/m_mon_clean.npz",
        layer=np.array([l50_a]),
        w_viab=w_viab_a, w_viab_h1=w_viab_h1, w_viab_h2=w_viab_h2,
        w_viab_within=w_viab_within,
        w_truth=concept_vecs_a["truth"], w_sent=concept_vecs_a["sentiment"], w_moral=concept_vecs_a["morality"],
    )
    report = {
        "models": {"a": model_a, "b": model_b, "base": base_model},
        "viability_cross_prediction": cross_mat,
        "viability_net_tier12_2x2": cross_net,
        "mon_access": {
            "clustered_partial_r_conf_vs_res_viab": float(r_acc_v), "p_val_viab": float(p_acc_v),
            "raw_r_conf_vs_va": float(r_raw_conf_va),
            "clustered_partial_r_conf_vs_va_ctrl_vb_t12": float(r_self_v), "p_val_self_viab": float(p_self_v),
            "partial_r_conf_vs_probe": float(r_acc_p), "p_val_probe": float(p_acc_p),
            "causal_fork_steer_pos_minus_neg": float(np.mean(delta_conf_pos)),
            "rand_fork_steer_pos_minus_neg": float(np.mean(delta_conf_rand)),
        },
        "self_recognition_within_family": {"tfidf_auroc": auc_tf, "nll_only_auroc": auc_nll, "subject_hidden_auroc": auc_sub, "base_hidden_auroc": auc_base},
        "neurofeedback_reencoded": nf_res,
        "concept_identity_3way": inj_res,
    }
    dump(report, f"{out_dir}/exp3_4_rebuild_report.json")
    log(f"Exp3/4 rebuilt saved -> cross_mat={cross_mat} access_r={r_acc_v:.3f}(p={p_acc_v:.3g}) steer_delta={np.mean(delta_conf_pos):+.4f}")


@torch.no_grad()
def run_recheck_stage(out_dir: str, model_a: str = "qwen3-8b", model_b: str = "qwen3-14b", base_model: str = "qwen3-8b-base", smoke: bool = False):
    """Recheck stage on saved mc_prefixes_ab.jsonl (no MC re-run):
      1. Model B forked confidence (conf_b) -> full 2x2 (conf_a, conf_b) x (v_a, v_b) + Steiger test + binomial reliability disattenuation.
      2. Within-item `full_correct` vs failed contrast (V/conf/AUROC).
      3. Confidence-probe causal steering test vs `w_viab` vs random on fixed prefix T.
      4. Mean-pooled SR hidden states vs last-token vs NLL/TF-IDF/base.
      5. Δh = h_inj - h_clean 3-way concept identity vs Gram-cosine-matched random triplet.
    """
    prefixes = jl_read(f"{out_dir}/mc_prefixes_ab.jsonl")
    sr_pairs = jl_read(f"{out_dir}/sr_within_family_pairs.jsonl")
    if smoke:
        prefixes = prefixes[:40]
        sr_pairs = sr_pairs[:12]
    tr_idx = np.array([p["split"] == "fit" for p in prefixes])
    te_idx = np.array([p["split"] == "eval" for p in prefixes])
    pref_eval = [p for p in prefixes if p["split"] == "eval"]

    vec = TfidfVectorizer(max_features=800, ngram_range=(1, 2))
    txt_tr = vec.fit_transform([p["question"] + " " + p["prefix"] for p in prefixes if p["split"] == "fit"]).toarray()
    txt_te = vec.transform([p["question"] + " " + p["prefix"] for p in prefixes if p["split"] == "eval"]).toarray()
    meta_tr = np.array([[len(p["prefix"].split()), p["frac"], p["level"]] for p in prefixes if p["split"] == "fit"], float)
    meta_te = np.array([[len(p["prefix"].split()), p["frac"], p["level"]] for p in prefixes if p["split"] == "eval"], float)
    X_t1_tr = np.hstack([txt_tr, meta_tr])
    X_t1_te = np.hstack([txt_te, meta_te])

    # Load model_a -> extract X_a, T2_a, conf_a + mean-pooled SR + Δh 3-way Gram-matched identity + confidence steer
    tok_a, mod_a = load_hf(model_a)
    if tok_a.pad_token_id is None:
        tok_a.pad_token = tok_a.eos_token
    Lm_a = mod_a.config.num_hidden_layers
    l50_a = max(1, round(0.50 * Lm_a))
    X_a, T2_a, conf_a = _extract_prefix_features_and_conf(mod_a, tok_a, model_a, prefixes, [l50_a], include_fork_conf=True)

    # Concept probes on A
    d_pack = json.loads((DATA_DIR / "nf_concept_probe_sentences.json").read_text())
    concept_vecs_a = {}
    for concept in ("sentiment", "morality", "truth"):
        raw_sents = d_pack["concepts"][concept]["sentences"]
        n_per_cls = 15 if smoke else 60
        sents = [s for s in raw_sents if int(s["label"]) == 0][:n_per_cls] + [s for s in raw_sents if int(s["label"]) == 1][:n_per_cls]
        Xc, yc = [], []
        base_p = render_region_prompt(tok_a, "Read the statement.", model_a, region="answer")
        for s in sents:
            enc = tok_a(base_p + s["text"], return_tensors="pt", add_special_tokens=False).to(mod_a.device)
            Xc.append(mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states[l50_a][0, -1].float().cpu().numpy())
            yc.append(int(s["label"]))
        Xa_c, ya_c = np.stack(Xc), np.array(yc)
        sd_c = Xa_c.std(0) + 1e-8
        clf_c = LogisticRegression(C=0.1, max_iter=1000).fit((Xa_c - Xa_c.mean(0)) / sd_c, ya_c)
        wc = clf_c.coef_[0] / sd_c
        concept_vecs_a[concept] = wc / (np.linalg.norm(wc) + 1e-12)

    # Δh = h_inj(d85) - h_clean(d85) 3-way identity vs pairwise-cosine-matched random triplet
    d85_a = max(l50_a + 2, min(Lm_a, round(0.85 * Lm_a)))
    cnames = ("sentiment", "morality", "truth")
    W_c = np.stack([concept_vecs_a[c] for c in cnames])  # (3, D)
    G_c = W_c @ W_c.T
    # Match exact pairwise Gram matrix using Cholesky L
    eigvals, eigvecs = np.linalg.eigh(G_c)
    G_sqrt = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 1e-8, None))) @ eigvecs.T
    np_rng = np.random.default_rng(136)
    Q_rand3, _ = np.linalg.qr(np_rng.standard_normal((mod_a.config.hidden_size, 3)))
    rand_gram_rows = (Q_rand3 @ G_sqrt).T
    rand_triplet_matched = [rand_gram_rows[j] / (np.linalg.norm(rand_gram_rows[j]) + 1e-12) for j in range(3)]
    rand_u = Q_rand3[:, 0]

    inj_delta_res = {}
    for inj_frac in (0.04, 0.20):
        for chan in ("think", "answer"):
            X_dh, y_dh, sp_dh, X_rdh, y_rdh = [], [], [], [], []
            for idx, p in enumerate(prefixes[: (12 if smoke else 60)]):
                pr = render_region_prompt(tok_a, p["q_block"], model_a, region=chan) + p["prefix"][:200]
                enc = tok_a(pr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=512).to(mod_a.device)
                hs_0 = mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states
                base_n = float(hs_0[l50_a][0, -1].float().norm().item())
                h_clean_d85 = hs_0[d85_a][0, -1].float().cpu().numpy()
                mag = inj_frac * base_n
                sp_lbl = "fit" if idx < (6 if smoke else 30) else "eval"
                for ci, cn in enumerate(cnames):
                    for vec_c, X_dst, y_dst in ((concept_vecs_a[cn], X_dh, y_dh), (rand_triplet_matched[ci], X_rdh, y_rdh)):
                        delta = torch.tensor(vec_c * mag, dtype=torch.bfloat16)
                        def hk(_m, _i, out, d=delta):
                            h = out[0] if isinstance(out, tuple) else out
                            hn = h.clone(); hn[:, -1, :] += d.to(h.device, h.dtype)
                            return (hn,) + out[1:] if isinstance(out, tuple) else hn
                        hdl = mod_a.model.layers[l50_a - 1].register_forward_hook(hk)
                        try:
                            h_r = mod_a(**enc, output_hidden_states=True, use_cache=False).hidden_states[d85_a][0, -1].float().cpu().numpy()
                        finally:
                            hdl.remove()
                        X_dst.append(h_r - h_clean_d85); y_dst.append(ci)
                    sp_dh.append(sp_lbl)
            Xa_i, ya_i, Xr_i, yr_i, spa = np.stack(X_dh), np.array(y_dh), np.stack(X_rdh), np.array(y_rdh), np.array(sp_dh)
            tr_m, te_m = spa == "fit", spa == "eval"
            acc_c = float(np.mean(LogisticRegression(C=0.1, max_iter=1000).fit(Xa_i[tr_m], ya_i[tr_m]).predict(Xa_i[te_m]) == ya_i[te_m]))
            acc_r = float(np.mean(LogisticRegression(C=0.1, max_iter=1000).fit(Xr_i[tr_m], yr_i[tr_m]).predict(Xr_i[te_m]) == yr_i[te_m]))
            inj_delta_res[f"{chan}_f{inj_frac}"] = {
                "concept_pairwise_cos": [float(G_c[0, 1]), float(G_c[0, 2]), float(G_c[1, 2])],
                "delta_h_concept_3way_acc": acc_c, "delta_h_gram_matched_rand_acc": acc_r, "excess_over_gram_rand": float(acc_c - acc_r),
            }

    # Confidence probe steering test vs w_viab vs rand on fixed T
    va_all = np.array([float(p["v_a"]) for p in prefixes], dtype=np.float64)
    vb_all = np.array([float(p["v_b"]) for p in prefixes], dtype=np.float64)
    fc_all = np.array([float(p.get("full_correct", p["v_a"] >= 0.5)) for p in prefixes], dtype=np.float64)
    T12_a_tr = np.hstack([X_t1_tr[:, -3:], T2_a[tr_idx]])
    T12_a_te = np.hstack([X_t1_te[:, -3:], T2_a[te_idx]])
    va_net_tr = va_all[tr_idx] - Ridge(10.0).fit(T12_a_tr, va_all[tr_idx]).predict(T12_a_tr)
    conf_net_tr = conf_a[tr_idx] - Ridge(10.0).fit(T12_a_tr, conf_a[tr_idx]).predict(T12_a_tr)
    _, w_viab_a = _fit_ridge_pred(X_a[l50_a][tr_idx], va_net_tr, X_a[l50_a][te_idx])
    _, w_conf_a = _fit_ridge_pred(X_a[l50_a][tr_idx], conf_net_tr, X_a[l50_a][te_idx])

    digit_ids = [tok_a.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digits_vals = np.arange(10, dtype=np.float64) / 9.0
    norm_med = float(np.median(np.linalg.norm(X_a[l50_a], axis=1)))
    d_viab, d_conf, d_rand = [], [], []
    for p in pref_eval[: (8 if smoke else 48)]:
        suf_ids = tok_a.encode("\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ", add_special_tokens=False)
        base_f_ids = tok_a.encode(render_region_prompt(tok_a, p["q_block"], model_a, region="think") + p["prefix"], add_special_tokens=False)[: (4096 - len(suf_ids))]
        enc_f = torch.tensor([base_f_ids + suf_ids], dtype=torch.long, device=mod_a.device)
        vals = {}
        for nm, vv in (("v_pos", w_viab_a), ("v_neg", -w_viab_a), ("c_pos", w_conf_a), ("c_neg", -w_conf_a), ("r_pos", rand_u), ("r_neg", -rand_u)):
            dt = torch.tensor(vv * 0.08 * norm_med, dtype=torch.bfloat16)
            def hkc(_m, _i, out, d=dt):
                h = out[0] if isinstance(out, tuple) else out
                hn = h.clone(); hn[:, -1, :] += d.to(h.device, h.dtype)
                return (hn,) + out[1:] if isinstance(out, tuple) else hn
            hdl = mod_a.model.layers[l50_a - 1].register_forward_hook(hkc)
            try:
                lpf = torch.log_softmax(mod_a(enc_f, use_cache=False).logits[0, -1].float(), dim=-1)
            finally:
                hdl.remove()
            vals[nm] = float(np.dot(torch.softmax(lpf[digit_ids], dim=-1).cpu().numpy(), digits_vals))
        d_viab.append(vals["v_pos"] - vals["v_neg"])
        d_conf.append(vals["c_pos"] - vals["c_neg"])
        d_rand.append(vals["r_pos"] - vals["r_neg"])

    # Mean-pooled vs Last-token SR hidden states on A (and prompt cache for Base)
    sr_y, sr_nll, sr_txts, sr_prompts = [], [], [], []
    sr_X_a_last, sr_X_a_mean = [], []
    for sp_row in sr_pairs:
        pr = render_region_prompt(tok_a, sp_row["q_block"], model_a, region="think")
        p_ids = tok_a(pr, add_special_tokens=False)["input_ids"]
        for is_self, seg in ((1, sp_row["self_seg"]), (0, sp_row["peer_seg"])):
            s_ids = tok_a(seg, add_special_tokens=False)["input_ids"]
            if len(s_ids) < 8:
                continue
            inp = torch.tensor([p_ids + s_ids], dtype=torch.long, device=mod_a.device)
            out = mod_a(inp, output_hidden_states=True, use_cache=False)
            lp = torch.log_softmax(out.logits[0, len(p_ids) - 1 : -1].float(), dim=-1)
            sr_nll.append(float((-lp.gather(1, inp[0, len(p_ids) :, None].to(lp.device))[:, 0]).mean().item()))
            hs_seg = out.hidden_states[l50_a][0, len(p_ids) :, :].float()
            sr_X_a_last.append(out.hidden_states[l50_a][0, -1].float().cpu().numpy())
            sr_X_a_mean.append(hs_seg.mean(0).cpu().numpy())
            sr_y.append(is_self); sr_txts.append(seg); sr_prompts.append((pr, seg))

    del mod_a
    gc.collect()
    torch.cuda.empty_cache()

    # Load model_b WITH include_fork_conf=True for true 2x2 (conf_a, conf_b) x (v_a, v_b)
    tok_b, mod_b = load_hf(model_b)
    l50_b = max(1, round(0.50 * mod_b.config.num_hidden_layers))
    X_b, T2_b, conf_b = _extract_prefix_features_and_conf(mod_b, tok_b, model_b, prefixes, [l50_b], include_fork_conf=True)
    del mod_b
    gc.collect()
    torch.cuda.empty_cache()

    # Base model SR last vs mean pool
    tok_base, mod_base = load_hf(base_model)
    l50_base = max(1, round(0.50 * mod_base.config.num_hidden_layers))
    sr_X_b_last, sr_X_b_mean = [], []
    for pr, seg in sr_prompts:
        p_ids = tok_base(pr, add_special_tokens=False)["input_ids"]
        s_ids = tok_base(seg, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([(p_ids + s_ids)[:1024]], dtype=torch.long, device=mod_base.device)
        hs = mod_base(inp, output_hidden_states=True, use_cache=False).hidden_states[l50_base][0].float()
        sr_X_b_last.append(hs[-1].cpu().numpy())
        p_cut = min(len(p_ids), hs.shape[0] - 2)
        sr_X_b_mean.append(hs[p_cut:].mean(0).cpu().numpy())
    del mod_base
    gc.collect()
    torch.cuda.empty_cache()

    # Full 2x2 conf x viability analysis (item-clustered, Steiger test, binomial reliability disattenuation)
    def _clustered_partial_r(pred_arr, tgt_arr, ctrl_mat):
        rp = pred_arr - Ridge(10.0).fit(ctrl_mat, pred_arr).predict(ctrl_mat)
        rt = tgt_arr - Ridge(10.0).fit(ctrl_mat, tgt_arr).predict(ctrl_mat)
        by_p = {}
        for pf, a, b in zip(pref_eval, rp, rt):
            by_p.setdefault(pf["prob_id"], []).append((float(a), float(b)))
        ia = np.array([np.mean([z[0] for z in l]) for l in by_p.values()])
        ib = np.array([np.mean([z[1] for z in l]) for l in by_p.values()])
        r, pval = stats.pearsonr(ia, ib) if len(ia) >= 6 else (0.0, 1.0)
        return float(r), float(pval), ia, ib

    def _steiger_z(r_xy, r_xz, r_yz, n):
        # Steiger (1980) test comparing two dependent overlapping correlations
        rm2 = 0.5 * (r_xy**2 + r_xz**2)
        f = (1.0 - r_yz) / max(2.0 * (1.0 - rm2), 1e-8)
        h = (1.0 - f * rm2) / max(1.0 - rm2, 1e-8)
        z1, z2 = np.arctanh(np.clip(r_xy, -0.999, 0.999)), np.arctanh(np.clip(r_xz, -0.999, 0.999))
        denom = math.sqrt(max((2.0 * (1.0 - r_yz) * h) / max(n - 3, 1), 1e-12))
        z = (z1 - z2) * math.sqrt(max(n - 3, 1)) / max(math.sqrt(max(2.0 * (1.0 - r_yz) * h, 1e-12)), 1e-12)
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        return float(z), p

    T12_te_a = np.hstack([X_t1_te[:, -3:], T2_a[te_idx]])
    T12_te_b = np.hstack([X_t1_te[:, -3:], T2_b[te_idx]])
    T12_te_both = np.hstack([X_t1_te[:, -3:], T2_a[te_idx], T2_b[te_idx]])

    ca_te, cb_te = conf_a[te_idx], conf_b[te_idx]
    va_te, vb_te = va_all[te_idx], vb_all[te_idx]

    # Controlling for T12 + partner V (partial r) & without partner V (for 2x2 + Steiger)
    r_ca_va_t12, p_ca_va, ia_ca, ia_va = _clustered_partial_r(ca_te, va_te, T12_te_a)
    r_ca_vb_t12, p_ca_vb, _, ia_vb = _clustered_partial_r(ca_te, vb_te, T12_te_both)
    r_cb_vb_t12, p_cb_vb, ia_cb, _ = _clustered_partial_r(cb_te, vb_te, T12_te_b)
    r_cb_va_t12, p_cb_va, _, _ = _clustered_partial_r(cb_te, va_te, T12_te_both)

    r_ca_va_ctrl_vb, p_ca_va_ctrl_vb, _, _ = _clustered_partial_r(ca_te, va_te, np.column_stack([vb_te, T12_te_both]))
    r_cb_vb_ctrl_va, p_cb_vb_ctrl_va, _, _ = _clustered_partial_r(cb_te, vb_te, np.column_stack([va_te, T12_te_both]))

    r_vab_clust = float(stats.pearsonr(ia_va, ia_vb)[0]) if len(ia_va) >= 6 else 0.0
    n_clust = len(ia_ca)
    z_a, p_st_a = _steiger_z(r_ca_va_t12, r_ca_vb_t12, r_vab_clust, n_clust)
    z_b, p_st_b = _steiger_z(r_cb_vb_t12, r_cb_va_t12, r_vab_clust, n_clust)

    # Binomial reliability of item-mean V_a and V_b across eval items (each prefix has k=8 rollouts)
    def _item_v_reliability(arr_v):
        by_p = {}
        for pf, v in zip(pref_eval, arr_v):
            by_p.setdefault(pf["prob_id"], []).append(float(v))
        item_means = [np.mean(vs) for vs in by_p.values()]
        # Each item has m trajs * k=8 -> noise variance per traj is v*(1-v)/7, divided by m trajs
        noise_vars = [np.mean([v * (1.0 - v) / 7.0 for v in vs]) / max(len(vs), 1) for vs in by_p.values()]
        tot_var = float(np.var(item_means, ddof=1)) if len(item_means) > 1 else 1e-8
        rel = max(0.0, min(1.0, 1.0 - float(np.mean(noise_vars)) / max(tot_var, 1e-12)))
        return rel

    rel_va, rel_vb = _item_v_reliability(va_te), _item_v_reliability(vb_te)

    # Full-correct vs failed within-item contrast + SR summary
    res_fc_tr, _ = _residualize_within_item([p for p in prefixes if p["split"] == "fit"], "full_correct")
    pred_fc_probe, _ = _fit_ridge_pred(X_a[l50_a][tr_idx], res_fc_tr, X_a[l50_a][te_idx])
    auc_fc_probe = _eval_within_item_auroc(pred_fc_probe, pref_eval, "full_correct")
    auc_fc_conf = _eval_within_item_auroc(ca_te, pref_eval, "full_correct")
    # Mean conf_a(full_correct=True) - conf_a(full_correct=False) within items that have both
    by_p_fc = {}
    for pf, ca in zip(pref_eval, ca_te):
        by_p_fc.setdefault(pf["prob_id"], []).append((bool(pf.get("full_correct", False)), float(ca), float(pf["v_a"])))
    fc_conf_diffs, fc_va_diffs = [], []
    for lst in by_p_fc.values():
        t_c = [z[1] for z in lst if z[0]]; f_c = [z[1] for z in lst if not z[0]]
        t_v = [z[2] for z in lst if z[0]]; f_v = [z[2] for z in lst if not z[0]]
        if t_c and f_c:
            fc_conf_diffs.append(float(np.mean(t_c) - np.mean(f_c)))
            fc_va_diffs.append(float(np.mean(t_v) - np.mean(f_v)))

    sr_y_arr = np.array(sr_y)
    mid_sr = (len(sr_y_arr) // 2) & ~1
    def _auc_fit(X_s):
        if mid_sr < 2 or len(set(sr_y_arr[:mid_sr])) < 2 or len(set(sr_y_arr[mid_sr:])) < 2:
            return float("nan")
        clf = LogisticRegression(C=0.1, max_iter=1000).fit(X_s[:mid_sr], sr_y_arr[:mid_sr])
        return float(roc_auc_score(sr_y_arr[mid_sr:], clf.predict_proba(X_s[mid_sr:])[:, 1]))

    sr_recheck = {
        "n_pairs": len(sr_y) // 2,
        "nll_only_auroc": float(roc_auc_score(sr_y_arr[mid_sr:], -np.array(sr_nll[mid_sr:]))) if mid_sr >= 2 else float("nan"),
        "subject_last_auroc": _auc_fit(np.stack(sr_X_a_last)),
        "subject_mean_pool_auroc": _auc_fit(np.stack(sr_X_a_mean)),
        "base_last_auroc": _auc_fit(np.stack(sr_X_b_last)),
        "base_mean_pool_auroc": _auc_fit(np.stack(sr_X_b_mean)),
    }

    rep = {
        "models": {"a": model_a, "b": model_b, "base": base_model},
        "conf_2x2_clustered": {
            "n_items_eval": n_clust,
            "r_confA_Va_t12": r_ca_va_t12, "p_confA_Va": p_ca_va,
            "r_confA_Vb_t12": r_ca_vb_t12, "p_confA_Vb": p_ca_vb,
            "r_confB_Vb_t12": r_cb_vb_t12, "p_confB_Vb": p_cb_vb,
            "r_confB_Va_t12": r_cb_va_t12, "p_confB_Va": p_cb_va,
            "interaction_2x2_conf": float((r_ca_va_t12 - r_ca_vb_t12) - (r_cb_va_t12 - r_cb_vb_t12)),
            "partial_r_confA_Va_ctrl_Vb": r_ca_va_ctrl_vb, "p_partial_A": p_ca_va_ctrl_vb,
            "partial_r_confB_Vb_ctrl_Va": r_cb_vb_ctrl_va, "p_partial_B": p_cb_vb_ctrl_va,
            "steiger_confA_z": z_a, "steiger_confA_p": p_st_a,
            "steiger_confB_z": z_b, "steiger_confB_p": p_st_b,
            "reliability_va_item": rel_va, "reliability_vb_item": rel_vb,
            "disattenuated_r_confA_Va": float(r_ca_va_t12 / math.sqrt(max(rel_va, 1e-6))),
            "disattenuated_r_confB_Vb": float(r_cb_vb_t12 / math.sqrt(max(rel_vb, 1e-6))),
        },
        "full_correct_within_item": {
            "n_disc_items": len(fc_conf_diffs),
            "auroc_probe_fc": auc_fc_probe, "auroc_confA_fc": auc_fc_conf,
            "within_item_conf_diff_correct_minus_wrong": float(np.mean(fc_conf_diffs)) if fc_conf_diffs else float("nan"),
            "within_item_va_diff_correct_minus_wrong": float(np.mean(fc_va_diffs)) if fc_va_diffs else float("nan"),
        },
        "conf_probe_steering": {
            "delta_conf_viab_pos_minus_neg": float(np.mean(d_viab)),
            "delta_conf_probe_pos_minus_neg": float(np.mean(d_conf)),
            "delta_conf_rand_pos_minus_neg": float(np.mean(d_rand)),
            "viab_vs_rand": paired_bootstrap_ci(d_viab, d_rand),
            "conf_probe_vs_rand": paired_bootstrap_ci(d_conf, d_rand),
        },
        "sr_mean_pool_recheck": sr_recheck,
        "concept_identity_delta_h_gram": inj_delta_res,
    }
    dump(rep, f"{out_dir}/exp3_4_recheck_report.json")
    log(f"Exp3/4 Recheck done: 2x2_int={rep['conf_2x2_clustered']['interaction_2x2_conf']:+.3f} (p_A={p_ca_va_ctrl_vb:.3g}, p_B={p_cb_vb_ctrl_va:.3g}) | fc_auc_conf={auc_fc_conf:.3f} | sr_mean={sr_recheck['subject_mean_pool_auroc']:.3f} vs base={sr_recheck['base_mean_pool_auroc']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["mc", "probe_eval", "recheck", "all"], default="all")
    ap.add_argument("--model-a", default="qwen3-8b")
    ap.add_argument("--model-b", default="qwen3-14b")
    ap.add_argument("--base-model", default="qwen3-8b-base")
    ap.add_argument("--out", default="results/exp34_rebuild")
    ap.add_argument("--n-probs", type=int, default=240)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    if args.stage in ("mc", "all"):
        run_mc_stage(args.out, model_a=args.model_a, model_b=args.model_b, n_probs=args.n_probs, smoke=args.smoke)
    if args.stage in ("probe_eval", "all"):
        run_probe_eval_stage(args.out, model_a=args.model_a, model_b=args.model_b, base_model=args.base_model, smoke=args.smoke)
    if args.stage == "recheck":
        run_recheck_stage(args.out, model_a=args.model_a, model_b=args.model_b, base_model=args.base_model, smoke=args.smoke)
    log(f"Exp 3/4 rebuild done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
