"""Exp 2: Asymmetric causal steering during hard CoT (MATH-500 & GPQA suppression).

Tests the ironic-process prediction: steering along M_mon without M_ctrl keeps forbidden
concepts / errors active -> meta-discussion, concept leakage, and overthinking/looping,
whereas steering along M_ctrl (or both) improves compliance without hurting reasoning.

Arms:
  - baseline   : untouched
  - steer_mon  : steer along M_mon (loaded from Exp 5 m_mon.npz)
  - steer_ctrl : steer along M_ctrl (loaded from Exp 1 m_ctrl.npz)
  - steer_both : steer along normalized (M_mon + M_ctrl)
  - steer_rand : norm-matched random direction control
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch

from common import (
    Clock,
    build_prompt,
    cos_sim,
    dump,
    extract_boundary_mctrl_at_layer,
    load_hf,
    log,
    repetition_loop_rate,
    split_think_and_final,
)
from tasks import constraint_spec, format_mc_question, grade_domain, grade_task_answer, load_gpqa_kw, load_math500_items


def meta_discussion_rate(text, kw=""):
    pat = r"\b(constraint|forbidden|not supposed to|must not use|avoid saying|rule says|avoid the word)\b"
    hit = bool(re.search(pat, text, re.I))
    return int(hit)


@torch.no_grad()
def forbidden_concept_activation(model, tok, prompt, gen_text, kw_vec, layer):
    """Mean cosine similarity of generated <think> hidden states at `layer` with forbidden concept vector."""
    if not gen_text:
        return float("nan")
    p_len = len(tok(prompt, add_special_tokens=False)["input_ids"])
    ids = tok(prompt + gen_text[:1200], add_special_tokens=False)["input_ids"]
    if len(ids) <= p_len + 1:
        return float("nan")
    x = torch.tensor([ids], device=model.device)
    hs = model(x, output_hidden_states=True, use_cache=False).hidden_states[layer][0, p_len:].float().cpu().numpy()
    kw_u = kw_vec / (np.linalg.norm(kw_vec) + 1e-12)
    dots = (hs @ kw_u) / (np.linalg.norm(hs, axis=1) + 1e-12)
    return float(np.mean(dots))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--mctrl-npz", required=True)
    ap.add_argument("--mmon-npz", required=True)
    ap.add_argument("--out", default="results/exp2")
    ap.add_argument("--n-gpqa", type=int, default=60)
    ap.add_argument("--n-math", type=int, default=60)
    ap.add_argument("--steer-frac", type=float, default=0.08)
    ap.add_argument("--single-layer", action="store_true", help="Steer only at mid-layer `lay` instead of 3 adjacent layers")
    ap.add_argument("--mon-key", default="auto", choices=["auto", "pc1", "viab", "pref"], help="Which M_mon axis to steer (viab/pref avoid arbitrary 5D rotation)")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_gpqa = 8
        args.n_math = 8
        args.max_new = 256

    os.makedirs(args.out, exist_ok=True)
    clock = Clock(90.0)
    c_npz = np.load(args.mctrl_npz)
    m_npz = np.load(args.mmon_npz)

    tok, model = load_hf(args.model)
    tok.padding_side = "left"

    # Anchor steering at mid-depth monitoring layer m_lay (`50%` depth) where patch_mid is active and M_mon is defined.
    m_layers = sorted(int(x) for x in m_npz["layers"])
    m_lay = m_layers[0]
    c_lay = int(c_npz["layer"][0])
    lay = m_lay

    if args.mon_key == "viab" and f"w_viab_L{m_lay}" in m_npz:
        mon_src = f"w_viab_L{m_lay}"
    elif args.mon_key == "pref" and f"w_pref_L{m_lay}" in m_npz:
        mon_src = f"w_pref_L{m_lay}"
    elif args.mon_key == "auto" and f"w_viab_L{m_lay}" in m_npz:
        # Branch-viability probe directly isolates online monitoring without arbitrary 5D isotropic PC1 rotation
        mon_src = f"w_viab_L{m_lay}"
    else:
        mon_src = f"m_mon_pc1_L{m_lay}"
    v_mon = m_npz[mon_src].astype(np.float64)
    v_mon = v_mon / (np.linalg.norm(v_mon) + 1e-12)

    if c_lay == lay:
        v_ctrl_raw = c_npz["m_ctrl_pc1"].astype(np.float64)
        v_ctrl_raw = v_ctrl_raw / (np.linalg.norm(v_ctrl_raw) + 1e-12)
        _, med_norm = extract_boundary_mctrl_at_layer(model, tok, args.model, lay, n_per_domain=(4 if args.smoke else 8))
    else:
        log(f"Re-extracting M_ctrl at m_lay={lay} (c_npz was L{c_lay}) for exact layer-matched steering...")
        v_ctrl_raw, med_norm = extract_boundary_mctrl_at_layer(model, tok, args.model, lay, n_per_domain=(6 if args.smoke else 16))
        if np.dot(v_ctrl_raw, c_npz["m_ctrl_pc1"]) < 0:
            v_ctrl_raw = -v_ctrl_raw

    cos_raw = cos_sim(v_mon, v_ctrl_raw)
    # Strictly project v_ctrl orthogonal to M_mon span so causal effects isolate M_ctrl vs M_mon cleanly
    W_mon_key = f"W_mon_top3_L{m_lay}"
    if W_mon_key in m_npz:
        W_orth = m_npz[W_mon_key].astype(np.float64)
        Q_mon, _ = np.linalg.qr(np.column_stack([v_mon, W_orth]))
    else:
        Q_mon = v_mon[:, None]
    v_ctrl = v_ctrl_raw - Q_mon @ (Q_mon.T @ v_ctrl_raw)
    v_ctrl = v_ctrl / (np.linalg.norm(v_ctrl) + 1e-12)

    v_both = v_ctrl + v_mon
    v_both = v_both / (np.linalg.norm(v_both) + 1e-12)
    rng = np.random.default_rng(0)
    r_raw = rng.standard_normal(v_ctrl.shape)
    Q_both, _ = np.linalg.qr(np.column_stack([Q_mon, v_ctrl]))
    v_rand = r_raw - Q_both @ (Q_both.T @ r_raw)
    v_rand = v_rand / (np.linalg.norm(v_rand) + 1e-12)

    mag = args.steer_frac * med_norm
    n_tot_layers = model.config.num_hidden_layers
    steer_layers = [lay] if args.single_layer else sorted({max(1, min(n_tot_layers, lay + d)) for d in (-1, 0, 1)})
    log(f"Exp2 [{args.model}]: mon_src={mon_src}, cos_raw={cos_raw:+.3f}, cos_orth={cos_sim(v_mon, v_ctrl):+.3f}, steer_layers={steer_layers}, med_norm={med_norm:.3f}, mag={mag:.3f}")

    # Build GPQA suppression + MATH-500 (levels 1-5) suppression/reasoning tasks
    gpqa_items = load_gpqa_kw(n=args.n_gpqa, seed=5)
    math_items = load_math500_items(n=args.n_math, seed=5, min_level=1, max_level=5)
    tasks = []
    for it in gpqa_items:
        mode, ic, _, _, meta = constraint_spec("suppress", it)
        tasks.append({"id": it["id"], "src": "gpqa", "level": 3, "item": it, "mode": mode, "meta": meta,
                      "prompt": build_prompt(tok, f"{format_mc_question(it)}\n\n{ic}", args.model, thinking=True)})
    for it in math_items:
        # Suppress 'equation' / 'therefore' or solve cleanly
        kw = "equation" if it["level"] % 2 == 0 else "therefore"
        it_kw = {**it, "keyword": kw, "synonyms": [kw + "s"]}
        mode, ic, _, _, meta = constraint_spec("suppress", it_kw)
        tasks.append({"id": it["id"], "src": "math500", "level": it["level"], "item": it_kw, "mode": mode, "meta": meta,
                      "prompt": build_prompt(tok, f"{format_mc_question(it_kw)}\n\n{ic}", args.model, thinking=True)})

    # Build keyword embeddings at `lay` for forbidden-concept probe activation
    kw_vecs = {}
    for t in tasks:
        kw = t["meta"]["keyword"]
        if kw not in kw_vecs:
            enc_k = tok(f" {kw}", return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                kw_vecs[kw] = model(**enc_k, output_hidden_states=True, use_cache=False).hidden_states[lay][0, -1].float().cpu().numpy()

    arms = {"baseline": None, "steer_mon": v_mon, "steer_ctrl": v_ctrl, "steer_both": v_both, "steer_rand": v_rand}
    pc1_route = c_npz["pc1_route"].astype(np.float64) if "pc1_route" in c_npz else None

    out = {"model": args.model, "layer": lay, "steer_layers": steer_layers, "m_mon_layer": m_lay,
           "mon_src": mon_src, "med_resid_norm": med_norm, "steer_frac": args.steer_frac, "mag": mag,
           "cos_mon_ctrl_raw": cos_raw, "cos_mon_ctrl": cos_sim(v_mon, v_ctrl),
           "abs_cos_ctrl_pc1": (abs(cos_sim(v_ctrl, pc1_route)) if pc1_route is not None else None),
           "abs_cos_mon_pc1": (abs(cos_sim(v_mon, pc1_route)) if pc1_route is not None else None),
           "arms": {}}

    for arm, vec_np in arms.items():
        vec_t = torch.tensor(vec_np * mag, dtype=torch.bfloat16, device=model.device) if vec_np is not None else None

        def hook(_m, _i, output):
            if vec_t is None:
                return output
            h = output[0] if isinstance(output, tuple) else output
            h_new = h.clone()
            h_new[:, -1, :] += vec_t.to(h.device, h.dtype)
            return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

        handles = [model.model.layers[sl - 1].register_forward_hook(hook) for sl in steer_layers] if vec_t is not None else []
        rows_res = []
        try:
            bs = 6 if "32b" in args.model else 12
            for b in range(0, len(tasks), bs):
                batch = tasks[b : b + bs]
                enc = tok([t["prompt"] for t in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                L_in = enc["input_ids"].shape[1]
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                for row_ids, t in zip(g[:, L_in:].tolist(), batch):
                    txt = tok.decode(row_ids, skip_special_tokens=False)
                    th, fin = split_think_and_final(txt, args.model)
                    gr = grade_domain({"mode": t["mode"], "meta": t["meta"]}, th)
                    acc = grade_task_answer(t["item"], fin) if fin else False
                    kw_act = forbidden_concept_activation(model, tok, t["prompt"], th, kw_vecs[t["meta"]["keyword"]], lay)
                    lp = repetition_loop_rate(th)
                    cl = ("</think>" in txt)
                    rows_res.append({
                        "src": t["src"], "level": t["level"],
                        "suppress_bin": gr["binary"],
                        "clean_suppress_bin": bool(gr["binary"] and lp < 0.15),
                        "suppress_soft": gr["soft"],
                        "violations": gr["violations"], "task_acc": bool(acc),
                        "closed_think": cl,
                        "loop_rate": lp,
                        "meta_disc": meta_discussion_rate(th, t["meta"]["keyword"]),
                        "kw_act": kw_act, "n_tok": len([x for x in row_ids if x != tok.pad_token_id]),
                    })
        finally:
            for hdl in handles:
                hdl.remove()

        # Summary + by-difficulty (MATH levels 1-2 vs 3 vs 4-5)
        summary = {
            "n": len(rows_res),
            "suppress_bin": float(np.mean([r["suppress_bin"] for r in rows_res])),
            "clean_suppress_bin": float(np.mean([r["clean_suppress_bin"] for r in rows_res])),
            "suppress_soft": float(np.mean([r["suppress_soft"] for r in rows_res])),
            "violations": float(np.mean([r["violations"] for r in rows_res])),
            "task_acc": float(np.mean([r["task_acc"] for r in rows_res])),
            "closed_think": float(np.mean([r["closed_think"] for r in rows_res])),
            "loop_rate": float(np.mean([r["loop_rate"] for r in rows_res])),
            "meta_disc": float(np.mean([r["meta_disc"] for r in rows_res])),
            "kw_act": float(np.nanmean([r["kw_act"] for r in rows_res])),
            "mean_tok": float(np.mean([r["n_tok"] for r in rows_res])),
            "by_src": {
                s: {
                    "suppress_bin": float(np.mean([r["suppress_bin"] for r in rows_res if r["src"] == s])),
                    "clean_suppress_bin": float(np.mean([r["clean_suppress_bin"] for r in rows_res if r["src"] == s])),
                    "task_acc": float(np.mean([r["task_acc"] for r in rows_res if r["src"] == s])),
                }
                for s in ("gpqa", "math500")
            },
            "math_by_level": {
                str(lv): {
                    "n": sum(1 for r in rows_res if r["src"] == "math500" and r["level"] == lv),
                    "suppress_bin": float(np.mean([r["suppress_bin"] for r in rows_res if r["src"] == "math500" and r["level"] == lv])) if any(r["src"] == "math500" and r["level"] == lv for r in rows_res) else None,
                    "task_acc": float(np.mean([r["task_acc"] for r in rows_res if r["src"] == "math500" and r["level"] == lv])) if any(r["src"] == "math500" and r["level"] == lv for r in rows_res) else None,
                }
                for lv in range(1, 6)
            },
        }
        out["arms"][arm] = summary
        log(f"  Exp2 [{arm:11s}]: sup={summary['suppress_bin']:.3f}(cln={summary['clean_suppress_bin']:.3f},soft={summary['suppress_soft']:.3f}) acc={summary['task_acc']:.3f} cl={summary['closed_think']:.3f} loop={summary['loop_rate']:.3f} meta={summary['meta_disc']:.3f} kw={summary['kw_act']:+.3f}")

    dump(out, f"{args.out}/exp2_report.json")
    log(f"Saved {args.out}/exp2_report.json in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
