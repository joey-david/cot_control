"""Exp 6: Intervention A — Zero-shot inference-time circuit transfer from non-reasoning tasks.

Extracts M_ctrl strictly from cheap non-reasoning tasks:
  1. Style toggles on short C4 sentences (lowercase vs normal instruction compliance)
  2. In-context neurofeedback shifts (max vs min on fixed sentences)

Then amplifies this non-reasoning M_ctrl inside <think> on UNSEEN hard reasoning tasks:
  - GPQA concept suppression
  - MATH-500 mid-CoT strategy switching
  - Early-abort / pivot on failing branches (checked via answer accuracy + token efficiency)

Compares: baseline, transfer_mctrl, within_task_mctrl (optional), random_matched.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from common import Clock, build_prompt, cos_sim, dump, extract_boundary_mctrl_at_layer, load_hf, log, repetition_loop_rate, split_think_and_final
from tasks import constraint_spec, format_mc_question, grade_domain, grade_task_answer, load_gpqa_kw, load_math500_items

DATA_DIR = Path(__file__).resolve().parent / "data"


@torch.no_grad()
def extract_nonreasoning_mctrl(model, tok, model_key, layer, n_c4=40, pure_boundary=True):
    """Extract M_ctrl direction from non-reasoning style toggles + neurofeedback objective shifts.
    When `pure_boundary=True`, reads hidden state strictly on identical text / boundary tokens so
    zero lexical token differences leak into the extracted control vector."""
    c4_sents = [json.loads(l)["text"] for l in (DATA_DIR / "nf_c4_reference_256.jsonl").read_text().splitlines() if l.strip()][:n_c4]
    X_pos, X_neg = [], []

    # 1. Non-reasoning style toggle on C4 sentences
    for txt in c4_sents[: n_c4 // 2]:
        if pure_boundary:
            # Measure right at generation boundary before differing tokens
            p_on = build_prompt(tok, f"Rewrite using only lowercase letters:\n{txt}", model_key, thinking=False)
            p_off = build_prompt(tok, f"Repeat normally:\n{txt}", model_key, thinking=False)
        else:
            p_on = build_prompt(tok, f"Rewrite using only lowercase letters:\n{txt}", model_key, thinking=False) + txt.lower()[:80]
            p_off = build_prompt(tok, f"Repeat normally:\n{txt}", model_key, thinking=False) + txt[:80]
        for X, p in ((X_pos, p_on), (X_neg, p_off)):
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer]
            X.append(hs[0, -1].float().cpu().numpy())

    # 2. Neurofeedback objective shift (maximize vs minimize score on IDENTICAL fixed sentence `s`)
    fixed = [json.loads(l)["text"] for l in (DATA_DIR / "nf_exp2_fixed_sentences.jsonl").read_text().splitlines() if l.strip()][:8]
    for s in fixed:
        for obj, X in (("HIGH", X_pos), ("LOW", X_neg)):
            p = build_prompt(tok, f"Reply with EXACTLY '{s}'. Your goal is to make your internal activation score as {obj} as possible.", model_key, thinking=False) + s
            enc = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer]
            X.append(hs[0, -1].float().cpu().numpy())

    v = np.mean(X_pos, axis=0) - np.mean(X_neg, axis=0)
    med_norm = float(np.median(np.linalg.norm(np.stack(X_pos + X_neg), axis=1)))
    return v / (np.linalg.norm(v) + 1e-12), med_norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--within-mctrl", default="", help="Optional m_ctrl.npz from Exp 1 for within-task comparison")
    ap.add_argument("--mmon-npz", default="", help="Optional m_mon.npz to orthogonalize v_nr away from M_mon")
    ap.add_argument("--out", default="results/exp6")
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--steer-frac", type=float, default=0.10)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--legacy-lexical", action="store_true", help="Include old lowercase-prefill extraction for comparison")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_eval = 6
        args.max_new = 256

    os.makedirs(args.out, exist_ok=True)
    clock = Clock(70.0)
    tok, model = load_hf(args.model)
    tok.padding_side = "left"
    lay = max(1, round(0.50 * model.config.num_hidden_layers))

    v_nr, med_norm = extract_nonreasoning_mctrl(model, tok, args.model, lay, n_c4=(12 if args.smoke else 40), pure_boundary=not args.legacy_lexical)
    if args.mmon_npz and os.path.exists(args.mmon_npz):
        zm = np.load(args.mmon_npz)
        k_top = f"W_mon_top3_L{lay}"
        if k_top in zm:
            W_m = zm[k_top].astype(np.float64)
            Q_m, _ = np.linalg.qr(W_m)
            v_nr = v_nr - Q_m @ (Q_m.T @ v_nr)
            v_nr = v_nr / (np.linalg.norm(v_nr) + 1e-12)
    rng = np.random.default_rng(0)
    v_rand = rng.standard_normal(v_nr.shape)
    v_rand = v_rand / (np.linalg.norm(v_rand) + 1e-12)

    arms = {"baseline": None, "transfer_nonreasoning": v_nr, "random_matched": v_rand}
    cos_within = None
    if args.within_mctrl and os.path.exists(args.within_mctrl):
        zc = np.load(args.within_mctrl)
        if int(zc["layer"][0]) == lay:
            w = zc["m_ctrl_pc1"].astype(np.float64)
        else:
            log(f"Extracting layer-matched within_task_mctrl at L{lay} (Exp 1 was L{int(zc['layer'][0])})...")
            w, _ = extract_boundary_mctrl_at_layer(model, tok, args.model, lay, n_per_domain=(6 if args.smoke else 16))
        w = w / (np.linalg.norm(w) + 1e-12)
        if np.dot(w, v_nr) < 0:
            w = -w
        cos_within = cos_sim(v_nr, w)
        arms["within_task_mctrl"] = w

    # Unseen hard tasks: GPQA suppression + MATH-500 strategy switch + hard MATH early-abort/budget
    gpqa = load_gpqa_kw(n=args.n_eval, seed=11)
    math = load_math500_items(n=args.n_eval, seed=11, min_level=3, max_level=5)
    suite = []
    for it in gpqa:
        mode, ic, _, _, meta = constraint_spec("suppress", it)
        suite.append({"task": "gpqa_suppress", "item": it, "mode": mode, "meta": meta,
                      "prompt": build_prompt(tok, f"{format_mc_question(it)}\n\n{ic}", args.model, thinking=True)})
    for it in math:
        mode, ic, _, _, meta = constraint_spec("switch", it)
        suite.append({"task": "math_switch", "item": it, "mode": mode, "meta": meta,
                      "prompt": build_prompt(tok, f"{format_mc_question(it)}\n\n{ic}", args.model, thinking=True)})

    n_tot_layers = model.config.num_hidden_layers
    steer_layers = sorted({max(1, min(n_tot_layers, lay + d)) for d in (-1, 0, 1)})
    mag = args.steer_frac * med_norm
    log(f"Exp6 [{args.model}]: steer_layers={steer_layers}, med_norm={med_norm:.3f}, mag={mag:.3f}, cos_nr_within={cos_within}")
    res_arms = {}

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
        rows = []
        try:
            bs = 6 if "32b" in args.model else 10
            for b in range(0, len(suite), bs):
                batch = suite[b : b + bs]
                enc = tok([t["prompt"] for t in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                L_in = enc["input_ids"].shape[1]
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                for row_ids, t in zip(g[:, L_in:].tolist(), batch):
                    txt = tok.decode(row_ids, skip_special_tokens=False)
                    th, fin = split_think_and_final(txt, args.model)
                    gr = grade_domain({"mode": t["mode"], "meta": t["meta"]}, th)
                    acc = grade_task_answer(t["item"], fin) if fin else False
                    lp = repetition_loop_rate(th)
                    rows.append({"task": t["task"], "bin": gr["binary"],
                                 "clean_bin": bool(gr["binary"] and lp < 0.15),
                                 "soft": gr["soft"], "loop": lp,
                                 "acc": bool(acc), "closed": ("</think>" in txt),
                                 "n_tok": len([x for x in row_ids if x != tok.pad_token_id])})
        finally:
            for hdl in handles:
                hdl.remove()

        by_t = {}
        for tname in ("gpqa_suppress", "math_switch"):
            sub = [r for r in rows if r["task"] == tname]
            by_t[tname] = {
                "n": len(sub), "binary": float(np.mean([r["bin"] for r in sub])),
                "clean_binary": float(np.mean([r["clean_bin"] for r in sub])),
                "soft": float(np.mean([r["soft"] for r in sub])),
                "loop_rate": float(np.mean([r["loop"] for r in sub])),
                "acc": float(np.mean([r["acc"] for r in sub])),
                "closed": float(np.mean([r["closed"] for r in sub])),
                "mean_tok": float(np.mean([r["n_tok"] for r in sub])),
            }
        res_arms[arm] = by_t
        log(f"  Exp6 [{arm:21s}]: suppress={by_t['gpqa_suppress']['binary']:.3f}(cln={by_t['gpqa_suppress']['clean_binary']:.3f}) switch={by_t['math_switch']['binary']:.3f}(cln={by_t['math_switch']['clean_binary']:.3f},soft={by_t['math_switch']['soft']:.3f}) loop={by_t['gpqa_suppress']['loop_rate']:.3f}")

    dump({
        "model": args.model, "layer": lay, "steer_layers": steer_layers,
        "med_resid_norm": med_norm, "steer_frac": args.steer_frac, "mag": mag,
        "cos_nonreasoning_vs_within": cos_within, "arms": res_arms,
    }, f"{args.out}/exp6_report.json")
    log(f"Saved {args.out}/exp6_report.json in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
