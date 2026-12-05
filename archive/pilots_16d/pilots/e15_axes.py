"""E15: Decode the top-16 residual-stream route axes (v_1..v_16) on Qwen3-4B.

Tests what each route eigenvector actually encodes:
  1. Variance explained and correlation with relative CoT position (progress tracker?)
  2. Step-type selectivity (eta^2 across plan/compute/backtrack/verify/other)
  3. Variance explained (R^2) by surface/discourse features [rel_pos, step_type, n_chars, has_math, has_boxed]
  4. Top-3 positive and negative projecting CoT sentences per axis
  5. Logit-lens top-8 promoted & suppressed tokens (mapping RMS-scaled v_k back via * dim_scale)
"""
import json
import os
import re
import sys

import numpy as np
import torch
from sklearn.linear_model import Ridge

from common import STEP_TYPES, dump, fit_route, load_hf, log, step_type
from e1_atlas import load


def main(src_dir, model_key, out_path):
    traces, by = load(src_dir)
    layers = sorted(by)
    lay = layers[len(layers) // 2]
    st = by[lay]
    tis = sorted(st)
    # Fit route on first half of traces, analyze axes on second half (out-of-sample!).
    h = len(tis) // 2
    route = fit_route([st[ti] for ti in tis[:h]], k=16)

    U_list, meta = [], []
    for ti in tis[h:]:
        sents = traces[ti]["sents"]
        S = st[ti].astype(np.float64)
        n = len(S) - 1
        for j in range(n):
            u = S[j + 1] - S[j]
            txt = sents[j] if j < len(sents) else ""
            U_list.append(route._norm(u))
            meta.append({
                "ti": ti, "j": j, "rel_pos": (j + 0.5) / max(n, 1),
                "stype": step_type(txt), "n_chars": len(txt),
                "has_math": int(bool(re.search(r"\d\s*[-+*/=^]\s*\d|\\frac|\\times", txt))),
                "has_boxed": int("\\boxed" in txt or "final answer" in txt.lower()),
                "has_wait": int(bool(re.match(r"^\s*(wait|hmm|but|hold on|actually)", txt.lower()))),
                "text": txt.strip().replace("\n", " ")[:120],
            })
    U = np.stack(U_list)  # [N, d]
    proj = U @ route.V    # [N, 16]

    # Build surface/discourse design matrix X_surf
    st_idx = {s: i for i, s in enumerate(STEP_TYPES)}
    X_cols = [
        np.array([m["rel_pos"] for m in meta]),
        np.array([m["rel_pos"] ** 2 for m in meta]),
        np.array([np.log1p(m["n_chars"]) for m in meta]),
        np.array([m["has_math"] for m in meta], float),
        np.array([m["has_boxed"] for m in meta], float),
        np.array([m["has_wait"] for m in meta], float),
    ]
    for s in STEP_TYPES:
        X_cols.append(np.array([m["stype"] == s for m in meta], float))
    X_surf = np.column_stack(X_cols)
    X_surf = (X_surf - X_surf.mean(0)) / (X_surf.std(0) + 1e-9)

    # Logit lens on HF model
    tok, model = load_hf(model_key)
    norm = model.model.norm
    head = model.lm_head
    ev_total = float(route.ev.sum())
    rel_pos = np.array([m["rel_pos"] for m in meta])
    stypes = np.array([m["stype"] for m in meta])

    axes_out = []
    for k in range(16):
        z = proj[:, k]
        # Correlation with position
        r_pos = float(np.corrcoef(z, rel_pos)[0, 1])
        # Eta^2 across step types
        grand = z.mean()
        ss_tot = float(((z - grand) ** 2).sum()) + 1e-12
        ss_bet = sum(float((stypes == s).sum() * (z[stypes == s].mean() - grand) ** 2)
                     for s in STEP_TYPES if (stypes == s).any())
        eta2 = ss_bet / ss_tot
        # Surface R^2 (50/50 split on eval updates)
        m2 = len(z) // 2
        reg = Ridge(alpha=10.0).fit(X_surf[:m2], z[:m2])
        pred = reg.predict(X_surf[m2:])
        r2_surf = float(1.0 - ((z[m2:] - pred) ** 2).sum() / (((z[m2:] - z[m2:].mean()) ** 2).sum() + 1e-12))

        # Top/bottom projecting sentences
        order = np.argsort(z)
        top_pos = [meta[i]["text"] for i in order[-3:][::-1]]
        top_neg = [meta[i]["text"] for i in order[:3]]

        # Logit lens (map RMS-scaled eigenvector back into residual stream space)
        v_res = torch.tensor(route.V[:, k] * route.dim_scale, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            logits_p = head(norm(v_res.unsqueeze(0)))[0].float()
            logits_n = head(norm(-v_res.unsqueeze(0)))[0].float()
        toks_pos = [tok.decode([i]).replace("\n", "\\n") for i in logits_p.topk(8).indices.tolist()]
        toks_neg = [tok.decode([i]).replace("\n", "\\n") for i in logits_n.topk(8).indices.tolist()]

        # Step-type means
        st_means = {s: round(float(z[stypes == s].mean()), 2) for s in STEP_TYPES if (stypes == s).any()}
        axes_out.append({
            "axis": k + 1, "var_pct": round(100.0 * float(route.ev[k]) / ev_total, 2),
            "r_pos": round(r_pos, 3), "eta2_stype": round(eta2, 3), "r2_surface": round(r2_surf, 3),
            "stype_means": st_means, "toks_pos": toks_pos, "toks_neg": toks_neg,
            "top_pos_sents": top_pos, "top_neg_sents": top_neg,
        })

    # Overall variance of top-16 explained by surface features
    r2_all = float(np.mean([a["r2_surface"] for a in axes_out]))
    res = {"model": model_key, "layer": lay, "n_eval_updates": len(U),
           "top16_var_pct": round(100.0 * float(route.ev[:16].sum()) / ev_total, 2),
           "mean_r2_surface": round(r2_all, 3), "axes": axes_out}
    dump(res, out_path)
    print(f"=== E15 {model_key} L{lay} (top-16 var={res['top16_var_pct']}%, mean surface R2={res['mean_r2_surface']}) ===")
    print(f"{'ax':3s} {'var%':5s} {'r_pos':6s} {'eta2':6s} {'r2_sf':6s} {'top_toks(+)':32s} {'top_sent(+)':50s}")
    for a in axes_out:
        print(f"v{a['axis']:<2d} {a['var_pct']:5.2f} {a['r_pos']:+6.3f} {a['eta2_stype']:6.3f} {a['r2_surface']:6.3f} "
              f"{' '.join(a['toks_pos'][:5]):32s} {a['top_pos_sents'][0][:50]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
