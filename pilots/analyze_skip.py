"""Skip-failure analysis (Gate 2 of the menu): do base-relative metrics beat raw length / DTR?"""
import sys

import numpy as np

from common import boot_ci, cv_auroc, dump, jl_read, threshold50

BASE_REL = ["off_route", "off_route_energy", "off_route_sum", "off_route_steps", "curvature",
            "phi", "phi_mean", "surprisal", "surprisal_per_tok", "tail_share", "jump_norm"]
RAW = ["n_tokens", "k", "dtr"]


def labelled(rows, ctrl_min=0.5):
    rows = [r for r in rows if r.get("ctrl_rate", 1.0) >= ctrl_min and "skip_rate" in r]
    y = np.array([int(r["skip_rate"] < 0.5) for r in rows])
    return rows, y


def report(rows, gate=0.05):
    rows, y = labelled(rows)
    out = {"n_spans": len(rows), "fail_rate": float(y.mean()) if len(y) else None,
           "fail_rate_by_k": {}, "auroc_single": {}, "auroc_within_k": {}, "auroc_with_len": {}}
    if len(rows) < 40 or y.sum() < 8 or (1 - y).sum() < 8:
        out["verdict"] = "insufficient labelled spans"
        return out
    groups = np.array([r["trace"] for r in rows]) if all("trace" in r for r in rows) else None
    ks = np.array([r["k"] for r in rows])
    for k in sorted(set(ks)):
        m = ks == k
        out["fail_rate_by_k"][int(k)] = [float(y[m].mean()), int(m.sum())]
    feats = [f for f in BASE_REL + RAW if all(f in r for r in rows)]
    X = {f: np.array([r[f] for r in rows], float) for f in feats}
    for f in feats:
        out["auroc_single"][f] = cv_auroc(X[f], y, groups=groups)
        wk = [cv_auroc(X[f][ks == k], y[ks == k], groups=groups[ks == k] if groups is not None else None)
              for k in sorted(set(ks)) if (ks == k).sum() >= 30]
        wk = [v for v in wk if np.isfinite(v)]
        if wk:
            out["auroc_within_k"][f] = float(np.mean(wk))
    raw_best = max(((f, out["auroc_single"][f]) for f in RAW if f in X), key=lambda t: t[1])
    out["raw_best"] = raw_best
    rawX = np.stack([X[f] for f in RAW if f in X], 1)
    out["auroc_raw_all"] = cv_auroc(rawX, y, groups=groups)
    for f in BASE_REL:
        if f in X:
            out["auroc_with_len"][f] = cv_auroc(np.column_stack([X[f], rawX]), y, groups=groups)
    br = {f: out["auroc_single"][f] for f in BASE_REL if f in X}
    best = max(br.items(), key=lambda t: t[1])
    best_add = max(out["auroc_with_len"].items(), key=lambda t: t[1])
    out["base_rel_best"] = best
    out["base_rel_best_added"] = best_add
    out["delta_single"] = best[1] - raw_best[1]
    out["delta_added_to_raw"] = best_add[1] - out["auroc_raw_all"]
    fb, fr = best[0], raw_best[0]
    if groups is not None:
        uniq = np.unique(groups)
        by_g = {g: np.where(groups == g)[0] for g in uniq}
        def boot_fn(ix):
            sel = np.concatenate([by_g[uniq[j]] for j in ix])
            return cv_auroc(X[fb][sel], y[sel], groups=groups[sel]) - cv_auroc(X[fr][sel], y[sel], groups=groups[sel])
        out["delta_ci"] = boot_ci(boot_fn, len(uniq), B=100)
    else:
        out["delta_ci"] = boot_ci(lambda ix: cv_auroc(X[fb][ix], y[ix]) - cv_auroc(X[fr][ix], y[ix]), len(y), B=100)
    out["gate2_pass"] = bool(out["delta_single"] >= gate or out["delta_added_to_raw"] >= gate)
    out["threshold50"] = {f: threshold50(np.array([r[f] for r in rows], float), y)
                          for f in ["off_route", "off_route_z", "off_route_energy", "phi", "n_tokens", "k"] if f in rows[0]}
    out["verdict"] = (f"best base-relative {fb}={best[1]:.3f} vs best raw {fr}={raw_best[1]:.3f} "
                      f"(delta {out['delta_single']:+.3f}); best added {best_add[0]}={best_add[1]:.3f} "
                      f"vs raw_all={out['auroc_raw_all']:.3f} (delta {out['delta_added_to_raw']:+.3f}); "
                      f"{'PASS' if out['gate2_pass'] else 'fail'} at {gate}")
    return out


if __name__ == "__main__":
    r = report(jl_read(sys.argv[1]))
    dump(r, sys.argv[2])
    print(r["verdict"])
