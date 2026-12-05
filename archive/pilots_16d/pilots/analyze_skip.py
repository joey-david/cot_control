"""Skip-failure analysis (Gate 2 of the menu): do base-relative metrics beat raw length / DTR?"""

# READING GUIDE: the verdict step. Input: features.jsonl (one row per span: features + skip_rate +
# ctrl_rate). Question: does any geometry feature predict which skips FAIL
# better than plain length (tokens, k) or the deep-thinking ratio? Output: a JSON of AUROCs and one
# verdict line.
# Run: python analyze_skip.py features.jsonl out.json
# `auroc_within_k` is the important number: it compares spans of the SAME length k, so a feature
# cannot win just by tracking how many sentences were deleted (the length confound).
import sys

import numpy as np

from common import boot_ci, cv_auroc, dump, jl_read, threshold50

# Features that measure distance in the model's own geometry ('base-relative').
BASE_REL = ["off_route", "off_route_energy", "off_route_sum", "off_route_steps", "curvature",
            "phi", "phi_mean", "surprisal", "surprisal_per_tok", "tail_share", "jump_norm"]
# Features that only measure size or depth: tokens deleted, sentences deleted k, deep-thinking
# ratio.
RAW = ["n_tokens", "k", "dtr"]


# Label a span 1 (fail) if its skip success is below 0.5, after dropping spans whose no-deletion
# control already failed (nothing to learn from those).
def labelled(rows, ctrl_min=0.5):
    rows = [r for r in rows if r.get("ctrl_rate", 1.0) >= ctrl_min and "skip_rate" in r]
    y = np.array([int(r["skip_rate"] < 0.5) for r in rows])
    return rows, y


# All the comparisons for one feature file.
def report(rows, gate=0.05):
    rows, y = labelled(rows)
    # Result dictionary.
    out = {"n_spans": len(rows), "fail_rate": float(y.mean()) if len(y) else None,
           "fail_rate_by_k": {}, "auroc_single": {}, "auroc_within_k": {}, "auroc_with_len": {}}
    # Too few spans or too few failures to say anything.
    if len(rows) < 40 or y.sum() < 8 or (1 - y).sum() < 8:
        # One-line summary that is printed.
        out["verdict"] = "insufficient labelled spans"
        return out
    # Trace id of each span, so cross-validation never puts spans of one trace on both sides.
    groups = np.array([r["trace"] for r in rows]) if all("trace" in r for r in rows) else None
    # Span length per row.
    ks = np.array([r["k"] for r in rows])
    # Failure rate for each span length: does it rise with k?
    for k in sorted(set(ks)):
        m = ks == k
        out["fail_rate_by_k"][int(k)] = [float(y[m].mean()), int(m.sum())]
    # Only features present in every row.
    feats = [f for f in BASE_REL + RAW if all(f in r for r in rows)]
    # One column per feature.
    X = {f: np.array([r[f] for r in rows], float) for f in feats}
    # Per feature: AUROC over all spans, and the average AUROC computed separately inside each span
    # length (within-k).
    for f in feats:
        out["auroc_single"][f] = cv_auroc(X[f], y, groups=groups)
        wk = [cv_auroc(X[f][ks == k], y[ks == k], groups=groups[ks == k] if groups is not None else None)
              for k in sorted(set(ks)) if (ks == k).sum() >= 30]
        wk = [v for v in wk if np.isfinite(v)]
        if wk:
            out["auroc_within_k"][f] = float(np.mean(wk))
    # The best raw predictor: the number to beat.
    raw_best = max(((f, out["auroc_single"][f]) for f in RAW if f in X), key=lambda t: t[1])
    out["raw_best"] = raw_best
    # All raw features together.
    rawX = np.stack([X[f] for f in RAW if f in X], 1)
    # AUROC of a model using all raw features at once.
    out["auroc_raw_all"] = cv_auroc(rawX, y, groups=groups)
    # Does each base-relative feature add information once the raw features are in the model?
    for f in BASE_REL:
        if f in X:
            out["auroc_with_len"][f] = cv_auroc(np.column_stack([X[f], rawX]), y, groups=groups)
    # Best base-relative feature on its own, and the best when added to the raw features.
    br = {f: out["auroc_single"][f] for f in BASE_REL if f in X}
    best = max(br.items(), key=lambda t: t[1])
    best_add = max(out["auroc_with_len"].items(), key=lambda t: t[1])
    out["base_rel_best"] = best
    out["base_rel_best_added"] = best_add
    # Improvement over the raw baseline.
    out["delta_single"] = best[1] - raw_best[1]
    out["delta_added_to_raw"] = best_add[1] - out["auroc_raw_all"]
    # Names of the best base-relative and best raw feature, for the bootstrap.
    fb, fr = best[0], raw_best[0]
    # Bootstrap over TRACES (not spans) to get a confidence interval for the improvement, since
    # spans from one trace are correlated.
    if groups is not None:
        uniq = np.unique(groups)
        by_g = {g: np.where(groups == g)[0] for g in uniq}
        # Resample traces, recompute both AUROCs, return their difference.
        def boot_fn(ix):
            sel = np.concatenate([by_g[uniq[j]] for j in ix])
            return cv_auroc(X[fb][sel], y[sel], groups=groups[sel]) - cv_auroc(X[fr][sel], y[sel], groups=groups[sel])
        out["delta_ci"] = boot_ci(boot_fn, len(uniq), B=100)
    else:
        out["delta_ci"] = boot_ci(lambda ix: cv_auroc(X[fb][ix], y[ix]) - cv_auroc(X[fr][ix], y[ix]), len(y), B=100)
    # Pre-set criterion ('Gate 2'): geometry must beat raw by at least 0.05 AUROC.
    out["gate2_pass"] = bool(out["delta_single"] >= gate or out["delta_added_to_raw"] >= gate)
    # The feature value at which failure becomes more likely than not.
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
