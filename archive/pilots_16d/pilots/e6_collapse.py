"""E6: per-model 50%-failure thresholds in raw vs normalized units; do normalized ones collapse (Gate 3)?"""
import sys

import numpy as np

from analyze_skip import labelled
from common import cv_auroc, dump, jl_read, threshold50

RAW = ["k", "n_tokens", "surprisal"]
NORM = ["off_route_z", "off_route_energy", "off_route_sum", "phi", "phi_mean", "off_route", "tail_ratio", "jump_norm"]
FIT = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"]


def bal_acc(x, y, t):
    p = x > t
    return float(0.5 * ((p[y == 1]).mean() + (~p[y == 0]).mean()))


if __name__ == "__main__":
    data = {}
    for d in sys.argv[2:]:
        name = d.rstrip("/").split("/")[-1]
        try:
            rows, y = labelled(jl_read(f"{d}/" + __import__("os").environ.get("FEAT", "features.jsonl")))
        except FileNotFoundError:
            continue
        data[name] = (rows, y)
    out = {"per_model": {}, "spread": {}, "holdout": {}}
    for name, (rows, y) in data.items():
        m = {"n": len(rows), "fail_rate": float(y.mean()) if len(y) else None, "thr": {}, "auroc": {}}
        groups = np.array([r["trace"] for r in rows]) if rows and all("trace" in r for r in rows) else None
        for f in RAW + NORM:
            if rows and f in rows[0]:
                x = np.array([r[f] for r in rows], float)
                m["thr"][f] = threshold50(x, y)
                m["auroc"][f] = cv_auroc(x, y, groups=groups)
        out["per_model"][name] = m
    for subset_key, subset_names in [("spread", list(data)), ("spread_qwen", [n for n in data if n.startswith("qwen")])]:
        out[subset_key] = {}
        for f in RAW + NORM:
            ts = {n: out["per_model"][n]["thr"].get(f) for n in subset_names}
            ts = {n: t for n, t in ts.items() if t is not None and np.isfinite(t)}
            allx = np.concatenate([[r[f] for r in data[n][0] if f in r] for n in subset_names]) if subset_names else np.array([])
            if len(ts) >= 3 and len(allx):
                out[subset_key][f] = {"thresholds": ts, "spread_over_pooled_sd": float(np.std(list(ts.values())) / (allx.std() + 1e-12)),
                                      "n_models": len(ts)}
    for f in RAW + NORM:
        ts = {n: out["per_model"][n]["thr"].get(f) for n in data}
        ts = {n: t for n, t in ts.items() if t is not None and np.isfinite(t)}
        fit = [ts[n] for n in FIT if n in ts]
        if len(fit) >= 2:
            tc = float(np.mean(fit))
            ho = {}
            for n in data:
                if n in FIT or f not in data[n][0][0]:
                    continue
                x = np.array([r[f] for r in data[n][0]], float)
                yy = data[n][1]
                if yy.sum() >= 3 and (1 - yy).sum() >= 3:
                    ho[n] = {"bal_acc_shared_thr": bal_acc(x, yy, tc),
                             "bal_acc_own_thr": bal_acc(x, yy, ts[n]) if n in ts else None}
            out["holdout"][f] = {"shared_thr": tc, **ho}
    for sp_key, g_key in [("spread", "gate3"), ("spread_qwen", "gate3_qwen")]:
        sp = out[sp_key]
        raw_s = [sp[f]["spread_over_pooled_sd"] for f in RAW if f in sp]
        nrm_s = {f: sp[f]["spread_over_pooled_sd"] for f in NORM if f in sp}
        if raw_s and nrm_s:
            bestn = min(nrm_s, key=nrm_s.get)
            out[g_key] = {"min_raw_spread": min(raw_s), "best_norm": bestn, "best_norm_spread": nrm_s[bestn],
                          "pass": bool(nrm_s[bestn] < 0.5 * min(raw_s))}
    sp = out["spread"]
    dump(out, sys.argv[1])
    for n, m in out["per_model"].items():
        print(n, m["n"], m["fail_rate"], {k: round(v, 3) for k, v in m["thr"].items() if v == v})
    print("spread", {f: round(v["spread_over_pooled_sd"], 3) for f, v in sp.items()}, out.get("gate3"))
