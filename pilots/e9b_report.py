"""Aggregate E9b runs: final-checkpoint table per (model, arm) over seeds, and route change at matched KL."""
import glob
import json
import sys

import numpy as np

ARMS = ["rl_len", "rl_nolen", "sft_trunc", "sft_full", "sft_short", "sft_rl", "sft_trunc@1e-6", "sft_full@1e-6", "sft_short@1e-6", "rl_len@1e-5", "rl_nolen@1e-5", "sft_rl@1e-6"]


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/*/*_s*.json")):
        r = json.load(open(f))
        if len(r.get("ckpts", [])) < 2:
            continue
        runs.setdefault(r["model"], {}).setdefault(r["arm"], []).append(r)
    return runs


def mid(r):
    return str(r["layers"][1])


def get(c, r, key, layer=None):
    if key in ("overlap", "capture", "cka_states", "cka_updates"):
        L = c["layers"].get(layer or mid(r)) or c["layers"].get(int(layer or mid(r)))
        if key == "capture":
            return L["capture"] / L["capture_base"]
        return L[key]
    return c[key]


def interp_at(xs, ys, x0, max_gap=None):
    """Interpolate y(x0) along the trajectory; reject chords across wide unmeasured gaps (e.g. ckpt0 -> ckpt1)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    if x0 < xs[0] or x0 > xs[-1]:
        return None
    j = int(np.searchsorted(xs, x0))
    if j > 0 and j < len(xs) and max_gap is not None and (xs[j] - xs[j - 1]) > max_gap:
        return None
    return float(np.interp(x0, xs, ys))


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return (float(np.mean(v)), float(np.std(v)) if len(v) > 1 else 0.0, len(v))


def main(root):
    runs = load(root)
    out = {}
    for m, arms in runs.items():
        out[m] = {"final": {}, "at_kl": {}, "at_len": {}}
        ex = next(iter(arms.values()))[0]
        out[m]["base"] = ex["base"]
        out[m]["floor"] = ex["floor_splithalf"]
        ordered = [a for a in ARMS if a in arms] + sorted(a for a in arms if a not in ARMS)
        for a in ordered:
            fin = [r["ckpts"][-1] for r in arms[a]]
            rr = arms[a]
            row = {k: ms([c[k] for c in fin]) for k in ["acc", "mean_len", "acc_within_B", "kl_probe", "wdist",
                                                          "own_overlap_mid"]}
            for k in ["own_vs_base_same_text_mid", "base_on_own_overlap_mid", "ood_math_acc", "ood_math_len"]:
                if all(k in c for c in fin):
                    row[k] = ms([c[k] for c in fin])
            for k in ["overlap", "capture", "cka_states", "cka_updates"]:
                row[k] = ms([get(c, r, k) for c, r in zip(fin, rr)])
                for l in ex["layers"]:
                    row[f"{k}_L{l}"] = ms([get(c, r, k, str(l)) for c, r in zip(fin, rr)])
            row["n_seeds"] = len(rr)
            out[m]["final"][a] = row
        # matched KL: per run interpolate overlap/capture/cka vs log KL (ckpt0 = base, KL 0 -> use 1e-6)
        allkl = [c["kl_probe"] for a in arms.values() for r in a for c in r["ckpts"][1:]]
        grid = np.quantile(np.log10(allkl), [0.2, 0.4, 0.6]) if allkl else []
        for a, rr in arms.items():
            d = {}
            for g in grid:
                for k in ["overlap", "capture", "cka_states"]:
                    v = [interp_at([np.log10(max(c["kl_probe"], 1e-6)) for c in r["ckpts"]], [get(c, r, k) for c in r["ckpts"]], g)
                         for r in rr]
                    d[f"{k}@kl={10 ** g:.3g}"] = ms(v)
            out[m]["at_kl"][a] = d
        # matched weight distance (log10 wdist grid over all post-0 ckpts of this model)
        allwd = [c["wdist"] for a in arms.values() for r in a for c in r["ckpts"][1:]]
        out[m]["at_wd"] = {}
        gw = np.quantile(np.log10(allwd), [0.2, 0.4, 0.6]) if allwd else []
        for a, rr in arms.items():
            d = {}
            for g in gw:
                for k in ["overlap", "capture", "acc"]:
                    v = [interp_at([np.log10(max(c["wdist"], 1e-7)) for c in r["ckpts"]], [get(c, r, k) for c in r["ckpts"]], g)
                         for r in rr]
                    d[f"{k}@wd={10 ** g:.2g}"] = ms(v)
            out[m]["at_wd"][a] = d
        # matched compression: reject linear chords spanning >0.25 length ratio (avoids interpolating ckpt0->ckpt1).
        for a, rr in arms.items():
            d = {}
            for q in [0.8, 0.6, 0.45]:
                ks = ["overlap", "own_overlap_mid", "capture", "acc", "wdist"]
                if all("own_vs_base_same_text_mid" in c for r in rr for c in r["ckpts"]):
                    ks += ["own_vs_base_same_text_mid", "base_on_own_overlap_mid"]
                for k in ks:
                    v = [interp_at([c["mean_len"] / r["base"]["mean_len"] for c in r["ckpts"]],
                                   [get(c, r, k) for c in r["ckpts"]], q, max_gap=0.25)
                         for r in rr]
                    d[f"{k}@len={q}"] = ms(v)
            out[m]["at_len"][a] = d
    json.dump(out, open(f"{root}/report.json", "w"), indent=1)
    f = lambda t: "   -   " if t is None else f"{t[0]:.3f}±{t[1]:.3f}"
    for m, o in out.items():
        print(f"\n== {m}  base acc {o['base']['acc']:.3f} len {o['base']['mean_len']:.0f}  floor {o['floor']}")
        print(f"{'arm':18s} n  {'acc':12s} {'ood_math':12s} {'len':14s} {'KL':12s} {'overlap':12s} {'capture':12s} {'cka':12s} {'own_ovl':12s} {'base_on_own':12s} {'own_vs_base':12s}")
        for a, r in o["final"].items():
            ln = r["mean_len"]
            print(f"{a:18s} {r['n_seeds']}  {f(r['acc'])} {f(r.get('ood_math_acc'))} {ln[0]:6.0f}±{ln[1]:<6.0f} {f(r['kl_probe'])} {f(r['overlap'])} "
                  f"{f(r['capture'])} {f(r['cka_states'])} {f(r['own_overlap_mid'])} "
                  f"{f(r.get('base_on_own_overlap_mid'))} {f(r.get('own_vs_base_same_text_mid'))}")
        print("matched KL:")
        for a, d in o["at_kl"].items():
            print(f"  {a:10s}", {k: (None if v is None else round(v[0], 3)) for k, v in d.items() if k.startswith(("overlap", "capture"))})
        print("matched weight distance:")
        for a, d in o["at_wd"].items():
            print(f"  {a:10s}", {k: (None if v is None else round(v[0], 3)) for k, v in d.items()})
        print("matched compression:")
        for a, d in o["at_len"].items():
            print(f"  {a:10s}", {k: (None if v is None else round(v[0], 3)) for k, v in d.items()})


if __name__ == "__main__":
    main(sys.argv[1])
