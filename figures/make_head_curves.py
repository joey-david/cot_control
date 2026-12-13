"""Head-count and dose curves for one model's span-attention steering runs.

Reads results/general_control/<model>/steer_<tag>[_p<task>].json and draws, for the rules that can move:
  1. mean compliance and accuracy against the number of steered heads (selected sets at one dose),
     with the unsteered model, a random set and the dense late-half set as references;
  2. compliance against accuracy for every run (the Pareto view), k-curve and dose-curve joined;
  3. per-rule compliance against the number of heads.

Usage: python figures/make_head_curves.py glm4.5-air
"""
import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np

# Per model: unsteered tag, the selected-set k-curve (tag pattern with {k}), dose curve at k*
# (pattern with {b}), and reference runs drawn as single points.
RUNS = {
    "glm4.5-air": {
        "nat": "natural_tx",
        "k_curve": ("greedy_mean_b4_{k}_b4", [8, 16, 32]),
        "dose": ("greedy_mean_b4_32_b{b}", [4, 8], 32),
        "refs": {"random 32": ("greedy_mean_b4_rnd_32_b4", 32), "per-rule 16": ("vertask16_b4", 16),
                 "late half (1728)": ("late_all_b4", 1728)},
    },
}


def load(d, tag):
    """{task: (comply, acc)} merged over the run's single file and its per-task files."""
    out = {}
    for f in [f"{d}/steer_{tag}.json"] + sorted(glob.glob(f"{d}/steer_{tag}_p*.json")):
        if os.path.exists(f) and re.fullmatch(rf"steer_{re.escape(tag)}(_p[a-z_]+)?\.json", os.path.basename(f)):
            for t, v in json.load(open(f))["tasks"].items():
                out[t] = (v["comply"], v["acc"])
    return out


def mean(run, rules):
    got = [run[t] for t in rules if t in run]
    if len(got) < len(rules):
        return None
    return tuple(np.mean(got, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--exclude", default="ctx_override,early_exit,method_choice",
                    help="rules left out of the means: at ceiling unsteered or ill-posed")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    cfg, d = RUNS[args.model], f"results/general_control/{args.model}"
    nat = load(d, cfg["nat"])
    rules = [t for t in nat if t not in args.exclude.split(",")]
    pat, ks = cfg["k_curve"]
    kc = {k: load(d, pat.format(k=k)) for k in ks}
    dpat, bs, kstar = cfg["dose"]
    dc = {b: load(d, dpat.format(b=b)) for b in bs}
    refs = {lab: (load(d, tag), k) for lab, (tag, k) in cfg["refs"].items()}
    m_nat = mean(nat, rules)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    pts = [(k, mean(kc[k], rules)) for k in ks if mean(kc[k], rules)]
    x = [p[0] for p in pts]
    a1.plot(x, [p[1][0] for p in pts], "o-", c="C0", label="compliance, selected heads")
    a1.plot(x, [p[1][1] for p in pts], "s--", c="C1", label="accuracy, selected heads")
    a1.axhline(m_nat[0], c="C0", lw=0.8, ls=":")
    a1.axhline(m_nat[1], c="C1", lw=0.8, ls=":")
    for i, (lab, (run, k)) in enumerate(refs.items()):
        m = mean(run, rules)
        if m:
            a1.plot([k], [m[0]], "^", c=f"C{i + 2}", label=f"{lab}: compliance")
            a1.plot([k], [m[1]], "v", c=f"C{i + 2}", mfc="none")
    a1.set_xscale("log", base=2)
    a1.set_xlabel("heads steered (β=4)")
    a1.set_ylabel(f"mean over {len(rules)} rules")
    a1.set_ylim(0, 1.02)
    a1.set_title("dotted: unsteered")
    a1.legend(fontsize=7, loc="center left")

    a2.plot(*m_nat, "*", ms=12, c="k", label="unsteered")
    a2.plot([p[1][0] for p in pts], [p[1][1] for p in pts], "o-", c="C0", label="k-curve, β=4")
    for k, m in pts:
        a2.annotate(str(k), m, fontsize=7, xytext=(3, 3), textcoords="offset points")
    dp = [(b, mean(dc[b], rules)) for b in bs if mean(dc[b], rules)]
    a2.plot([p[1][0] for p in dp], [p[1][1] for p in dp], "d-", c="C5", label=f"dose curve, k={kstar}")
    for b, m in dp:
        a2.annotate(f"β{b:g}", m, fontsize=7, xytext=(3, -9), textcoords="offset points")
    for i, (lab, (run, k)) in enumerate(refs.items()):
        m = mean(run, rules)
        if m:
            a2.plot(*m, "^", c=f"C{i + 2}", label=lab)
    a2.set_xlabel("compliance")
    a2.set_ylabel("accuracy")
    a2.legend(fontsize=7)
    fig.suptitle(f"{args.model}: span-attention steering, GSM8K, 2k-token traces")
    fig.tight_layout()
    fig.savefig(f"{args.out}/heads_{args.model}.png", dpi=160)
    fig.savefig(f"{args.out}/heads_{args.model}.pdf")

    # per rule: compliance against heads, with unsteered and references
    n = len(nat)
    fig, axs = plt.subplots(3, (n + 2) // 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, t in zip(axs.flat, sorted(nat)):
        xs = [k for k in ks if t in kc[k]]
        ax.plot(xs, [kc[k][t][0] for k in xs], "o-", c="C0")
        ax.axhline(nat[t][0], c="k", lw=0.8, ls=":")
        for i, (lab, (run, k)) in enumerate(refs.items()):
            if t in run:
                ax.plot([k], [run[t][0]], "^", c=f"C{i + 2}")
        ax.set_title(t, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.supxlabel("heads steered (β=4); dotted = unsteered; triangles = " + ", ".join(refs))
    fig.supylabel("compliance")
    fig.tight_layout()
    fig.savefig(f"{args.out}/heads_{args.model}_rules.png", dpi=160)
    print("rules in means:", rules)


if __name__ == "__main__":
    main()
