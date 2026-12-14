"""Head-count and dose curves for one model's span-attention steering runs.

Reads results/general_control/<model>/steer_<tag>[_p<task>].json and draws, over the rules below
0.9 compliance unsteered (ceiling rules cannot show an effect):
  1. mean compliance (solid) and accuracy (dashed) against the number of steered heads, one line per
     dose β, with the unsteered model and reference runs (random, dense) as single points;
  2. compliance against accuracy for every run (the Pareto view), one line per dose along k;
  3. per-rule compliance against the number of heads.
A point is drawn only once all its rules are in.

Usage: python figures/make_head_curves.py magistral-small
"""
import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np

KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
# Per model: unsteered tag; selected-set curves {β: tag pattern with {k}}; reference runs {label: (tag, k)}.
RUNS = {
    "glm4.5-air": {
        "nat": "natural_tx",
        "curves": {4: "greedy_mean_b4_{k}_b4", 8: "greedy_mean_b4_{k}_b8"},
        "refs": {"random 32": ("greedy_mean_b4_rnd_32_b4", 32), "per-rule 16": ("vertask16_b4", 16),
                 "late half, all heads": ("late_all_b4", 1728)},
    },
    "magistral-small": {
        "nat": "nat2",
        "curves": {1: "b1k{k}", 2: "b2k{k}", 3: "b3k{k}", 4: "k{k}", 6: "b6k{k}", 8: "b8k{k}"},
        "refs": {"random 8": ("rnd8", 8), "random 32": ("rnd32", 32), "random 128": ("rnd128", 128),
                 "late-half AtP 32": ("late32", 32), "late-half AtP 128": ("late128", 128),
                 "whole user message, 16": ("user16", 16), "whole user message, 32": ("user32", 32),
                 "held-out tier, 32": ("lo32", 32), "held-out tier + whole user msg, 32": ("lou32", 32), "late half, all heads": ("late2", 640)},
    },
    "olmo3-32b-think": {
        "nat": "nat2",
        "curves": {2: "b2k{k}", 3: "b3k{k}", 4: "k{k}", 6: "b6k{k}"},
        "refs": {"random 32": ("rnd32", 32), "random 128": ("rnd128", 128), "whole user message, 64": ("user64", 64),
                 "whole user message, 128": ("user128", 128), "late-half AtP 32": ("late32", 32),
                 "late-half AtP 128": ("late128", 128), "held-out tier, 128": ("lo128", 128),
                 "late half, all heads": ("late2", 1280)},
    },
    "qwen3-235b-think-fp8": {
        "nat": "x235n16_nat",
        "curves": {4: "x235_atptr_mean_b4_{k}_b4"},
        "refs": {"random 32": ("x235_atptr_rnd_b4_32_b4", 32), "late half, all heads": ("x235n16_late2", 47 * 64)},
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
    return tuple(np.mean(got, axis=0)) if len(got) == len(rules) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    cfg, d = RUNS[args.model], f"results/general_control/{args.model}"
    nat = load(d, cfg["nat"])
    rules = sorted(t for t, (c, _) in nat.items() if c < 0.9)
    curves = {b: {k: load(d, pat.format(k=k)) for k in KS} for b, pat in cfg["curves"].items()}
    refs = {lab: (load(d, tag), k) for lab, (tag, k) in cfg["refs"].items()}
    m_nat = mean(nat, rules)
    shades = plt.cm.viridis(np.linspace(0.15, 0.85, len(curves)))
    ref_marks = "^v<>pPXh"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for (b, runs), col in zip(sorted(curves.items()), shades):
        pts = [(k, m) for k in KS if (m := mean(runs[k], rules))]
        if not pts:
            continue
        a1.plot([k for k, _ in pts], [m[0] for _, m in pts], "o-", c=col, label=f"β={b:g} compliance")
        a1.plot([k for k, _ in pts], [m[1] for _, m in pts], "s--", c=col, mfc="none", lw=1)
        a2.plot([m[0] for _, m in pts], [m[1] for _, m in pts], "o-", c=col, label=f"selected heads, β={b:g}")
        for k, m in pts:
            a2.annotate(str(k), m, fontsize=6, xytext=(3, 3), textcoords="offset points", color=col)
    a1.axhline(m_nat[0], c="k", lw=0.8, ls=":")
    a1.axhline(m_nat[1], c="k", lw=0.8, ls="-.")
    a2.plot(*m_nat, "*", ms=13, c="k", label="unsteered")
    for (lab, (run, k)), mk in zip(refs.items(), ref_marks):
        if (m := mean(run, rules)):
            a1.plot([k], [m[0]], mk, c="0.4", label=lab)
            a2.plot(*m, mk, c="0.4", label=lab)
    a1.set_xscale("log", base=2)
    a1.set_xlabel("heads steered")
    a1.set_ylabel(f"mean over {len(rules)} rules")
    a1.set_ylim(0, 1.02)
    a1.set_title("solid: compliance, dashed: accuracy; black: unsteered", fontsize=9)
    a1.legend(fontsize=6, ncol=2, loc="center left")
    a2.set_xlabel("compliance")
    a2.set_ylabel("accuracy")
    a2.set_xlim(0, 1)  # same scale for every model
    a2.set_ylim(0, 1)
    a2.set_title("Pareto view (numbers: heads steered)", fontsize=9)
    a2.legend(fontsize=6, loc="lower left")
    fig.suptitle(f"{args.model}: span-attention steering of AtP-selected heads, GSM8K held-out items, 2k-token traces")
    fig.tight_layout()
    fig.savefig(f"{args.out}/heads_{args.model}.png", dpi=160)
    fig.savefig(f"{args.out}/heads_{args.model}.pdf")

    n = len(nat)
    fig, axs = plt.subplots(3, (n + 2) // 3, figsize=(13, 7), sharex=True, sharey=True)
    for ax, t in zip(axs.flat, sorted(nat)):
        for (b, runs), col in zip(sorted(curves.items()), shades):
            xs = [k for k in KS if t in runs[k]]
            ax.plot(xs, [runs[k][t][0] for k in xs], "o-", c=col, ms=3)
        ax.axhline(nat[t][0], c="k", lw=0.8, ls=":")
        for (lab, (run, k)), mk in zip(refs.items(), ref_marks):
            if t in run:
                ax.plot([k], [run[t][0]], mk, c="0.4", ms=4)
        ax.set_title(t + ("" if t in rules else " (ceiling)"), fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
    for ax in axs.flat[n:]:
        ax.axis("off")
    fig.supxlabel("heads steered (lines: doses as in the main figure; dotted: unsteered; grey: references)")
    fig.supylabel("compliance")
    fig.tight_layout()
    fig.savefig(f"{args.out}/heads_{args.model}_rules.png", dpi=160)
    print("rules in means:", rules)


if __name__ == "__main__":
    main()
