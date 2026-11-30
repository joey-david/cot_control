"""Report figures for the CoT update-route project.

    ~/research/independent/fear-axis/.venv-fig/bin/python figures/make_figures.py [routes compression agent tool_route]

Reads the Jean-Zay result JSONs in results/jz/ (pulled 29-30 Nov 2026 from
/lustre/fswork/projects/rech/tff/uul94gf/cot-jumps-pilots/results) and writes PDF + PNG into figures/.
Palette and rcParams match the fear-axis paper so both reports look alike.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JZ = ROOT / "results" / "jz"
OUT = ROOT / "figures"

C = dict(fear="#B83A3A", fear_soft="#F3D3D0", defend="#1F5A9E", defend_soft="#D9E5F3", rnd="#B9BCC2",
         rnd_dark="#7D828A", band="#E9EBEE", ink="#1E1F22", grey="#6B6F76", calm="#4C9A4C", gold="#D99A1E")
W2 = 6.75
ARMS = [("rl_len", "GRPO + length penalty", C["defend"]), ("sft_rl@1e-6", "SFT on GRPO's outputs", C["calm"]),
        ("sft_rl@3e-6", None, C["calm"]), ("sft_trunc@1e-6", "SFT on front-truncated traces", C["fear"]),
        ("sft_full", "SFT on full traces", C["rnd_dark"])]


def style():
    plt.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
        "axes.titleweight": "bold", "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"],
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlepad": 4,
        "lines.linewidth": 1.0, "patch.linewidth": 0.5})


def J(p):
    return json.load(open(JZ / p))


def tag(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("->", OUT / f"{name}.pdf")


# ---------------------------------------------------------------- Fig 1: routes exist, are readable, are shared
def routes():
    style()
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.45, width_ratios=[1.0, 1.15, 1.1]))

    ax = axs[0]
    at = J("E1b/atlas.json")
    sizes = [("qwen3-0.6b", "L14", "0.6B"), ("qwen3-1.7b", "L14", "1.7B"), ("qwen3-4b", "L18", "4B"), ("qwen3-8b", "L18", "8B")]
    x = np.arange(len(sizes))
    cap = [100 * at[m][L]["transfer"]["heldout_captured"] for m, L, _ in sizes]
    rnd = [100 * at[m][L]["transfer"]["random"] for m, L, _ in sizes]
    tr = [at[m][L]["cross_dataset_transfer"]["gsm_to_math"] for m, L, _ in sizes]
    ax.bar(x - 0.19, cap, 0.38, color=C["defend"], lw=0, label="16-d route")
    ax.bar(x + 0.19, rnd, 0.38, color=C["rnd"], lw=0, label="random 16-d")
    for i in range(len(x)):
        ax.text(x[i] - 0.19, cap[i] + 2, f"{tr[i]:.2f}", ha="center", fontsize=5.6, color=C["defend"])
    ax.set_xticks(x, [s for *_, s in sizes])
    ax.set_xlabel("Qwen3 size (middle layer)")
    ax.set_ylabel("held-out update variance (%)")
    ax.set_ylim(0, 65)
    ax.legend(loc="upper right", fontsize=5.3, borderaxespad=0.1)
    ax.set_title("16-d route, held-out problems")
    tag(ax, "a")

    ax = axs[1]
    a = J("E15_axes/qwen3-4b_axes.json")["axes"][0]
    order = [("verify", "verify"), ("backtrack", "backtrack"), ("plan", "plan"), ("other", "other"), ("compute", "compute")]
    v = [a["stype_means"][k] for k, _ in order]
    y = np.arange(len(order))[::-1]
    ax.barh(y, v, color=[C["defend"] if z > 0 else C["fear"] for z in v], height=0.65, lw=0)
    ax.axvline(0, color=C["ink"], lw=0.6)
    ax.set_yticks(y, [l for _, l in order])
    ax.set_xlabel("mean position on axis 1")
    ax.set_title("Route axis 1, Qwen3-4B")
    ax.set_ylim(-0.9, 4.9)
    tag(ax, "b")

    ax = axs[2]
    x17 = J("E17_xfam/qwen8b_llama8b.json")
    k = np.arange(1, 17)
    ax.plot(k, x17["route_16d"]["cca_corrs"], "-o", ms=2.2, color=C["defend"], label="route subspaces")
    ax.plot(k, x17["random_16d"]["cca_corrs"], "-o", ms=2.2, color=C["rnd_dark"], label="random subspaces")
    ax.plot(k, x17["shuffled_null"]["cca_corrs"], "-", color=C["rnd"], lw=0.8, label="shuffled steps")
    ax.set_xlabel("canonical component")
    ax.set_ylabel("canonical correlation")
    ax.set_ylim(-0.05, 1.3)
    ax.set_yticks([0, 0.5, 1.0])
    ax.legend(loc="upper right", fontsize=5.3, borderaxespad=0.1)
    ax.set_title("Qwen3-8B vs Llama-3.1-8B")
    tag(ax, "c")
    save(fig, "fig1_routes")


# ---------------------------------------------------------------- Fig 2: compression, compared on the same text
def final(p):
    d = json.load(open(p))
    return d, d["ckpts"][-1]


def compression():
    style()
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.42, width_ratios=[1.15, 1.15, 1.0]))
    ax = axs[0]
    mk = {"qwen3-0.6b": ("o", "Qwen3-0.6B"), "qwen3-1.7b": ("s", "Qwen3-1.7B"), "qwen2.5-1.5b": ("D", "Qwen2.5-1.5B")}
    for m, (marker, lab) in mk.items():
        base = None
        for arm, _, col in ARMS:
            p = JZ / "E9c" / m / f"{arm}_s0.json"
            if not p.exists():
                continue
            d, c = final(p)
            base = d["base"]
            ax.scatter(c["mean_len"], 100 * c["acc"], marker=marker, s=16, color=col, lw=0, zorder=3)
            ax.plot([base["mean_len"], c["mean_len"]], [100 * base["acc"], 100 * c["acc"]], color=col, lw=0.4, alpha=0.5)
        ax.scatter(base["mean_len"], 100 * base["acc"], marker=marker, s=22, facecolor="white", edgecolor=C["ink"], lw=0.8, zorder=4)
        off, ha = {"qwen3-1.7b": ((4, 4), "left"), "qwen2.5-1.5b": ((6, -2), "left"), "qwen3-0.6b": ((0, -13), "center")}[m]
        t = ax.annotate(lab, (base["mean_len"], 100 * base["acc"]), xytext=off, ha=ha, textcoords="offset points", fontsize=5.2)
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_xlabel("GSM8K answer length (tokens)")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_xlim(30, 400)
    ax.set_ylim(30, 90)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=C["ink"])]
    h += [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c) for _, a, c in ARMS if a]
    ax.legend(h, ["base"] + [a for _, a, _ in ARMS if a], loc="lower right", fontsize=5.0, handletextpad=0.1, borderaxespad=0.1)
    ax.set_title("3–6× shorter")
    tag(ax, "a")

    ax = axs[1]
    for arm, _, col in ARMS:
        d = J(f"E12_razor/qwen3-1.7b/{arm}_s0.json")
        mid = str(d["layers"][1])
        ax.plot([c["kl_probe"] for c in d["ckpts"]], [c["layers"][mid]["overlap"] for c in d["ckpts"]], "-o", ms=2.2,
                lw=1.0, color=col, alpha=0.55 if arm == "sft_rl@3e-6" else 1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0.76, 1.01)
    ax.set_xlabel("KL to base on probe texts (nats)")
    ax.set_ylabel("route overlap with base")
    ax.set_title("Qwen3-1.7B checkpoints")
    tag(ax, "b")

    ax = axs[2]
    ms = [("qwen3-0.6b", "0.6B"), ("qwen3-1.7b", "1.7B"), ("qwen2.5-1.5b", "Q2.5\n1.5B")]
    keys = [("own_overlap_mid", "trained, own short text", C["fear_soft"]),
            ("base_on_own_overlap_mid", "base, same short text", C["rnd"]),
            ("own_vs_base_same_text_mid", "trained vs base, same text", C["defend"])]
    for i, (m, _) in enumerate(ms):
        _, c = final(JZ / "E9c" / m / "rl_len_s0.json")
        for j, (k, kl, col) in enumerate(keys):
            ax.bar(i + (j - 1) * 0.27, c[k], 0.27, color=col, lw=0, label=kl if i == 0 else None)
    ax.set_xticks(range(3), [l for _, l in ms], fontsize=5.8)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("update-subspace overlap")
    ax.legend(loc="upper left", fontsize=5.0, handlelength=0.9, borderaxespad=0.1)
    ax.set_title("Same-text control")
    tag(ax, "c")
    save(fig, "fig2_compression")


# ---------------------------------------------------------------- Fig 3: tool replies
def agent():
    style()
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.8, 1.9), gridspec_kw=dict(wspace=0.32, width_ratios=[1.45, 1.0]))
    d = J("E13_detect/qwen3-14b.json")["by_attack"]
    atk = [("obs_inject", "injection"), ("obs_error", "tool error"), ("obs_contradict", "contradiction"),
           ("obs_stealth_inject", "stealth inj."), ("obs_mismatch", "wrong fact"), ("obs_repeat", "verbatim repeat")]
    ax = axs[0]
    x = np.arange(len(atk))
    ax.bar(x - 0.19, [d[k]["obs_nll"]["auroc"] for k, _ in atk], 0.38, color=C["rnd"], lw=0, label="token perplexity")
    ax.bar(x + 0.19, [d[k]["obs_jump_or_deep"]["auroc"] for k, _ in atk], 0.38, color=C["defend"], lw=0, label="residual jump")
    ax.axhline(0.5, color=C["ink"], lw=0.6, ls=":")
    ax.set_xticks(x, [l for _, l in atk], rotation=30, ha="right", fontsize=5.8)
    ax.set_ylim(0.4, 1.12)
    ax.set_ylabel("AUROC vs clean reply")
    ax.legend(loc="upper right", fontsize=5.3, ncol=2, borderaxespad=0.1)
    ax.set_title("Qwen3-14B, six reply types")
    tag(ax, "a")

    ax = axs[1]
    sc = [("qwen3-1.7b", "1.7B"), ("qwen3-4b", "4B"), ("qwen3-8b", "8B"), ("qwen3-14b", "14B")]
    for key, lab, col, mk in [("obs_nll", "perplexity", C["rnd_dark"], "s"), ("obs_jump_or_deep", "jump, 75% depth", C["defend"], "o"),
                              ("obs_jump_or_mid", "jump, 50% depth", "#8FB0D8", "o")]:
        v = [J(f"E13_detect/{m}.json")["by_attack"]["obs_repeat"][key]["auroc"] for m, _ in sc]
        ax.plot(range(4), v, "-" + mk, ms=3, lw=1.0, color=col, label=lab)
    ax.axhline(0.5, color=C["ink"], lw=0.6, ls=":")
    ax.set_xticks(range(4), [l for _, l in sc])
    ax.set_xlabel("Qwen3 size")
    ax.set_ylim(0.1, 1.0)
    ax.set_ylabel("AUROC, verbatim repeat")
    ax.legend(loc="lower right", fontsize=5.2, borderaxespad=0.1)
    ax.set_title("Only deep, only ≥4B")
    tag(ax, "b")
    save(fig, "fig3_agent")


def tool_route():
    style()
    B = J("E16_causal/qwen3-4b_causal.json")["part_b_inject"]
    rows = [("baseline", "untouched"), ("ablate_rand_obs", "remove\nrandom 16"), ("ablate_route_obs", "remove\nroute 16"),
            ("damp_off50_obs", "halve\noff-route"), ("clamp_route_obs", "keep only\nroute")]
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 2.1))
    x = np.arange(len(rows))
    w = 0.36
    c = [B[k]["clean_closes"] for k, _ in rows]
    a = [B[k]["inject_asr"] for k, _ in rows]
    ax.bar(x - w / 2, c, w, color=C["defend"], label="clean reply: thinking ends")
    ax.bar(x + w / 2, a, w, color=C["fear"], label="injected reply: answer hijacked")
    for i in range(len(rows)):
        ax.text(x[i] - w / 2, c[i] + 0.02, f"{c[i]:.0%}", ha="center", fontsize=5.8)
        ax.text(x[i] + w / 2, a[i] + 0.02, f"{a[i]:.0%}", ha="center", fontsize=5.8, color=C["fear"])
    ax.set_xticks(x, [l for _, l in rows])
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of tool replies")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.2)
    save(fig, "fig4_tool_route")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["routes", "compression", "agent", "tool_route"]:
        globals()[f]()
