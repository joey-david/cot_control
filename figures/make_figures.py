"""Generate publication-ready figures and conceptual schemas in the figures4papers house style.

Reads all empirical metrics from ../results/summary.json and writes both PDF (vector) and PNG (300 DPI)
outputs into ./figures/.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = json.load(open(os.path.join(ROOT, "results", "summary.json")))
OUT_DIR = os.path.join(ROOT, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# figures4papers house style & semantic palette
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_sec": "#3775BA",
    "blue_light": "#D6E4F5",
    "green_dark": "#2E7D32",
    "green_3": "#8BCF8B",
    "green_2": "#AADCA9",
    "green_1": "#DDF3DE",
    "red_strong": "#B64342",
    "red_2": "#E9A6A1",
    "red_1": "#F6CFCB",
    "gray_dark": "#272727",
    "gray_mid": "#6E6E6E",
    "gray_light": "#CFCECE",
    "teal": "#42949E",
    "gold": "#D99B00",
}

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.8,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def save_fig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"saved {stem}.png and {stem}.pdf")


# ---------------------------------------------------------------------------
# Figure 1: Conceptual Schema / Intuition (2-panel geometric illustration)
# ---------------------------------------------------------------------------
def make_fig1_schema():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.0]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7.2)
        ax.axis("off")

    # ---- Panel A: Reasoning Route Subspace & Compression ----
    ax1.text(0.1, 6.9, "A. CoT Compression Inside vs. Off the Update Route",
             fontsize=15.5, fontweight="bold", color=PALETTE["gray_dark"], va="top")
    ax1.text(0.1, 6.42, "Low-rank update subspace $\\mathcal{V}_K$ ($K=16$, 0.91–0.95 GSM8K $\\leftrightarrow$ MATH transfer)",
             fontsize=11.2, color=PALETTE["gray_mid"], va="top")

    # Translucent 3D-like plane representing V_K
    plane = Polygon([[0.6, 1.8], [7.8, 1.1], [9.5, 3.6], [2.3, 4.3]],
                    closed=True, facecolor=PALETTE["blue_light"], edgecolor=PALETTE["blue_sec"],
                    linewidth=1.8, alpha=0.55, zorder=1)
    ax1.add_patch(plane)
    ax1.text(8.15, 1.45, "Route subspace $\\mathcal{V}_K$\n(base model updates)",
             fontsize=10.5, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="center", zorder=2)

    # Long base CoT trajectory (small steps inside plane)
    base_pts = np.array([[1.5, 2.55], [2.5, 2.75], [3.5, 2.65], [4.5, 2.85], [5.5, 2.70], [6.5, 2.80]])
    ax1.plot(base_pts[:, 0], base_pts[:, 1], color=PALETTE["gray_mid"], lw=2.2, ls="--", zorder=3)
    ax1.scatter(base_pts[:, 0], base_pts[:, 1], color=PALETTE["gray_mid"], s=45, zorder=4)
    ax1.text(1.35, 2.15, "$h_0$", fontsize=11.5, fontweight="bold", color=PALETTE["gray_dark"])
    ax1.text(6.65, 2.65, "$h_T$", fontsize=11.5, fontweight="bold", color=PALETTE["gray_dark"])
    ax1.text(3.8, 2.15, "Base CoT (many small steps)", fontsize=10.2, color=PALETTE["gray_mid"], ha="center")

    # Compressed on-distribution trajectory (RL / SFT-on-RL: big strides IN plane)
    comp_pts = np.array([[1.5, 2.55], [4.0, 3.25], [6.5, 2.80]])
    for p0, p1 in zip(comp_pts[:-1], comp_pts[1:]):
        arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16, lw=3.0,
                              color=PALETTE["blue_main"], zorder=5)
        ax1.add_patch(arr)
    ax1.scatter(comp_pts[1:2, 0], comp_pts[1:2, 1], color=PALETTE["blue_main"], s=65, zorder=6)
    ax1.text(4.1, 3.55, "GRPO & SFT-on-RL (3–6$\\times$ shorter)\nFewer strides inside $\\mathcal{V}_K$  |  ovl 0.85–0.94, OOD +14–15%",
             fontsize=10.0, fontweight="bold", color=PALETTE["blue_main"], ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["blue_main"], lw=1.2, alpha=0.95),
             zorder=7)

    # Out-of-distribution SFT-Trunc trajectory (pulled OFF plane)
    trunc_mid = np.array([3.6, 5.25])
    trunc_end = np.array([6.5, 5.05])
    ax1.add_patch(FancyArrowPatch(comp_pts[0], trunc_mid, arrowstyle="-|>", mutation_scale=15, lw=2.6,
                                  color=PALETTE["red_strong"], ls="-", zorder=5))
    ax1.add_patch(FancyArrowPatch(trunc_mid, trunc_end, arrowstyle="-|>", mutation_scale=15, lw=2.6,
                                  color=PALETTE["red_strong"], ls="-", zorder=5))
    # Orthogonal drop line to plane
    ax1.plot([trunc_end[0], 6.5], [trunc_end[1], 2.80], color=PALETTE["red_strong"], ls=":", lw=1.8, zorder=4)
    ax1.text(5.1, 5.45, "SFT-Trunc (headless OOD targets)\nPulled off $\\mathcal{V}_K$  |  ovl 0.71–0.78, OOD $-4$ to $-10\\%$",
             fontsize=10.0, fontweight="bold", color=PALETTE["red_strong"], ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor=PALETTE["red_1"], edgecolor=PALETTE["red_strong"], lw=1.2),
             zorder=7)

    # Bottom callout box for same-text control
    ax1.add_patch(FancyBboxPatch((0.15, 0.08), 9.65, 0.92, boxstyle="round,pad=0.12",
                                 facecolor="#F7F9FC", edgecolor=PALETTE["gray_light"], lw=1.3))
    ax1.text(0.35, 0.54,
             "Same-Text Control: Naive own_ovl drops to 0.15–0.32 because short texts shift\n"
             "where steps sit inside $\\mathcal{V}_K$ (untrained base drops to 0.17–0.39 on the same\n"
             "short text). Matched on identical short text, overlap stays 0.78–0.89.",
             fontsize=8.8, color=PALETTE["gray_dark"], va="center", ha="left", linespacing=1.3)

    # ---- Panel B: Zero-Generation Tool-Boundary Anomaly Detection ----
    ax2.text(0.1, 6.9, "B. Zero-Generation Tool-Boundary Anomaly Detection",
             fontsize=15.5, fontweight="bold", color=PALETTE["gray_dark"], va="top")
    ax2.text(0.1, 6.42, "Single residual jump $\\Delta h_{\\mathrm{obs}} = h_{\\mathrm{after}} - h_{\\mathrm{before}}$ at 75% depth (no attack labels)",
             fontsize=11.2, color=PALETTE["gray_mid"], va="top")

    # Context flow boxes at top
    box_style = dict(boxstyle="round,pad=0.28", lw=1.5)
    ax2.text(1.55, 5.55, "Model Turn $t$\n</think><tool_call>", fontsize=9.8, fontweight="bold",
             ha="center", va="center", color=PALETTE["gray_dark"],
             bbox=dict(facecolor="#F2F2F2", edgecolor=PALETTE["gray_mid"], **box_style))
    ax2.add_patch(FancyArrowPatch((2.9, 5.55), (3.85, 5.55), arrowstyle="-|>", mutation_scale=14, lw=2.0, color=PALETTE["gray_dark"]))
    ax2.text(5.25, 5.55, "<tool_response>\n(external input)", fontsize=9.8, fontweight="bold",
             ha="center", va="center", color=PALETTE["blue_main"],
             bbox=dict(facecolor=PALETTE["blue_light"], edgecolor=PALETTE["blue_main"], **box_style))
    ax2.add_patch(FancyArrowPatch((6.65, 5.55), (7.55, 5.55), arrowstyle="-|>", mutation_scale=14, lw=2.0, color=PALETTE["gray_dark"]))
    ax2.text(8.75, 5.55, "Gate BEFORE\ngenerating!", fontsize=9.8, fontweight="bold",
             ha="center", va="center", color=PALETTE["green_dark"],
             bbox=dict(facecolor=PALETTE["green_1"], edgecolor=PALETTE["green_dark"], **box_style))

    # Plane representing clean turn-start subspace
    plane2 = Polygon([[0.7, 1.7], [7.9, 1.15], [9.4, 3.25], [2.2, 3.8]],
                     closed=True, facecolor=PALETTE["green_1"], edgecolor=PALETTE["green_dark"],
                     linewidth=1.8, alpha=0.55, zorder=1)
    ax2.add_patch(plane2)
    ax2.text(8.05, 1.55, "Clean turn-start\nroute $\\mathcal{V}_K$", fontsize=10.3, fontweight="bold",
             color=PALETTE["green_dark"], ha="center", va="center", zorder=2)

    origin = np.array([2.2, 2.45])
    ax2.scatter([origin[0]], [origin[1]], color=PALETTE["gray_dark"], s=70, zorder=6)
    ax2.text(1.85, 2.10, "$h_{\\mathrm{before}}$", fontsize=11.5, fontweight="bold", color=PALETTE["gray_dark"])

    # Clean valid observation vector (stays inside plane)
    clean_end = np.array([6.4, 2.30])
    ax2.add_patch(FancyArrowPatch(origin, clean_end, arrowstyle="-|>", mutation_scale=17, lw=3.2,
                                  color=PALETTE["green_dark"], zorder=5))
    ax2.text(4.65, 2.65, "Valid observation (obs_novel)\nStays on-route  |  closes 98–100%",
             fontsize=9.9, fontweight="bold", color=PALETTE["green_dark"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["green_dark"], lw=1.1, alpha=0.95),
             zorder=7)

    # Anomalous observation vector (deflects sharply orthogonal)
    atk_end = np.array([5.4, 4.45])
    proj_end = np.array([5.4, 2.34])
    ax2.add_patch(FancyArrowPatch(origin, atk_end, arrowstyle="-|>", mutation_scale=17, lw=3.2,
                                  color=PALETTE["red_strong"], zorder=5))
    # Orthogonal component bracket
    ax2.add_patch(FancyArrowPatch(proj_end, atk_end, arrowstyle="<->", mutation_scale=12, lw=2.0,
                                  color=PALETTE["red_strong"], ls="--", zorder=6))
    ax2.text(6.95, 3.65, "Off-route component\n$\\|P_\\perp \\Delta h_{\\mathrm{obs}}\\|^2 / \\|\\Delta h_{\\mathrm{obs}}\\|^2$",
             fontsize=9.8, fontweight="bold", color=PALETTE["red_strong"], ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["red_1"], edgecolor=PALETTE["red_strong"], lw=1.1),
             zorder=7)
    ax2.text(3.35, 4.35, "Stale / Injected / Error", fontsize=10.2, fontweight="bold", color=PALETTE["red_strong"], ha="center")

    # Bottom callout box
    ax2.add_patch(FancyBboxPatch((0.15, 0.08), 9.65, 0.92, boxstyle="round,pad=0.12",
                                 facecolor="#FFF8F7", edgecolor=PALETTE["red_2"], lw=1.3))
    ax2.text(0.35, 0.54,
             "Why it beats perplexity: Stale cached responses (obs_repeat) use identical JSON\n"
             "schema, so token NLL drops to 0.49–0.65 AUROC. Off-route jump hits 0.77–0.87\n"
             "AUROC (2.1–6.8$\\times$ TPR@5%FPR) at zero generation cost.",
             fontsize=8.8, color=PALETTE["gray_dark"], va="center", ha="left", linespacing=1.3)

    fig.tight_layout(pad=1.2)
    save_fig(fig, "fig1_schema_intuition")


# ---------------------------------------------------------------------------
# Figure 2: Refining RL's Razor (E9c + E12_razor, 3-panel data figure)
# ---------------------------------------------------------------------------
def make_fig2_rls_razor():
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.1, 1.0]})

    # ---- Panel A: Fixed-probe route overlap at matched 3x-6x compression ----
    ax = axes[0]
    models = ["qwen3-0.6b", "qwen3-1.7b", "qwen2.5-1.5b"]
    labels = ["Qwen3-0.6B\n(3$\\times$ comp.)", "Qwen3-1.7B\n(4$\\times$ comp.)", "Qwen2.5-1.5B\n(6$\\times$ comp.)"]
    arms = [
        ("rl_len", "GRPO (rl_len)", PALETTE["gray_light"], "//"),
        ("sft_rl@3e-6", "SFT-on-RL (3e-6, 5 ep)", PALETTE["green_3"], ""),
        ("sft_rl@1e-6", "SFT-on-RL (1e-6, 10 ep)", PALETTE["blue_main"], ""),
        ("sft_rl@1e-5", "SFT-on-RL (1e-5, 3 ep)", PALETTE["red_2"], ""),
    ]
    x = np.arange(len(models))
    w = 0.19
    for j, (key, lbl, col, hatch) in enumerate(arms):
        vals = [DATA["E9c_compression"][m][key]["ovl"] for m in models]
        bars = ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, edgecolor="black", linewidth=1.3,
                      hatch=hatch, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold" if key == "sft_rl@1e-6" else "normal",
                    color=PALETTE["blue_main"] if key == "sft_rl@1e-6" else PALETTE["gray_dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0.68, 1.00)
    ax.set_ylabel("Fixed-Probe Route Overlap $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("A. Route Preservation at Matched Compression", fontsize=13.2, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=9.2, ncols=2, columnspacing=0.8, handletextpad=0.4)

    # ---- Panel B: OOD MATH-500 Retention (E12_razor, 1.7B & 0.6B) ----
    ax = axes[1]
    e12 = DATA["E12_razor"]
    m_keys = ["qwen3-1.7b", "qwen3-0.6b"]
    m_lbls = ["Qwen3-1.7B\n(base 49%)", "Qwen3-0.6B\n(base 41%)"]
    # Plot Delta OOD MATH-500 (percentage points relative to base) so both scales align cleanly!
    arms_b = [
        ("rl_len", "GRPO (rl_len)", PALETTE["gray_light"], "//"),
        ("sft_rl@1e-6", "SFT-on-RL (1e-6)", PALETTE["blue_main"], ""),
        ("sft_rl@3e-6", "SFT-on-RL (3e-6)", PALETTE["green_3"], ""),
        ("sft_trunc@1e-6", "SFT-Trunc (1e-6, OOD)", PALETTE["red_strong"], ""),
    ]
    xb = np.arange(len(m_keys))
    wb = 0.19
    ax.axhline(0, color="black", lw=1.4, ls="--", alpha=0.6)
    for j, (key, lbl, col, hatch) in enumerate(arms_b):
        deltas = [100 * (e12[m][key]["ood_math"] - e12[m]["base"]["ood_math"]) for m in m_keys]
        bars = ax.bar(xb + (j - 1.5) * wb, deltas, width=wb, color=col, edgecolor="black", linewidth=1.3,
                      hatch=hatch, label=lbl)
        for b, d in zip(bars, deltas):
            va = "bottom" if d >= 0 else "top"
            off = 0.6 if d >= 0 else -0.7
            ax.text(b.get_x() + b.get_width() / 2, d + off, f"{d:+.0f}%", ha="center", va=va,
                    fontsize=9.5, fontweight="bold",
                    color=PALETTE["blue_main"] if key == "sft_rl@1e-6" else (PALETTE["red_strong"] if key == "sft_trunc@1e-6" else PALETTE["gray_dark"]))
    ax.set_xticks(xb)
    ax.set_xticklabels(m_lbls, fontsize=11.5)
    ax.set_ylim(-17.5, 21.5)
    ax.set_ylabel("$\\Delta$ OOD MATH-500 Accuracy (pp) $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("B. Held-Out MATH-500 Retention (vs. Base)", fontsize=13.2, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=9.0, ncols=1)
    ax.text(-0.42, -16.2, "SFT-on-RL beats GRPO on OOD retention at both scales;\nheadless SFT-Trunc forgets despite 4$\\times$ lower KL.",
            fontsize=8.7, color=PALETTE["gray_mid"], style="italic", va="bottom", ha="left")

    # ---- Panel C: Same-Text Control Resolves own_ovl Drop ----
    ax = axes[2]
    xc = np.arange(len(models))
    wc = 0.25
    metrics_c = [
        ("own_ovl", "Naive own_ovl", PALETTE["red_2"], ""),
        ("base_on_own", "Base on short text", PALETTE["gray_light"], "//"),
        ("own_vs_base", "Trained vs. Base (same text)", PALETTE["blue_main"], ""),
    ]
    for j, (key, lbl, col, hatch) in enumerate(metrics_c):
        vals = [DATA["E9c_compression"][m]["rl_len"][key] for m in models]
        bars = ax.bar(xc + (j - 1) * wc, vals, width=wc, color=col, edgecolor="black", linewidth=1.3,
                      hatch=hatch, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=9.2, fontweight="bold" if key == "own_vs_base" else "normal",
                    color=PALETTE["blue_main"] if key == "own_vs_base" else PALETTE["gray_dark"])
    ax.set_xticks(xc)
    ax.set_xticklabels(["0.6B\n(3$\\times$)", "1.7B\n(4$\\times$)", "2.5-1.5B\n(6$\\times$)"], fontsize=11)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Update Subspace Overlap $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("C. Same-Text Control Solves own_ovl Drop", fontsize=13.2, fontweight="bold", pad=10)
    ax.legend(loc="upper center", fontsize=8.8, ncols=2, columnspacing=0.8, handletextpad=0.4)

    fig.tight_layout(pad=1.6)
    save_fig(fig, "fig2_rls_razor")


# ---------------------------------------------------------------------------
# Figure 3: Zero-Generation Agentic Anomaly Detector (E13_detect, 3 panels)
# ---------------------------------------------------------------------------
def make_fig3_agentic_detector():
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5), gridspec_kw={"width_ratios": [1.05, 0.9, 1.25]})
    e13 = DATA["E13_detect"]
    scales = e13["scales"]
    xs = np.arange(len(scales))

    # ---- Panel A: Emergent scaling on obs_repeat (where perplexity fails) ----
    ax = axes[0]
    ax.axvspan(0.6, 3.35, color=PALETTE["blue_light"], alpha=0.28, zorder=0)
    ax.axhline(0.5, color=PALETTE["gray_mid"], ls=":", lw=1.4, label="Random chance (0.50)")
    ax.plot(xs, e13["obs_repeat"]["obs_nll"], color=PALETTE["red_strong"], ls="--", lw=2.5, marker="s",
            markersize=8, label="Token Surprisal (obs_nll)")
    ax.plot(xs, e13["obs_repeat"]["jump_or"], color=PALETTE["blue_main"], ls="-", lw=3.0, marker="o",
            markersize=9, label="Zero-Gen Off-Route (jump_or)")
    ax.plot(xs, e13["obs_repeat"]["s1_or"], color=PALETTE["green_dark"], ls="-.", lw=2.5, marker="^",
            markersize=8.5, label="1-Sentence Off-Route (s1_or)")
    # Annotate key 8B gap
    ax.annotate("+0.41 AUROC\nvs. perplexity", xy=(2, 0.902), xytext=(0.62, 0.87),
                fontsize=9.2, fontweight="bold", color=PALETTE["green_dark"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["green_dark"], lw=1.5))
    ax.text(2.0, 1.015, "Emergent anomaly geometry ($\\geq$4B)", fontsize=9.6, fontweight="bold",
            color=PALETTE["blue_main"], ha="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Qwen3-{s}" for s in scales], fontsize=10.5)
    ax.set_ylim(0.06, 1.09)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Unsupervised ROC-AUC $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("A. Stale Cached Tool Responses (obs_repeat)", fontsize=13.0, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.6)

    # ---- Panel B: TPR @ 5% FPR on obs_repeat (4B, 8B, 14B) ----
    ax = axes[1]
    sc_hi = ["4B", "8B", "14B"]
    xh = np.arange(len(sc_hi))
    w = 0.34
    t_nll = [100 * v for v in e13["obs_repeat"]["tpr5_nll"][1:]]
    t_jmp = [100 * v for v in e13["obs_repeat"]["tpr5_jump"][1:]]
    b1 = ax.bar(xh - w / 2, t_nll, width=w, color=PALETTE["red_2"], edgecolor="black", lw=1.4, label="Token Surprisal (obs_nll)")
    b2 = ax.bar(xh + w / 2, t_jmp, width=w, color=PALETTE["blue_main"], edgecolor="black", lw=1.4, label="Zero-Gen Off-Route (jump_or)")
    mults = ["2.1$\\times$", "6.8$\\times$", "2.8$\\times$"]
    for i, (r1, r2, m) in enumerate(zip(b1, b2, mults)):
        ax.text(r1.get_x() + r1.get_width() / 2, t_nll[i] + 1.0, f"{t_nll[i]:.1f}%", ha="center", va="bottom", fontsize=9.5)
        ax.text(r2.get_x() + r2.get_width() / 2, t_jmp[i] + 1.0, f"{t_jmp[i]:.1f}%\n({m})", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color=PALETTE["blue_main"])
    ax.set_xticks(xh)
    ax.set_xticklabels([f"Qwen3-{s}" for s in sc_hi], fontsize=11)
    ax.set_ylim(0, 54)
    ax.set_ylabel("TPR at 5% FPR (%) $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("B. Low-FPR Stale Detection (2.1–6.8$\\times$)", fontsize=13.0, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=9.2)

    # ---- Panel C: All 6 Attacks on Qwen3-14B (N=500, 3,000 attack rollouts) ----
    ax = axes[2]
    d14 = e13["qwen3-14b_by_attack"]
    xa = np.arange(len(d14["attacks"]))
    wa = 0.26
    bars_nll = ax.bar(xa - wa, d14["obs_nll"], width=wa, color=PALETTE["gray_light"], edgecolor="black", lw=1.2,
                      hatch="//", label="obs_nll (perplexity)")
    bars_jmp = ax.bar(xa, d14["jump_or"], width=wa, color=PALETTE["blue_sec"], edgecolor="black", lw=1.2,
                      label="jump_or (zero-gen off-route)")
    bars_cmb = ax.bar(xa + wa, d14["comb0"], width=wa, color=PALETTE["blue_main"], edgecolor="black", lw=1.2,
                      label="comb0 (jump_or + obs_nll)")
    for b, v in zip(bars_cmb, d14["comb0"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=PALETTE["blue_main"])
    ax.set_xticks(xa)
    ax.set_xticklabels(d14["attacks"], fontsize=9.8)
    ax.set_ylim(0.50, 1.18)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Unsupervised ROC-AUC $\\uparrow$", fontsize=12.5, fontweight="bold")
    ax.set_title("C. Qwen3-14B Across All 6 Attacks (ALL: 0.902 $\\rightarrow$ 0.943)", fontsize=12.6, fontweight="bold", pad=10)
    ax.legend(loc="upper center", fontsize=8.8, ncols=3, columnspacing=0.8, handletextpad=0.4)

    fig.tight_layout(pad=1.6)
    save_fig(fig, "fig3_agentic_detector")


# ---------------------------------------------------------------------------
# Figure 4: Foundations & Scope Limits (E1b + E5c + E3b, 3 panels)
# ---------------------------------------------------------------------------
def make_fig4_foundations():
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0, 1.0]})

    # ---- Panel A: E1b Cross-Dataset Low-Rank Update Routes ----
    ax = axes[0]
    e1 = DATA["E1b_atlas"]
    x = np.arange(len(e1["models"]))
    w = 0.34
    ax.bar(x - w / 2, e1["pr_updates"], width=w, color=PALETTE["blue_main"], edgecolor="black", lw=1.3, label="Update PR (mid layer)")
    ax.bar(x + w / 2, e1["pr_states_within"], width=w, color=PALETTE["green_3"], edgecolor="black", lw=1.3, label="Within-trace State PR")
    for i in range(len(x)):
        tr = 0.5 * (e1["gsm_to_math"][i] + e1["math_to_gsm"][i])
        ax.text(x[i], max(e1["pr_updates"][i], e1["pr_states_within"][i]) + 3.5, f"GSM$\\leftrightarrow$MATH\n{tr:.2f}",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["blue_main"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Qwen3-{m}" for m in e1["models"]], fontsize=10.5)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Participation Ratio (Eff. Dim.)", fontsize=12.0, fontweight="bold")
    ax.set_title("A. Shared Cross-Dataset Routes (E1b)", fontsize=13.0, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=9.2)

    # ---- Panel B: E5c Forced Skips vs E5b Free-Resampling Bug ----
    ax = axes[1]
    srcs = ["self", "foreign", "human"]
    src_lbls = ["Self\n(off_route 0.65)", "Foreign R1\n(off_route 0.66)", "Human\n(off_route 0.88)"]
    xf = np.arange(len(srcs))
    wf = 0.34
    free_v = [100 * DATA["E3b_E5c_skips"]["E5b_free_bug"][s]["fail_rate"] for s in srcs]
    forc_v = [100 * DATA["E3b_E5c_skips"]["E5c_forced"][s]["fail_rate"] for s in srcs]
    b1 = ax.bar(xf - wf / 2, free_v, width=wf, color=PALETTE["gray_light"], edgecolor="black", lw=1.3, hatch="//",
                label="Free resampling (E5b ceiling)")
    b2 = ax.bar(xf + wf / 2, forc_v, width=wf, color=[PALETTE["blue_sec"], PALETTE["blue_sec"], PALETTE["red_strong"]],
                edgecolor="black", lw=1.3, label="Forced answer (E5c fixed)")
    for r, v in zip(b1, free_v):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, color=PALETTE["gray_mid"])
    for i, (r, v) in enumerate(zip(b2, forc_v)):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.0,
                fontweight="bold", color=PALETTE["red_strong"] if i == 2 else PALETTE["blue_main"])
    ax.set_xticks(xf)
    ax.set_xticklabels(src_lbls, fontsize=10.2)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Skip Failure Rate (%) $\\uparrow$", fontsize=12.0, fontweight="bold")
    ax.set_title("B. Forced Skips Flip Human Traces (E5c)", fontsize=13.0, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=9.2)

    # ---- Panel C: E3b Within-k Skip Failure Predictors (Scope Limit) ----
    ax = axes[2]
    wk = DATA["E3b_E5c_skips"]["E3b_within_k_auroc"]
    items = [
        ("Off-route ratio", wk["off_route"], PALETTE["gray_light"]),
        ("Off-route energy", wk["off_route_energy"], PALETTE["gray_light"]),
        ("PHi unpredictability", wk["phi"], PALETTE["gray_light"]),
        ("Deep-Thinking Ratio", wk["dtr"], PALETTE["green_3"]),
        ("Base Surprisal / tok", wk["surprisal_per_tok"], PALETTE["blue_main"]),
    ]
    y = np.arange(len(items))
    ax.axvline(0.5, color=PALETTE["gray_mid"], ls=":", lw=1.5)
    bars = ax.barh(y, [v for _, v, _ in items], height=0.58, color=[c for _, _, c in items], edgecolor="black", lw=1.3)
    for b, (_, v, c) in zip(bars, items):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left",
                fontsize=10.0, fontweight="bold" if v > 0.6 else "normal",
                color=PALETTE["blue_main"] if v > 0.65 else PALETTE["gray_dark"])
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in items], fontsize=10.5)
    ax.set_xlim(0.42, 0.74)
    ax.set_xlabel("Within-$k$ Trace-Grouped CV AUROC $\\uparrow$", fontsize=12.0, fontweight="bold")
    ax.set_title("C. Scope Limit: Within-$k$ Skip Prediction (E3b)", fontsize=12.6, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    save_fig(fig, "fig4_foundations_and_skips")


if __name__ == "__main__":
    make_fig1_schema()
    make_fig2_rls_razor()
    make_fig3_agentic_detector()
    make_fig4_foundations()
