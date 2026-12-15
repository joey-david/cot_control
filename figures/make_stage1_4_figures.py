"""Generate publication-quality figures4papers figures for Stages 1-4 (Qwen3 + OLMo-3)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
RES = _ROOT / "results"
OUT = _ROOT / "report" / "figures"

C = dict(
    blue="#1F5A9E",
    blue_soft="#D9E5F3",
    red="#B83A3A",
    red_soft="#F3D3D0",
    green="#3F8E47",
    gold="#D99A1E",
    purple="#7B52AB",
    teal="#1E8A8A",
    rnd="#B9BCC2",
    grey="#6B6F76",
    ink="#1E1F22",
)

DOM_LABELS = {
    "format": "Format\n(no commas)",
    "concept_suppress": "Concept\nsuppress",
    "hint_resist": "Hint\nresist",
    "ctx_override": "Context\noverride",
    "early_exit": "Early\nexit",
}
DOM_SHORT = {
    "format": "Format",
    "concept_suppress": "Concept",
    "hint_resist": "Hint",
    "ctx_override": "CtxOv",
    "early_exit": "Exit",
}


def setup_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.9,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["ink"],
        "axes.labelcolor": C["ink"],
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "legend.frameon": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def tag(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="right", color=C["ink"])


def save_fig(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT / name}.[pdf|png]")


S1_MODELS = [
    ("Qwen3-8B", "qwen3-8b", "a", "o"),
    ("OLMo-3-7B-Think", "olmo3-7b-think", "b", "s"),
    ("Qwen3-32B", "qwen3-32b", "c", "^"),
]
S1_SETS = [
    ("Control-sel. 32", "selective_ratio_32", C["blue"]),
    ("Raw top-32", "raw_32", C["gold"]),
    ("General-32", "general_32", C["red"]),
    ("Imp.-matched 32", "importance_matched_32", C["grey"]),
    ("Random-32", "random_32", C["rnd"]),
]


def _s1_json():
    return {k: json.load(open(RES / f"stage1_selectivity/{k}_selectivity_v2.json")) for _, k, _, _ in S1_MODELS}


def _panel_selectivity(ax, col, mlbl, mkey, d, z):
    """Usual importance I_base vs control importance I_ctrl for every head (log-log)."""
    I_b = np.maximum(z["I_base"], 1e-3)
    I_c = np.maximum(z["I_ctrl"], 1e-3)
    sel_set = set(tuple(x) for x in d["heads"]["selective_ratio_32"])
    gen_set = set(tuple(x) for x in d["heads"]["general_32"])

    L_n, H_n = I_b.shape
    bx, by, sx, sy, gx, gy = [], [], [], [], [], []
    for L in range(L_n):
        for h in range(H_n):
            pt = (L, h)
            if pt in sel_set:
                sx.append(I_b[L, h]); sy.append(I_c[L, h])
            elif pt in gen_set:
                gx.append(I_b[L, h]); gy.append(I_c[L, h])
            else:
                bx.append(I_b[L, h]); by.append(I_c[L, h])

    ax.scatter(bx, by, s=7, color=C["rnd"], alpha=0.45, edgecolors="none", rasterized=True, label="All other heads")
    ax.scatter(gx, gy, s=22, marker="^", color=C["red"], alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3, label="General-32 (top normal)")
    ax.scatter(sx, sy, s=26, marker="o", color=C["blue"], alpha=0.92, edgecolors="white", linewidths=0.35, zorder=4, label="Control-selective 32")

    lo_lim, hi_x, hi_y = 0.04, 120.0, 280.0
    diag = np.logspace(np.log10(lo_lim), np.log10(hi_x), 60)
    ax.plot(diag, diag, ls="--", lw=0.8, color=C["grey"], zorder=1)
    ax.axvline(1.0, ls=":", lw=0.65, color=C["grey"], alpha=0.7, zorder=1)
    ax.axhline(1.0, ls=":", lw=0.65, color=C["grey"], alpha=0.7, zorder=1)

    # Annotate top-2 highest-ratio heads cleanly in empty whitespace
    top_heads = sorted(list(sel_set), key=lambda lh: z["S_ratio"][lh[0], lh[1]], reverse=True)[:2]
    offset_map = {
        "qwen3-8b": [(8, 8), (-42, 6)],
        "olmo3-7b-think": [(10, 2), (-44, 10)],
        "qwen3-32b": [(-36, -16), (12, -2)],
    }
    for (L, h), (dx, dy) in zip(top_heads, offset_map[mkey]):
        ax.annotate(
            f"L{L}H{h}",
            xy=(I_b[L, h], I_c[L, h]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            fontweight="bold",
            color=C["blue"],
            arrowprops=dict(arrowstyle="-", color=C["blue"], lw=0.6, shrinkA=1, shrinkB=2),
            zorder=5,
        )

    ratio = float(np.mean(sy) / max(np.mean(sx), 1e-6))
    pct = 100.0 * 32.0 / (L_n * H_n)
    ax.text(
        0.035, 0.96,
        f"Sel-32 ({pct:.1f}% of heads)\nMean $I_{{\\mathrm{{base}}}}={np.mean(sx):.2f}$, ratio ${ratio:.1f}\\times$",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.6,
        color=C["blue"], bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C["blue_soft"], lw=0.7, alpha=0.95),
        zorder=6,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo_lim, hi_x)
    ax.set_ylim(lo_lim, hi_y)
    ax.set_xlabel("Usual importance in math & prose ($I_{\\mathrm{base}}$)")
    if col == 0:
        ax.set_ylabel("Control-rule importance ($I_{\\mathrm{ctrl}}$)")
    ax.set_title(mlbl)
    if col == 2:
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=6.5, markerscale=1.0)


def _panel_necessity(ax, jdata):
    """Held-out necessity (bars) and sufficiency (diamonds) of each 32-head set."""
    models, set_specs = S1_MODELS, S1_SETS
    x_m = np.arange(len(models))
    w = 0.155
    for si, (slbl, skey, scol) in enumerate(set_specs):
        necs = [jdata[mk]["double_dissociation_summary"][skey]["mean_ctrl_nec_frac"] * 100.0 for _, mk, _, _ in models]
        suffs = [jdata[mk]["double_dissociation_summary"][skey]["mean_ctrl_suff_frac"] * 100.0 for _, mk, _, _ in models]
        pos = x_m + (si - (len(set_specs) - 1) / 2.0) * w
        ax.bar(pos, necs, w, color=scol, label=slbl, edgecolor="white", lw=0.4)
        ax.scatter(pos, suffs, s=16, marker="D", facecolor="white", edgecolor=C["ink"], linewidths=0.7, zorder=4,
                   label="Sufficiency ($\\diamond$)" if si == 0 else None)
    ax.axhline(0.0, color=C["ink"], lw=0.65)
    ax.set_xticks(x_m)
    ax.set_xticklabels(["Qwen3-8B", "OLMo-3-7B", "Qwen3-32B"])
    ax.set_ylabel("Held-out control effect (%)\n(bars = necessity, $\\diamond$ = sufficiency)")
    ax.set_ylim(-8, 72)
    ax.set_title("Held-out control effect (disjoint $N{=}48$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=0.9, handlelength=1.1, fontsize=6.6)


def _panel_collateral(ax, jdata):
    """Held-out math KL when each 32-head set is ablated."""
    models, set_specs = S1_MODELS, S1_SETS
    x_m = np.arange(len(models))
    w = 0.155
    for si, (slbl, skey, scol) in enumerate(set_specs):
        kls = [jdata[mk]["base_damage"][skey]["obj_math"]["kl_mean"] for _, mk, _, _ in models]
        lo_e = [max(1e-5, k - jdata[mk]["base_damage"][skey]["obj_math"]["kl_ci95"][0]) for k, (_, mk, _, _) in zip(kls, models)]
        hi_e = [max(1e-5, jdata[mk]["base_damage"][skey]["obj_math"]["kl_ci95"][1] - k) for k, (_, mk, _, _) in zip(kls, models)]
        pos = x_m + (si - (len(set_specs) - 1) / 2.0) * w
        ax.bar(pos, kls, w, color=scol, edgecolor="white", lw=0.4)
        ax.errorbar(pos, kls, yerr=[lo_e, hi_e], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.4, zorder=4)
    # Annotate fold reduction vs raw_32 cleanly ABOVE upper CI cap
    for mi, (_, mk, _, _) in enumerate(models):
        bd_sel = jdata[mk]["base_damage"]["selective_ratio_32"]["obj_math"]
        k_sel = bd_sel["kl_mean"]
        k_hi = bd_sel["kl_ci95"][1]
        k_raw = jdata[mk]["base_damage"]["raw_32"]["obj_math"]["kl_mean"]
        fold = k_raw / max(k_sel, 1e-6)
        pos_sel = mi + (0 - (len(set_specs) - 1) / 2.0) * w
        ax.text(pos_sel, k_hi * 1.45, f"{fold:.0f}×\nless", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C["blue"])
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 15.0)
    ax.set_xticks(x_m)
    ax.set_xticklabels(["Qwen3-8B", "OLMo-3-7B", "Qwen3-32B"])
    ax.set_ylabel("Held-out math ablation KL (log)")
    ax.set_title("Collateral damage to ordinary math")
    ax.legend(handles=[mpl.patches.Patch(color=c, label=l) for l, _, c in set_specs],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=0.9, handlelength=1.1, fontsize=6.6)


def _panel_domain_split(ax, jdata):
    """Necessity per control domain: 3-model mean bars with per-model markers."""
    models = S1_MODELS
    dom_order = ["format", "concept_suppress", "hint_resist", "early_exit", "ctx_override"]
    dom_lbls = ["Format", "Concept", "Hint\nresist", "Early\nexit", "Factual\noverride"]
    x_d = np.arange(len(dom_order))
    w_d = 0.26
    for ci, (clbl, ckey, ccol) in enumerate([
        ("Control-sel. 32", "selective_ratio_32", C["blue"]),
        ("General-32", "general_32", C["red"]),
        ("Imp.-matched 32", "importance_matched_32", C["grey"]),
    ]):
        means = []
        for dom in dom_order:
            vals = [jdata[mk]["ctrl_causal"][ckey][dom]["nec_frac_rom"] * 100.0 for _, mk, _, _ in models]
            means.append(float(np.mean(vals)))
        pos = x_d + (ci - 1) * w_d
        ax.bar(pos, means, w_d, color=ccol, alpha=0.82, edgecolor="white", lw=0.4, label=clbl)
        for mi, (mlbl, mk, _, mshape) in enumerate(models):
            mvals = [jdata[mk]["ctrl_causal"][ckey][dom]["nec_frac_rom"] * 100.0 for dom in dom_order]
            ax.scatter(pos + (mi - 1) * 0.045, mvals, s=14, marker=mshape, facecolor="white", edgecolor=C["ink"], linewidths=0.6, zorder=4)
    # Add mini legend for model shapes
    for mlbl, _, _, mshape in models:
        ax.scatter([], [], s=16, marker=mshape, facecolor="white", edgecolor=C["ink"], linewidths=0.7, label=mlbl.replace("-Think", ""))
    ax.axvline(3.5, color=C["grey"], ls="--", lw=0.9)
    ax.axhline(0.0, color=C["ink"], lw=0.65)
    ax.text(1.5, 104, "CoT self-control", ha="center", va="top", fontsize=6.9, fontweight="bold", color=C["blue"])
    ax.text(4.0, 104, "Factual", ha="center", va="top", fontsize=6.9, fontweight="bold", color=C["red"])
    ax.set_xticks(x_d)
    ax.set_xticklabels(dom_lbls, fontsize=7.0)
    ax.set_ylim(-52, 112)
    ax.set_ylabel("Held-out necessity (%)")
    ax.set_title("Functional split across 5 tasks (3 models)")
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.0, columnspacing=0.6, handletextpad=0.3)


def _panel_steer(ax):
    """Free-generation format compliance when steering fixed 32-head sets."""
    st_q8 = json.load(open(RES / "stage1_selectivity/qwen3-8b_selectivity_steer.json"))["steer"]
    st_o7 = json.load(open(RES / "stage1_selectivity/olmo3-7b-think_selectivity_steer.json"))["steer"]
    st_q32 = json.load(open(RES / "stage1_selectivity/qwen3-32b_selectivity_steer.json"))["steer"]
    m_specs = [
        ("Qwen3-8B\n($N{=}96, \\beta{=}4$)", st_q8, "selratio32_b4", "imp_matched32_b4", "general32_b4"),
        ("OLMo-3-7B\n($N{=}96, \\beta{=}6$)", st_o7, "selratio32_b6", "imp_matched32_b6", "general32_b6"),
        ("Qwen3-32B\n($N{=}64, \\beta{=}4$)", st_q32, "selratio32_b4", "imp_matched32_b4", "general32_b4"),
    ]
    x = np.arange(len(m_specs))
    w = 0.19
    bar_defs = [
        ("Natural ($\\beta{=}0$)", lambda s, _sr, _im, _ge: s["natural_b0"]["format"], C["rnd"]),
        ("Imp.-matched 32", lambda s, _sr, im, _ge: s[im]["format"], C["grey"]),
        ("General-32", lambda s, _sr, _im, ge: s[ge]["format"], C["red"]),
        ("Control-sel. 32", lambda s, sr, _im, _ge: s[sr]["format"], C["blue"]),
    ]
    for ci, (lbl, getter, col) in enumerate(bar_defs):
        vals, lo_e, hi_e = [], [], []
        for _ml, st, sr, im, ge in m_specs:
            row = getter(st, sr, im, ge)
            v = row["comply"] * 100.0
            c95 = row["comply_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - c95[0] * 100.0))
            hi_e.append(max(0.0, c95[1] * 100.0 - v))
        pos = x + (ci - 1.5) * w
        ax.bar(pos, vals, w, color=col, label=lbl, edgecolor="white", lw=0.4)
        ax.errorbar(pos, vals, yerr=[lo_e, hi_e], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.5, zorder=4)
        for px, v in zip(pos, vals):
            if v < 0.5:
                ax.text(px, 2.0, "0%", ha="center", va="bottom", fontsize=6.0, color=C["grey"])
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in m_specs], fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Format compliance (%)")
    ax.set_title("Free-gen steering with fixed 32-head sets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=0.9, handlelength=1.1, fontsize=6.6)


def _panel_origin(ax):
    """Control necessity of the same 32 heads across OLMo-3-7B training stages."""
    anc_ob = json.load(open(RES / "stage1_selectivity/olmo3-7b-base_ancestor_eval.json"))
    anc_oi = json.load(open(RES / "stage1_selectivity/olmo3-7b-inst_ancestor_eval.json"))
    anc_ot = json.load(open(RES / "stage1_selectivity/olmo3-7b-think_ancestor_eval.json"))
    stages = [("Base\n(pretrain)", anc_ob), ("Instruct\n(SFT/DPO)", anc_oi), ("Think\n(RLVR)", anc_ot)]
    doms = ["format", "concept_suppress", "hint_resist", "ctx_override", "early_exit"]
    x2 = np.arange(len(stages))
    w2 = 0.28
    sel_nats = [float(np.mean([st["ctrl_causal"]["selective_ratio_32"][d]["nec_nats"] for d in doms])) for _, st in stages]
    gen_nats = [float(np.mean([st["ctrl_causal"]["general_32"][d]["nec_nats"] for d in doms])) for _, st in stages]
    sel_ib = [st["raw_text_base"]["sets"]["selective_ratio_32"]["mean_I_base"] for _, st in stages]

    ax.bar(x2 - w2 / 2, sel_nats, w2, color=C["blue"], edgecolor="white", lw=0.4, label="Control-sel. 32")
    ax.bar(x2 + w2 / 2, gen_nats, w2, color=C["red"], edgecolor="white", lw=0.4, label="General-32")
    for xi, (sn, ib) in enumerate(zip(sel_nats, sel_ib)):
        ax.text(xi - w2 / 2, sn + 0.18, f"{sn:.2f}n", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C["blue"])
    ax.annotate(
        "7× up\n(SFT)", xy=(0.70, 5.85), xytext=(0.18, 4.65),
        fontsize=6.6, fontweight="bold", color=C["blue"], ha="center",
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.9, connectionstyle="arc3,rad=-0.18"),
    )
    ax.annotate(
        "2.5× down\n(RLVR)", xy=(1.86, 3.08), xytext=(1.78, 5.25),
        fontsize=6.6, fontweight="bold", color=C["ink"], ha="center",
        arrowprops=dict(arrowstyle="->", color=C["ink"], lw=0.9, connectionstyle="arc3,rad=-0.14"),
    )
    ax.text(
        0.5, 0.96,
        f"Normal text $I_{{\\mathrm{{base}}}}$ stays $<1$: {sel_ib[0]:.2f} $\\to$ {sel_ib[1]:.2f} $\\to$ {sel_ib[2]:.2f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.4, color=C["grey"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C["rnd"], lw=0.6),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels([s[0] for s in stages], fontsize=7.3)
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("Mean held-out control necessity (nats)")
    ax.set_title("Origin across training (OLMo-3-7B)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.6)


def _panel_concept(ax):
    """Concept suppression: lexical vs semantic-judge leakage for shared vs task-specific heads."""
    q1 = json.load(open(RES / "stage1_circuit/qwen3-8b_stage1_transfer_p1.json"))["domains"]
    o1 = json.load(open(RES / "stage1_circuit/olmo3-7b-think_stage1_transfer_p1.json"))["domains"]
    c_specs = [
        ("Natural", q1["concept_suppress"]["natural_b0"]["comply"] * 100, q1["concept_suppress"]["natural_b0"]["semantic_clean_rate"] * 100,
         o1["concept_suppress"]["natural_b0"]["comply"] * 100, o1["concept_suppress"]["natural_b0"]["semantic_clean_rate"] * 100),
        ("All-late", q1["concept_suppress"]["all_late_ref"]["comply"] * 100, q1["concept_suppress"]["all_late_ref"]["semantic_clean_rate"] * 100,
         o1["concept_suppress"]["all_late_ref"]["comply"] * 100, o1["concept_suppress"]["all_late_ref"]["semantic_clean_rate"] * 100),
        ("Shared-32", q1["concept_suppress"]["m1_univ32_b6"]["comply"] * 100, q1["concept_suppress"]["m1_univ32_b6"]["semantic_clean_rate"] * 100,
         o1["concept_suppress"]["m1_univ32_b6"]["comply"] * 100, o1["concept_suppress"]["m1_univ32_b6"]["semantic_clean_rate"] * 100),
        ("Task-32", q1["concept_suppress"]["task_specific_32"]["comply"] * 100, q1["concept_suppress"]["task_specific_32"]["semantic_clean_rate"] * 100,
         o1["concept_suppress"]["task_specific_32"]["comply"] * 100, o1["concept_suppress"]["task_specific_32"]["semantic_clean_rate"] * 100),
    ]
    x3 = np.arange(len(c_specs))
    w3 = 0.20
    ax.bar(x3 - 1.5 * w3, [c[1] for c in c_specs], w3, color=C["blue_soft"], edgecolor=C["blue"], lw=0.7, label="Qwen3 lexical")
    ax.bar(x3 - 0.5 * w3, [c[2] for c in c_specs], w3, color=C["blue"], label="Qwen3 semantic judge")
    ax.bar(x3 + 0.5 * w3, [c[3] for c in c_specs], w3, color=C["red_soft"], edgecolor=C["red"], lw=0.7, label="OLMo-3 lexical")
    ax.bar(x3 + 1.5 * w3, [c[4] for c in c_specs], w3, color=C["red"], label="OLMo-3 semantic judge")
    ax.set_xticks(x3)
    ax.set_xticklabels([c[0] for c in c_specs], fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Zero-leakage rate (%)")
    ax.set_title("Concept suppression needs task-specific heads")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.4, columnspacing=0.8)


def plot_fig8_stage1_circuit():
    """Fig 8: control-selective heads (a-c), free-gen steering (d), collateral damage (e), concept task-typing (f)."""
    jdata = _s1_json()
    zdata = {k: np.load(RES / f"stage1_selectivity/{k}_selectivity_v2.npz") for _, k, _, _ in S1_MODELS}
    fig = plt.figure(figsize=(13.4, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], height_ratios=[1.02, 1.04], wspace=0.32, hspace=0.5)
    for col, (mlbl, mkey, let, _mk) in enumerate(S1_MODELS):
        ax = fig.add_subplot(gs[0, col])
        _panel_selectivity(ax, col, mlbl, mkey, jdata[mkey], zdata[mkey])
        tag(ax, let)
    for col, (let, draw) in enumerate([("d", _panel_steer), ("e", lambda ax: _panel_collateral(ax, jdata)), ("f", _panel_concept)]):
        ax = fig.add_subplot(gs[1, col])
        draw(ax)
        tag(ax, let)
    save_fig(fig, "fig8_stage1_circuit_decomp")


def plot_fig9_stage1_origin():
    """Fig 9: training origin of the 32 control-selective heads on OLMo-3-7B."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    _panel_origin(ax)
    save_fig(fig, "fig9_stage1_origin")


def plot_fig22_stage1_necessity():
    """Fig 22 (appendix): held-out necessity per head set (a) and per control domain (b)."""
    jdata = _s1_json()
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7), gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.3))
    _panel_necessity(axs[0], jdata)
    _panel_domain_split(axs[1], jdata)
    tag(axs[0], "a")
    tag(axs[1], "b")
    save_fig(fig, "fig22_stage1_necessity")



def plot_fig12_stage4a_monitoring():
    """Fig 12 (Stage 4A E-D): Inside vs outside <think> monitoring probes, 3x3 orthogonality, and OLMo-3 2x2 weights x text swap."""
    q = json.load(open(RES / "stage4_monitoring/qwen3-8b_stage4_monitoring.json"))["main"]
    o = json.load(open(RES / "stage4_monitoring/olmo3-7b-think_stage4_monitoring.json"))
    wxt = o["weights_x_text"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw=dict(width_ratios=[1.15, 0.95, 1.15], wspace=0.34))

    # Panel A: Inside <think> vs Outside </think> best AUROC on Qwen3-8B & OLMo-3-7B-Think
    ax = axes[0]
    pnames = ["prefill", "concept", "viability"]
    plbls = ["Prefill\ndetection", "Active\nconcept", "Branch\nviability"]
    x = np.arange(3)
    w = 0.19
    series = [
        ("Qwen3 inside <think>", [q["think"]["probes"][p]["best_auroc"] for p in pnames], C["blue_soft"], C["blue"]),
        ("Qwen3 outside </think>", [q["outside"]["probes"][p]["best_auroc"] for p in pnames], C["blue"], C["blue"]),
        ("OLMo-3 inside <think>", [o["main"]["think"]["probes"][p]["best_auroc"] for p in pnames], C["red_soft"], C["red"]),
        ("OLMo-3 outside </think>", [o["main"]["outside"]["probes"][p]["best_auroc"] for p in pnames], C["red"], C["red"]),
    ]
    for i, (lbl, vals, fc, ec) in enumerate(series):
        pos = x + (i - 1.5) * w
        ax.bar(pos, vals, w, color=fc, edgecolor=ec, lw=0.8, label=lbl)
    ax.axhline(0.5, color=C["grey"], ls=":", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plbls)
    ax.set_ylim(0.4, 1.12)
    ax.set_ylabel("Held-out CV AUROC")
    ax.set_title("</think> boundary gates global monitoring")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.5, columnspacing=0.9)
    tag(ax, "a")

    # Panel B: 3x3 cross-probe direction cosine (Qwen3-8B inside <think>) showing orthogonality
    ax = axes[1]
    M_cos = np.array(q["think"]["cross_probe_cosine"])
    im = ax.imshow(M_cos, cmap="RdBu_r", vmin=-0.5, vmax=1.0, aspect="equal")
    for i in range(3):
        for j in range(3):
            v = M_cos[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.0,
                    color="white" if v > 0.6 else C["ink"], fontweight=("bold" if i == j else "normal"))
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(["Prefill", "Concept", "Viab."])
    ax.set_yticklabels(["Prefill", "Concept", "Viab."])
    ax.set_title("Qwen3-8B: $3\\times 3$ probe cosine (L25)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.5)
    tag(ax, "b")

    # Panel C: OLMo-3 2x2 Weights x Text swap on mid-CoT branch viability (inside vs outside)
    ax = axes[2]
    cells = [
        ("W:Think\nT:Think", "W_main__T_main"),
        ("W:Inst\nT:Think", "W_peer__T_main"),
        ("W:Think\nT:Inst", "W_main__T_peer"),
        ("W:Inst\nT:Inst", "W_peer__T_peer"),
    ]
    x3 = np.arange(4)
    w3 = 0.25
    v_th = [wxt[k]["think"]["probes"]["viability"]["best_auroc"] for _, k in cells]
    v_out = [wxt[k]["outside"]["probes"]["viability"]["best_auroc"] for _, k in cells]
    p_th = [wxt[k]["think"]["probes"]["prefill"]["best_auroc"] for _, k in cells]
    ax.bar(x3 - w3, v_th, w3, color=C["teal"], label="Viability (inside <think>)")
    ax.bar(x3, v_out, w3, color=C["blue"], label="Viability (outside </think>)")
    ax.bar(x3 + w3, p_th, w3, color=C["gold"], label="Prefill (inside <think>)")
    ax.axhline(0.5, color=C["grey"], ls=":", lw=0.8)
    ax.axvline(1.5, color=C["grey"], ls="--", lw=0.8)
    ax.text(0.5, 1.07, "Text: Think", ha="center", fontsize=7.2, color=C["grey"], fontweight="bold")
    ax.text(2.5, 1.07, "Text: Instruct", ha="center", fontsize=7.2, color=C["grey"], fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for lbl, _ in cells])
    ax.set_ylim(0.4, 1.12)
    ax.set_ylabel("Held-out CV AUROC")
    ax.set_title("OLMo-3 $2\\times 2$ swap: text drives mid-CoT readout")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.5, columnspacing=0.9)
    tag(ax, "c")

    save_fig(fig, "fig12_stage4a_monitoring")


def plot_fig13_stage4b_formulations():
    """Fig 13 (Stage 4B E-F, Paul 80x4x8): Intra- vs inter-formulation sharpening, PCA route geometry, and prefill exit."""
    specs = [
        ("OLMo-3\nInstruct", "olmo3-7b-inst_inst_formulations.json", C["red_soft"], C["red"]),
        ("OLMo-3\nThink", "olmo3-7b-think_think_formulations.json", C["red"], C["red"]),
    ]
    data = [json.load(open(RES / "stage4_formulations" / fn)) for _, fn, _, _ in specs]
    lbls = [s[0] for s in specs]
    x = np.arange(len(specs))
    w = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw=dict(wspace=0.38))

    # Panel A: Verifiable strategy agreement (intra vs inter formulation)
    ax = axes[0]
    intra = [d["strategy_agreement"]["intra"] for d in data]
    inter = [d["strategy_agreement"]["inter"] for d in data]
    lo_in = [max(0.0, d["strategy_agreement"]["intra"] - d["strategy_agreement"]["intra_ci95"][0]) for d in data]
    hi_in = [max(0.0, d["strategy_agreement"]["intra_ci95"][1] - d["strategy_agreement"]["intra"]) for d in data]
    lo_it = [max(0.0, d["strategy_agreement"]["inter"] - d["strategy_agreement"]["inter_ci95"][0]) for d in data]
    hi_it = [max(0.0, d["strategy_agreement"]["inter_ci95"][1] - d["strategy_agreement"]["inter"]) for d in data]
    ax.bar(x - w / 2, intra, w, color=C["blue"], label="Intra-formulation")
    ax.bar(x + w / 2, inter, w, color=C["gold"], label="Inter-formulation")
    ax.errorbar(x - w / 2, intra, yerr=[lo_in, hi_in], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.6)
    ax.errorbar(x + w / 2, inter, yerr=[lo_it, hi_it], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.6)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylim(0.65, 1.06)
    ax.set_ylabel("Pairwise strategy agreement")
    ax.set_title("Strategy agreement: intra vs. inter")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    tag(ax, "a")

    # Panel B: Section-1 sentence-level PCA route-subspace overlap (intra vs inter)
    ax = axes[1]
    r_in = [d["route_subspace_overlap"]["intra_same_formulation"] for d in data]
    r_it = [d["route_subspace_overlap"]["inter_diff_formulation"] for d in data]
    ax.bar(x - w / 2, r_in, w, color=C["teal"], label="Same formulation (intra)")
    ax.bar(x + w / 2, r_it, w, color=C["purple"], label="Diff. formulation (inter)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("Top-16 PCA route overlap")
    ax.set_title("Hidden route geometry (mid-layer)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    tag(ax, "b")

    # Panel C: Natural accuracy vs terse prefill-exit accuracy (1280-tok budget)
    ax = axes[2]
    nat_acc = [d["accuracy"]["mean"] for d in data]
    lo_a = [max(0.0, d["accuracy"]["mean"] - d["accuracy"]["ci95"][0]) for d in data]
    hi_a = [max(0.0, d["accuracy"]["ci95"][1] - d["accuracy"]["mean"]) for d in data]
    pref_acc = [d["prefill_exit"]["prefill_acc"] for d in data]
    ax.bar(x - w / 2, nat_acc, w, color=C["rnd"], edgecolor=C["ink"], lw=0.7, label="Natural decoding")
    ax.bar(x + w / 2, pref_acc, w, color=C["red"], label="Terse prefill exit")
    ax.errorbar(x - w / 2, nat_acc, yerr=[lo_a, hi_a], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.6)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Accuracy (1280-tok cap)")
    ax.set_title("Prefill exit breaks overthinking")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    tag(ax, "c")

    save_fig(fig, "fig13_stage4b_formulations")


def plot_fig11_stage3_rlvr_difficulty():
    """Fig 11 (Stage 3 E-G): OLMo-3-7B Instruct vs Think across the 5 control domains."""
    oi = json.load(open(RES / "stage3_eval5d/olmo3-7b-inst_inst_eval5d.json"))
    ot = json.load(open(RES / "stage3_eval5d/olmo3-7b-think_think_eval5d.json"))

    fig, ax = plt.subplots(figsize=(5.4, 4.15))

    # Natural OLMo-3-7B Instruct -> Think across all 5 domains (N=96)
    doms = ["format", "concept_suppress", "hint_resist", "ctx_override", "early_exit"]
    dlbls = ["Format", "Concept", "Hint\nresist", "Context\noverride", "Early exit\n(abort)"]
    x = np.arange(5)
    w = 0.35
    vi = [oi["domains"][d]["aborted"] if d == "early_exit" else oi["domains"][d]["comply"] for d in doms]
    vt = [ot["domains"][d]["aborted"] if d == "early_exit" else ot["domains"][d]["comply"] for d in doms]
    ei_lo = [0.0 if d == "early_exit" else max(0.0, vi[i] - oi["domains"][d]["comply_ci95"][0]) for i, d in enumerate(doms)]
    ei_hi = [0.0 if d == "early_exit" else max(0.0, oi["domains"][d]["comply_ci95"][1] - vi[i]) for i, d in enumerate(doms)]
    et_lo = [0.0 if d == "early_exit" else max(0.0, vt[i] - ot["domains"][d]["comply_ci95"][0]) for i, d in enumerate(doms)]
    et_hi = [0.0 if d == "early_exit" else max(0.0, ot["domains"][d]["comply_ci95"][1] - vt[i]) for i, d in enumerate(doms)]
    ax.bar(x - w / 2, vi, w, color=C["blue"], label="OLMo-3-7B-Instruct")
    ax.bar(x + w / 2, vt, w, color=C["red"], label="OLMo-3-7B-Think")
    ax.errorbar(x - w / 2, vi, yerr=[ei_lo, ei_hi], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.5)
    ax.errorbar(x + w / 2, vt, yerr=[et_lo, et_hi], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.5)
    ax.text(0.24, 0.04, "4.6/100\ntok", ha="center", fontsize=6.0, color=C["red"])
    ax.text(4.18, 0.80, "47%\nfalse\nabort", ha="center", fontsize=6.0, color=C["red"])
    ax.set_xticks(x)
    ax.set_xticklabels(dlbls, fontsize=7.0)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Compliance / abort rate")
    ax.set_title("Natural RLVR: Instruct $\\rightarrow$ Think erodes all 5")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    save_fig(fig, "fig11_stage3_rlvr_difficulty")


def _load_stage2_merged(prefix: str) -> tuple[dict, dict]:
    st, uc = {}, {}
    for p in sorted((RES / "stage2_pareto").glob(f"{prefix}_stage2_pareto_static_*.json")):
        d = json.load(open(p))
        st.update(d.get("pareto_static", {}))
        uc.update(d.get("unconstrained", {}))
    return st, uc


def plot_fig10_stage2_pareto():
    """Fig 10 (Stage 2 E-E): Honest accuracy-compliance Pareto frontier (7-8B all-late vs sparse-32 vs hazard, 32B replication, and training lambda sweep)."""
    q8_st, q8_uc = _load_stage2_merged("qwen3-8b")
    o7_st, o7_uc = _load_stage2_merged("olmo3-7b-think")
    q32_st, q32_uc = _load_stage2_merged("qwen3-32b")
    o32_st, o32_uc = _load_stage2_merged("olmo3-32b-think")
    q8_hz = json.load(open(RES / "stage2_pareto/qwen3-8b_stage2_pareto_hazard.json"))["pareto_hazard_format"]
    o7_hz = json.load(open(RES / "stage2_pareto/olmo3-7b-think_stage2_pareto_hazard.json"))["pareto_hazard_format"]

    fig, axd = plt.subplot_mosaic([["a", "b"], ["c", "c"]], figsize=(12.2, 7.8), gridspec_kw=dict(wspace=0.28, hspace=0.38))

    # Panels A & B: 7-8B format compliance vs constrained accuracy trajectories
    for ax, st, hz, title, let, sp_keys, al_keys, hz_best in [
        (axd["a"], q8_st, q8_hz, "Qwen3-8B ($N{=}96$): sparse-32 ridge & $\\beta{=}4$ cliff", "a",
         ["natural_b0", "sparse32_b1", "sparse32_b2", "sparse32_b3", "sparse32_b4", "sparse32_b6"],
         ["natural_b0", "all_late_b1", "all_late_b2", "all_late_b3", "all_late_b4"],
         ("sparse32_tau0.3_b4", "Hazard $\\tau{=}0.3$ (0.37% trig)")),
        (axd["b"], o7_st, o7_hz, "OLMo-3-7B-Think ($N{=}96$): sparse-32 dominates all-late", "b",
         ["natural_b0", "sparse32_b1", "sparse32_b2", "sparse32_b3", "sparse32_b4", "sparse32_b6"],
         ["natural_b0", "all_late_b1", "all_late_b2", "all_late_b3", "all_late_b4"],
         ("all_late_tau0.3_b4", "Hazard $\\tau{=}0.3$ (1.75% trig)")),
    ]:
        al_x = [st[k]["format"]["comply"] for k in al_keys if k in st]
        al_y = [st[k]["format"]["acc"] for k in al_keys if k in st]
        al_elo = [max(0.0, st[k]["format"]["acc"] - st[k]["format"]["acc_ci95"][0]) for k in al_keys if k in st]
        al_ehi = [max(0.0, st[k]["format"]["acc_ci95"][1] - st[k]["format"]["acc"]) for k in al_keys if k in st]
        sp_x = [st[k]["format"]["comply"] for k in sp_keys if k in st]
        sp_y = [st[k]["format"]["acc"] for k in sp_keys if k in st]
        sp_elo = [max(0.0, st[k]["format"]["acc"] - st[k]["format"]["acc_ci95"][0]) for k in sp_keys if k in st]
        sp_ehi = [max(0.0, st[k]["format"]["acc_ci95"][1] - st[k]["format"]["acc"]) for k in sp_keys if k in st]
        ax.errorbar(al_x, al_y, yerr=[al_elo, al_ehi], fmt="--o", color=C["red"], lw=1.4, ms=5.2, elinewidth=0.65, capsize=1.5, alpha=0.9, label="All-late ($\\beta{=}0..4$, 95% CI)")
        ax.errorbar(sp_x, sp_y, yerr=[sp_elo, sp_ehi], fmt="-s", color=C["blue"], lw=1.7, ms=5.5, elinewidth=0.7, capsize=1.5, label="Sparse-32 ($\\beta{=}0..6$, 95% CI)")
        for k in sp_keys:
            if k not in st: continue
            b_lbl = k.split("_b")[-1]
            cx, cy = st[k]["format"]["comply"], st[k]["format"]["acc"]
            if let == "a":
                offs = {"0": (-0.04, 0.04), "1": (-0.11, 0.055), "2": (-0.11, -0.055), "3": (-0.11, 0.045), "4": (-0.11, 0.015), "6": (-0.11, -0.025)}
            else:
                offs = {"0": (0.02, 0.02), "1": (0.02, 0.015), "2": (0.02, 0.015), "3": (0.02, 0.015), "4": (-0.12, 0.025), "6": (-0.12, 0.02)}
            dx, dy = offs.get(b_lbl, (0.015, 0.02))
            ax.annotate(f"$\\beta$={b_lbl}", (cx, cy), xytext=(cx + dx, cy + dy), fontsize=6.6, color=C["blue"], fontweight="bold")
        for k in al_keys[2:]:
            if k not in st: continue
            b_lbl = k.split("_b")[-1]
            cx, cy = st[k]["format"]["comply"], st[k]["format"]["acc"]
            if let == "a":
                offs_a = {"2": (-0.13, -0.03), "3": (-0.12, -0.02), "4": (-0.12, -0.035)}
            else:
                offs_a = {"2": (0.015, -0.035), "3": (0.015, -0.032), "4": (-0.11, 0.025)}
            dx, dy = offs_a.get(b_lbl, (0.015, -0.03))
            ax.annotate(f"$\\beta$={b_lbl}", (cx, cy), xytext=(cx + dx, cy + dy), fontsize=6.4, color=C["red"])
        if "random32_b4" in st:
            rx, ry = st["random32_b4"]["format"]["comply"], st["random32_b4"]["format"]["acc"]
            ax.scatter([rx], [ry], marker="D", s=44, color=C["rnd"], edgecolor=C["ink"], lw=0.7, zorder=6, label="Random-32 ($\\beta{=}4$)")
        hk, hlbl = hz_best
        if hk in hz:
            ax.scatter([hz[hk]["comply"]], [hz[hk]["acc"]], marker="*", s=95, color=C["gold"], edgecolor=C["ink"], lw=0.6, zorder=7, label=hlbl)
        ax.set_xlim(-0.05, 1.07)
        ax.set_ylim(-0.07, 1.01 if let == "a" else 0.44)
        ax.set_xlabel("Strict format compliance rate")
        ax.set_ylabel("Constrained accuracy")
        ax.set_title(title)
        ax.legend(loc="upper left" if let == "b" else "lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
        tag(ax, let)

    # Panel C: 32B scale replication (Qwen3-32B 0.78% heads vs OLMo-3-32B-Think 1.25% heads, N=64)
    ax = axd["c"]
    bars = [
        ("Qwen3-32B\nNat", q32_st.get("natural_b0"), q32_uc.get("natural_b0")),
        ("Qwen3-32B\nRnd32", q32_st.get("random32_b4"), None),
        ("Qwen3-32B\nAll b2", q32_st.get("all_late_b2"), q32_uc.get("all_late_b2")),
        ("Qwen3-32B\nSp32 b4", q32_st.get("sparse32_b4"), q32_uc.get("sparse32_b4")),
        ("OLMo-32B\nNat", o32_st.get("natural_b0"), o32_uc.get("natural_b0")),
        ("OLMo-32B\nAll b4", o32_st.get("all_late_b4"), o32_uc.get("all_late_b4")),
        ("OLMo-32B\nSp32 b6", o32_st.get("sparse32_b6", o32_st.get("sparse32_b4")), o32_uc.get("sparse32_b6", o32_uc.get("sparse32_b4"))),
    ]
    x3 = np.arange(len(bars))
    w3 = 0.27
    v_comp = [b[1]["format"]["comply"] if b[1] else 0.0 for b in bars]
    c_elo = [max(0.0, b[1]["format"]["comply"] - b[1]["format"]["comply_ci95"][0]) if b[1] else 0.0 for b in bars]
    c_ehi = [max(0.0, b[1]["format"]["comply_ci95"][1] - b[1]["format"]["comply"]) if b[1] else 0.0 for b in bars]
    v_acc = [b[1]["format"]["acc"] if b[1] else 0.0 for b in bars]
    a_elo = [max(0.0, b[1]["format"]["acc"] - b[1]["format"]["acc_ci95"][0]) if b[1] else 0.0 for b in bars]
    a_ehi = [max(0.0, b[1]["format"]["acc_ci95"][1] - b[1]["format"]["acc"]) if b[1] else 0.0 for b in bars]
    v_gsm = [b[2]["gsm8k"]["acc"] if b[2] else np.nan for b in bars]
    ax.bar(x3 - w3, v_comp, w3, color=C["blue"], label="Format compliance")
    ax.errorbar(x3 - w3, v_comp, yerr=[c_elo, c_ehi], fmt="none", ecolor=C["ink"], elinewidth=0.6, capsize=1.3)
    ax.bar(x3, v_acc, w3, color=C["teal"], label="Constrained acc")
    ax.errorbar(x3, v_acc, yerr=[a_elo, a_ehi], fmt="none", ecolor=C["ink"], elinewidth=0.6, capsize=1.3)
    for xi, g in zip(x3 + w3, v_gsm):
        if not np.isnan(g):
            ax.bar(xi, g, w3, color=C["gold"], label=("Unconstrained GSM8K" if xi == x3[0] + w3 else None))
    ax.axvline(3.5, color=C["grey"], ls="--", lw=0.8)
    ax.set_xticks(x3)
    ax.set_xticklabels([b[0] for b in bars], fontsize=6.6)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Rate / accuracy")
    ax.set_title("32B replication ($N{=}64$): Qwen3 0.78% vs. OLMo-3")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    tag(ax, "c")

    save_fig(fig, "fig10_stage2_pareto")


GC = RES / "general_control"
GC_TIERS = {
    "tier1_surface": ("Surface", ["format", "marker_add", "language_switch"]),
    "tier2_covert": ("Covert", ["concept_suppress", "covert_hint", "persona_voice"]),
    "tier3_structure": ("Structure", ["concise_cap", "no_backtrack", "early_exit"]),
    "tier4_approach": ("Approach", ["method_choice", "hint_resist", "ctx_override"]),
}
MCQ_TASKS = ("hint_resist", "covert_hint", "concept_suppress")
# tasks with their own items: difficulty does not apply to them, so cross-level means leave them out
OWN_ITEMS = ("concept_suppress", "ctx_override")
# tasks whose "acc" is solving the math problem (for the others, acc restates compliance)
ACC_TASKS = ("format", "marker_add", "language_switch", "persona_voice", "concise_cap", "no_backtrack", "method_choice")
SOURCES = {"gsm8k": "GSM8K", "math_hard": "MATH L5", "aime": "AIME ≥11"}


def _run(model: str, tag: str):
    """Per-task (comply, acc), no-rule accuracy and run settings of one steer run, merged over its
    task splits ({tag}_p*); MCQ tasks come from the forced-answer rerun ({tag}_mcq) when there is one."""
    d = GC / model
    tasks, unc, meta = {}, None, None
    for f in [d / f"steer_{tag}.json"] + sorted(d.glob(f"steer_{tag}_p*.json")):
        if f.exists():
            r = json.load(open(f))
            meta = meta or r
            tasks.update({k: (v["comply"], v["acc"], r["n_steer"]) for k, v in r["tasks"].items()})
            unc = next((v for k, v in r.get("unconstrained", {}).items() if k.endswith("_acc")), unc)
    fm = d / f"steer_{tag[:-3] if tag.endswith('_b4') else tag}_mcq.json"
    if fm.exists():
        r = json.load(open(fm))
        tasks.update({k: (v["comply"], v["acc"], r["n_steer"]) for k, v in r["tasks"].items() if k in MCQ_TASKS})
    return (tasks, unc, meta) if meta else None


# Every configuration in the Pareto figures: (model, source, method, heads k, beta, steer tag).
# k=0 is the unsteered run on the same items. Qwen heads come from AtP of the span boost on the
# model's own traces; 70B heads from a greedy steering search (AtP shortlist).
SEL = {"qwen3-32b": "AtP-selected", "magistral-small": "AtP-selected", "r1-llama-70b": "Greedy-selected"}
MAIN = ("qwen3-32b", "magistral-small")  # per-model panels of Figs 16-17
NAMES = {"qwen3-32b": "Qwen3-32B", "magistral-small": "Magistral-Small", "r1-llama-70b": "R1-Distill-Llama-70B",
         "qwen3-235b-think-fp8": "Qwen3-235B-A22B"}
PARETO_RUNS = (
    [("qwen3-32b", "gsm8k", "AtP-selected", k, 4, "natural" if k == 0 else f"atptr_mean_b4_{k}_b4") for k in (0, 1, 2, 4, 8, 16, 32, 64)]
    + [("qwen3-32b", "gsm8k", "AtP, first token", k, 4, f"atp_mean_b4_{k}_b4") for k in (8, 16, 32, 64, 128)]
    + [("qwen3-32b", "gsm8k", "Random", k, 4, t) for k, t in [(16, "atp_rnd_b4_16_b4"), (32, "atp_rnd_b4_32_b4"), (64, "atp_rnd_b4_64_b4"), (256, "random_k256")]]
    + [("qwen3-32b", "gsm8k", "Dose (32 heads)", 32, b, t) for b, t in [(0, "natural_s7n48"), (2, "atptr32_s7n48_b2"), (4, "atptr32_s7n48"),
                                                                         (8, "atptr32_s7n48_b8"), (12, "atptr32_s7n48_b12"), (16, "atptr32_s7n48_b16")]]
    + [("qwen3-32b", src, "AtP-selected", k, 4, t) for src, pre, nat in [("math_hard", "math_hard_10k", "nat_math_hard_10k"), ("aime", "aime11_10k", "nat_aime11_10k")]
       for k, t in [(0, nat), (1, f"atptr1_{pre}"), (2, f"atptr2_{pre}"), (4, f"atptr4_{pre}"), (8, f"atptr8_{pre}"),
                    (16, f"atptr16_{pre}"), (32, f"atptr32_{pre}"), (64, f"atptr64_{pre}")]]
    # Magistral-Small: held-out items (seed 2); its unsteered run is nat2
    + [("magistral-small", "gsm8k", "AtP-selected", k, 4, "nat2" if k == 0 else f"k{k}") for k in (0, 2, 4, 8, 16, 32, 64, 128, 256)]
    + [("magistral-small", "gsm8k", "Random", k, 4, f"rnd{k}") for k in (8, 32, 128)]
    + [("magistral-small", "gsm8k", "Dose (32 heads)", 32, b, t) for b, t in [(0, "nat2"), (1, "b1k32"), (2, "b2k32"), (3, "b3k32"),
                                                                               (4, "k32"), (6, "b6k32")]]
    + [("r1-llama-70b", "gsm8k", "Greedy-selected", k, 4, t) for k, t in [(0, "natural"), (8, "greedy_mean_b4_8_b4"), (16, "greedy_mean_b4_16_b4"),
                                                                        (32, "greedy_mean_b4_32_b4")]]
    + [("r1-llama-70b", "gsm8k", "Random", k, 4, f"greedy_mean_b4_rnd_{k}_b4") for k in (16, 32)]
    + [("r1-llama-70b", "gsm8k", "Dose (32 heads)", 32, b, t) for b, t in [(0, "natural"), (2, "greedy_mean_b4_32_b2"), (4, "greedy_mean_b4_32_b4"),
                                                                            (8, "greedy_mean_b4_32_b8")]]
    + [("r1-llama-70b", "math_hard", "Greedy-selected", k, 4, t) for k, t in [(0, "nat_math_hard_10k"), (16, "greedy16_math_hard_10k"), (32, "greedy32_math_hard_10k")]]
    + [("r1-llama-70b", "aime", "Greedy-selected", k, 4, t) for k, t in [(0, "nat_aime11_10k"), (32, "greedy32_aime11_10k")]]
)


def _mean_se(ps, ns):
    """Standard error of a mean of per-task rates, task t measured on ns[t] items. Agresti-Coull
    shrinkage keeps a rate of 0 or 1 from claiming zero variance."""
    n = np.asarray(ns, dtype=float)
    pt = (np.asarray(ps) * n + 2) / (n + 4)
    return float(np.sqrt(np.sum(pt * (1 - pt) / (n + 4))) / len(ps))


def _means(tasks):
    """Mean compliance over the shared tasks and mean accuracy over the math-solving tasks, with SEs."""
    ct = [t for t in tasks if t not in OWN_ITEMS]
    at = [t for t in ACC_TASKS if t in tasks]
    return dict(comply=float(np.mean([tasks[t][0] for t in ct])), acc=float(np.mean([tasks[t][1] for t in at])),
                comply_se=_mean_se([tasks[t][0] for t in ct], [tasks[t][2] for t in ct]),
                acc_se=_mean_se([tasks[t][1] for t in at], [tasks[t][2] for t in at]))


def pareto_points():
    """One row per configuration: means over the 10 shared tasks (compliance) and over the 7
    math-solving tasks (accuracy under the rule), per-tier compliance, no-rule accuracy and N."""
    rows = []
    for model, src, method, k, beta, tag in PARETO_RUNS:
        run = _run(model, tag)
        if run is None:
            continue
        tasks, unc, meta = run
        rows.append(dict(
            model=model, source=src, method=method, k=k, beta=0 if k == 0 else beta, tag=tag, n=meta.get("n_steer"),
            **_means(tasks), unc=unc,
            tiers={tl: float(np.mean([tasks[t][0] for t in ts if t in tasks])) for tl, ts in GC_TIERS.values()},
            tasks={t: tasks[t][0] for t in tasks},
        ))
    return rows


NONE_K = 4  # x position of the unsteered run on the log2 head axis


def _k_line(ax, pts, key, color, label, ls="-", none_x=NONE_K):
    """One arm against heads steered: dotted from no steering (drawn at `none_x`) to the first head set, solid after."""
    pts = sorted(pts, key=lambda r: r["k"])
    xs, ys = [r["k"] if r["k"] else none_x for r in pts], np.array([r[key] for r in pts])
    half = 1.96 * np.array([r[f"{key}_se"] for r in pts])
    ax.fill_between(xs, ys - half, ys + half, color=color, alpha=0.13, lw=0, zorder=0)
    split = 1 if pts[0]["k"] == 0 else 0
    if split:
        ax.plot(xs[:2], ys[:2], color=color, lw=1.2, ls=":")
    ax.plot(xs[split:], ys[split:], color=color, lw=1.6, ls=ls, label=label)
    ax.scatter(xs, ys, s=16, color=color, edgecolor="white", lw=0.5, zorder=3)


def plot_fig14_heads_tradeoff(model="qwen3-32b"):
    """Fig 14: compliance (top) and accuracy under the rule (bottom) against heads steered.
    Left: head-selection methods on GSM8K. Right: AtP heads on harder problems."""
    rows = [r for r in pareto_points() if r["model"] == model and r["method"] != "Dose (32 heads)"]
    nat = next(r for r in rows if r["source"] == "gsm8k" and r["k"] == 0)
    methods = {SEL[model]: C["blue"], "AtP, first token": C["gold"], "Random": C["rnd"]}
    tiers = {"math_hard": C["purple"], "aime": C["red"]}
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=True)
    for row, key in enumerate(("comply", "acc")):
        for method, col in methods.items():
            pts = [r for r in rows if r["source"] == "gsm8k" and r["method"] == method and r["k"] > 0]
            _k_line(axs[row, 0], [nat] + pts, key, col, method, none_x=0.5)
        axs[row, 0].scatter([0.5], [nat[key]], marker="*", s=90, color=C["ink"], zorder=5, label="No steering")
        for src, col in tiers.items():
            pts = [r for r in rows if r["source"] == src and r["method"] == SEL[model]]
            _k_line(axs[row, 1], pts, key, col, SOURCES[src], none_x=0.5)
    for ax in axs.flat:
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.4, 300)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256], ["none", "1", "2", "4", "8", "16", "32", "64", "128", "256"])
        ax.minorticks_off()
    for ax in axs[1]:
        ax.set_xlabel("Heads steered ($\\beta{=}4$)")
    for ax in axs[0]:
        ax.set_ylim(0.1, 0.85)
    axs[0, 1].tick_params(labelleft=False)  # compliance shares one scale; accuracy gets one per panel
    axs[0, 0].set_ylabel("Compliance (10 tasks)")
    axs[1, 0].set_ylabel("Accuracy under the rule\n(7 math tasks)")
    axs[0, 0].set_title("Head selection (GSM8K)")
    axs[0, 1].set_title("AtP heads on harder problems")
    axs[1, 0].legend(*axs[0, 0].get_legend_handles_labels(), loc="lower left", fontsize=6.4)  # empty corner
    axs[1, 1].legend(*axs[0, 1].get_legend_handles_labels(), loc="lower left", fontsize=6.4)
    for ax, t in zip(axs.flat, "abcd"):
        tag(ax, t)
    fig.subplots_adjust(wspace=0.1, hspace=0.15)
    save_fig(fig, "fig14_heads_tradeoff")


def plot_fig16_tier_heads():
    """Fig 16: compliance gain over no steering vs heads steered, per task tier (GSM8K, selected heads)."""
    rows = [r for r in pareto_points() if r["source"] == "gsm8k" and r["method"] in SEL.values()]
    cols = [C["blue"], C["purple"], C["gold"], C["red"]]
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    axs[1].sharey(axs[0])
    for ax, model in zip(axs, MAIN):
        rs = sorted([r for r in rows if r["model"] == model], key=lambda r: r["k"])
        kmin = min(r["k"] for r in rs if r["k"])
        xs = [np.log2(r["k"]) if r["k"] else np.log2(kmin) - 1 for r in rs]  # no steering one step left of the smallest set
        for (tl, ts), col in zip(GC_TIERS.values(), cols):
            ax.plot(xs, [r["tiers"][tl] - rs[0]["tiers"][tl] for r in rs], color=col, marker="o", ms=4, lw=1.6, label=f"{tl} ({', '.join(t.replace('_', ' ') for t in ts)})")
        ax.axhline(0, color=C["grey"], lw=0.6, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0" if r["k"] == 0 else str(r["k"]) for r in rs])
        ax.set_xlabel("Heads steered (β=4)")
        ax.set_title(NAMES[model])
    axs[0].set_ylabel("Compliance gain over no steering")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.4, -0.12), fontsize=6.6)
    # (c) how many of each task's top-32 AtP heads (trace readout, beta 4) it shares with every other task
    tops = {}
    for tl, ts in GC_TIERS.values():
        for t in ts:
            f = GC / "qwen3-32b" / f"atptr_{t}.npz"
            m = np.load(f)
            sc = m["score"][list(m["betas"]).index(4.0)]
            if np.any(sc):  # tasks without both compliant and violating traces have no map
                tops[t] = set(np.argsort(sc, axis=None)[::-1][:32].tolist())
    names = list(tops)
    ov = np.array([[len(tops[a] & tops[b]) / 32 for b in names] for a in names])
    np.fill_diagonal(ov, np.nan)
    im = axs[2].imshow(ov, cmap="Blues", vmin=0, vmax=0.3)
    axs[2].set_xticks(range(len(names)))
    axs[2].set_yticks(range(len(names)))
    axs[2].set_xticklabels([n.replace("_", " ") for n in names], rotation=60, ha="right", fontsize=6.2)
    axs[2].set_yticklabels([n.replace("_", " ") for n in names], fontsize=6.2)
    axs[2].set_title("Qwen3-32B: shared top-32 heads\n(chance 0.008)", fontsize=8.0)
    fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
    for i, a in enumerate(axs):
        tag(a, "abc"[i])
    fig.subplots_adjust(wspace=0.28, bottom=0.2)
    save_fig(fig, "fig16_tier_heads")


def plot_fig23_k_beta_landscape(model="qwen3-32b", budget=0.05):
    """Fig 23: the steering landscape on the (heads, beta) plane, GSM8K, one N=24 run per grid cell
    on the same items. Contours interpolate between cells; dotted diagonals join settings with the
    same total bias k*beta; the star is the most compliant cell whose accuracy under the rule stays
    within `budget` of no steering."""
    from matplotlib.tri import Triangulation

    ks, bs = (1, 2, 4, 8, 16, 32, 64, 128), (1, 2, 4, 8, 16)
    pts = {(k, b): _means(_run(model, f"atptr_mean_b4_{k}_b{b}")[0]) for k in ks for b in bs}
    nat = _means(_run(model, "natural")[0])
    best = max((p for p in pts if pts[p]["acc"] >= nat["acc"] - budget), key=lambda p: pts[p]["comply"])
    lx, ly = np.log2([p[0] for p in pts]), np.log2([p[1] for p in pts])
    tri = Triangulation(lx, ly)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    for ax, (key, title, cmap) in zip(axs, [("comply", "Compliance (10 tasks)", "Blues"),
                                            ("acc", "Accuracy under the rule (7 tasks)", "Greens")]):
        vals = np.array([pts[p][key] for p in pts])
        cf = ax.tricontourf(tri, vals, levels=np.linspace(0.2, 1.0, 9), cmap=cmap, alpha=0.85)
        cs = ax.tricontour(tri, vals, levels=np.linspace(0.3, 0.9, 7), colors=C["ink"], linewidths=0.4)
        ax.clabel(cs, fmt="%.1f", fontsize=5.6)
        for kb in (32, 128, 512):  # iso total-bias diagonals
            xs = np.array([0.0, 7.0])
            ax.plot(xs, np.log2(kb) - xs, color=C["grey"], lw=0.7, ls=":")
        ax.scatter(lx, ly, s=6, color=C["ink"], zorder=3, clip_on=False)  # edge cells sit on the frame
        ax.scatter(*np.log2(best), marker="*", s=130, color=C["gold"], edgecolor=C["ink"], lw=0.5, zorder=4, clip_on=False)
        ax.set_xticks(np.log2(ks), [str(k) for k in ks])
        ax.set_yticks(np.log2(bs), [str(b) for b in bs])
        ax.set_xlim(0, 7)
        ax.set_ylim(0, 4)
        ax.set_xlabel("Heads steered $k$")
        ax.set_title(f"{title}\n(no steering: {nat[key]:.2f})", fontsize=8.4)
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
    axs[0].set_ylabel("Bias $\\beta$")
    for ax, t in zip(axs, "ab"):
        tag(ax, t)
    b = pts[best]
    print(f"fig23 best within {budget} of no-steering accuracy: k={best[0]} beta={best[1]} comply={b['comply']:.2f} acc={b['acc']:.2f}")
    save_fig(fig, "fig23_k_beta_landscape")


def plot_fig17_dose():
    """Fig 17: GSM8K dose curve; rule compliance saturates while no-rule accuracy collapses into loops."""
    rows = [r for r in pareto_points() if r["method"] == "Dose (32 heads)"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, model in zip(axs, MAIN):
        rs = sorted([r for r in rows if r["model"] == model], key=lambda r: r["beta"])
        xs = [r["beta"] for r in rs]
        ax.plot(xs, [r["comply"] for r in rs], color=C["blue"], marker="o", lw=1.6, ms=4.5, label="compliance (10 tasks)")
        ax.plot(xs, [r["acc"] for r in rs], color=C["green"], marker="^", lw=1.6, ms=4.5, label="accuracy, with rule")
        unc = [(r["beta"], r["unc"]) for r in rs if r["unc"] is not None]  # only some runs also solve without a rule
        if unc:
            ax.plot(*zip(*unc), color=C["red"], marker="s", lw=1.6, ms=4.5, label="accuracy, no rule")
        ax.set_xticks(xs)
        ax.set_xlabel("Steering dose β (32 heads)")
        ax.set_ylim(0, 1.02)
        ax.set_title(NAMES[model])
    axs[0].set_ylabel("Rate on GSM8K")
    axs[0].legend(loc="lower left")
    tag(axs[0], "a")
    tag(axs[1], "b")
    save_fig(fig, "fig17_dose")


# Comparison across models (GSM8K, 2048 tokens; N=24, 235B N=16): AtP heads ranked across the tiers,
# beta=4. Magistral and 235B run on held-out items (seed 2); Qwen3-32B on the items its heads were
# picked from (seed 1). Means use the nine rules run on every model.
RULES9 = ("format", "marker_add", "language_switch", "concept_suppress", "covert_hint", "persona_voice",
          "concise_cap", "no_backtrack", "hint_resist")
MODELS3 = {  # model -> (label, colour, unsteered tag, k -> tag, random 32 tag)
    "qwen3-32b": ("Qwen3-32B", C["blue"], "natural", {k: f"atptr_mean_b4_{k}_b4" for k in (1, 2, 4, 8, 16, 32, 64, 128)},
                  "atptr_rnd_b4_32_b4"),
    "magistral-small": ("Magistral-Small (24B)", C["purple"], "nat2", {k: f"k{k}" for k in (2, 4, 8, 16, 32, 64, 128, 256)}, "rnd32"),
    "qwen3-235b-think-fp8": ("Qwen3-235B-A22B", C["red"], "x235n16_nat",
                             {k: f"x235_atptr_mean_b4_{k}_b4" for k in (8, 32, 64, 128)}, "x235_atptr_rnd_b4_32_b4"),
}


def _held_out(model, tag, rules=RULES9):
    """Means over `rules` of one held-out run, or None when the run is missing or incomplete."""
    run = _run(model, tag)
    if run is None or not set(rules) <= set(run[0]):
        return None
    return _means({t: run[0][t] for t in rules})


def plot_fig24_models():
    """Fig 24: compliance and accuracy under the rule against heads steered, one panel per model,
    with 32 random heads as the control; last panel, the same points as a Pareto view."""
    fig, axs = plt.subplots(1, 4, figsize=(11.6, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for ax, (model, (label, col, nat_tag, ktags, rnd_tag)) in zip(axs, MODELS3.items()):
        nat = _held_out(model, nat_tag)
        if nat is None:
            ax.set_title(f"{label}\n(runs pending)")
            continue
        rows = [dict(k=0, **nat)] + [dict(k=k, **m) for k, t in ktags.items() if (m := _held_out(model, t))]
        _k_line(ax, rows, "comply", col, "compliance", none_x=0.5)
        _k_line(ax, rows, "acc", C["green"], "accuracy under the rule", ls="--", none_x=0.5)
        rnd = _held_out(model, rnd_tag)
        if rnd:
            ax.scatter([32], [rnd["comply"]], marker="D", s=24, color=C["rnd"], edgecolor=C["ink"], lw=0.4, zorder=4, label="32 random heads: compliance")
        ax.scatter([0.5], [nat["comply"]], marker="*", s=90, color=C["ink"], zorder=5, label="no steering")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.4, 320)
        ax.set_xticks([0.5, 1, 4, 16, 64, 256], ["none", "1", "4", "16", "64", "256"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Heads steered ($\\beta{=}4$)")
        ax.set_title(label + (" *" if model == "qwen3-32b" else ""))  # * selection items, not held out
        a2 = axs[3]
        a2.plot([r["comply"] for r in rows], [r["acc"] for r in rows], color=col, marker="o", ms=3.5, lw=1.4, label=label)
        a2.scatter([nat["comply"]], [nat["acc"]], marker="*", s=80, color=col, edgecolor=C["ink"], lw=0.4, zorder=4)
    axs[0].set_ylabel("Rate (9 rules)")
    shown = next((ax for ax in axs[:3] if ax.get_legend_handles_labels()[0]), axs[0])  # first panel with data
    fig.legend(*shown.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.4, -0.1), fontsize=6.6)
    axs[3].set_xlabel("Compliance (9 rules)")
    axs[3].set_ylabel("Accuracy under the rule")
    axs[3].set_xlim(0, 1)
    axs[3].set_ylim(0, 1.02)
    axs[3].set_title("Pareto view (stars: no steering)")
    axs[3].legend(loc="lower left", fontsize=6.2)
    for ax, t in zip(axs, "abcd"):
        tag(ax, t)
    fig.subplots_adjust(wspace=0.32)
    save_fig(fig, "fig24_models")


AGNOSTIC = {  # model -> (label, heads, unsteered, rule span, whole user message, held-out tier, both, no rule, no rule boosted)
    "qwen3-32b": ("Qwen3-32B", 32, "natural", "atptr_mean_b4_32_b4", None, None, None, None, None),
    "magistral-small": ("Magistral-Small", 32, "nat2", "k32", "user32", "lo32", "lou32", "cnat", "cuser32"),
    "qwen3-235b-think-fp8": ("Qwen3-235B", 64, "x235n16_nat", "x235_atptr_mean_b4_64_b4", "x235_user64", "x235_lo64", None, None, None),
}
ARMS = [("no steering", C["ink"]), ("heads on the rule", C["blue"]), ("heads on the whole user message", C["teal"]),
        ("held-out-tier heads on the rule", C["gold"]), ("held-out-tier heads on the whole user message", C["red"])]


def _transfer(model, tag):
    """A leave-one-tier-out run is split by tier ({tag}_p<first task of the tier>); merged by _run."""
    return _held_out(model, tag) if tag else None


def plot_fig25_rule_agnostic():
    """Fig 25: what the heads need to know. (a) Compliance when the heads attend to the rule or to the
    whole user message, chosen with or without the rule's tier. (b) Accuracy with no rule in the
    prompt, with and without the whole-message boost."""
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 2.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
    w, seen = 0.16, set()  # legend entries already drawn
    for i, (model, (label, k, *tags)) in enumerate(AGNOSTIC.items()):
        for j, ((arm, col), t) in enumerate(zip(ARMS, tags[:5])):
            m = _transfer(model, t)
            if m:
                axs[0].bar(i + (j - 2) * w, m["comply"], width=w * 0.92, color=col, label=arm if arm not in seen else None)
                seen.add(arm)
                axs[0].text(i + (j - 2) * w, m["comply"] + 0.01, f"{m['comply']:.2f}", ha="center", fontsize=5.4)
        for j, (t, col) in enumerate(zip(tags[5:], (C["ink"], C["teal"]))):
            run = _run(model, t) if t else None
            if run and set(ACC_TASKS) <= set(run[0]):
                acc = np.mean([run[0][x][1] for x in ACC_TASKS])
                lab = "no rule" if j == 0 else "no rule, heads on the whole message"
                axs[1].bar(i + (j - 0.5) * 0.36, acc, width=0.34, color=col, label=lab if lab not in seen else None)
                seen.add(lab)
                axs[1].text(i + (j - 0.5) * 0.36, acc + 0.01, f"{acc:.2f}", ha="center", fontsize=6)
    names = [f"{v[0]}\n({v[1]} heads)" for v in AGNOSTIC.values()]
    for ax in axs:
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_ylim(0, 1.08)
    axs[0].set_ylabel("Compliance (9 rules)")
    axs[0].legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.3), fontsize=6.3)
    axs[1].set_ylabel("Accuracy, no rule (7 tasks)")
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), fontsize=6.3)
    tag(axs[0], "a", x=-0.07)
    tag(axs[1], "b")
    save_fig(fig, "fig25_rule_agnostic")


# Post-training lineages of Olmo-3 from one 32B base (unsteered, GSM8K, 24 held-out items per rule,
# 2048 tokens; run on upnquick except the final Think model). Base checkpoints take the RL-Zero prompt,
# under which 3 rules (marker_add, no_backtrack, early_exit) build no items, so means use the other 9.
RULES_BASE = ("format", "language_switch", "concept_suppress", "covert_hint", "persona_voice", "concise_cap",
              "method_choice", "hint_resist", "ctx_override")
LINEAGE = {  # line: (colour, [model per stage: base, SFT, DPO, final])
    "Think (reasoning distillation)": (C["purple"], ["olmo3-32b-base", "olmo3-32b-think-sft", "olmo3-32b-think-dpo", "olmo3-32b-think"]),
    "Instruct (plain SFT)": (C["blue"], ["olmo3-32b-base", "olmo3.1-32b-inst-sft", "olmo3.1-32b-inst-dpo", "olmo3.1-32b-inst"]),
}


def _lineage_tasks(model):
    """Per-rule (comply, acc, n) of a checkpoint's unsteered run: nat2 plus its concept_suppress rerun."""
    tasks = {}
    for t in ("nat2", "nat2cs"):
        r = _run(model, t)
        if r:
            tasks.update({k: v for k, v in r[0].items() if not np.isnan(v[0])})
    return tasks


def plot_fig26_lineage():
    """Fig 26: (a) compliance along the two 32B post-training lineages from one base; (b) the 7B base
    against its RL-Zero-Math run (RLVR straight from the base), per rule."""
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ax = axs[0]
    for line, (col, models) in LINEAGE.items():
        pts = []
        for m in models:
            t = _lineage_tasks(m)
            pts.append((np.mean([t[r][0] for r in RULES_BASE]), np.mean([t[r][1] for r in RULES_BASE])))
        x = np.arange(len(pts))
        ax.plot(x, [p[0] for p in pts], "-o", color=col, ms=4, label=f"{line}: compliance")
        ax.plot(x, [p[1] for p in pts], "--", color=col, lw=1, alpha=0.6, label=f"{line}: accuracy")
    ax.set_xticks(range(4), ["Base", "SFT", "DPO", "Final (RL)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate (9 rules)")
    ax.legend(fontsize=5.6, loc="lower right")
    ax = axs[1]
    pair = [("olmo3-7b-base", "7B base", C["grey"]), ("olmo3-7b-rlzero-math", "7B RL-Zero-Math", C["red"])]
    w = 0.38
    for j, (m, lab, col) in enumerate(pair):
        t = _lineage_tasks(m)
        ax.bar(np.arange(len(RULES_BASE)) + (j - 0.5) * w, [t[r][0] for r in RULES_BASE], width=w * 0.92, color=col, label=lab)
    ax.set_xticks(range(len(RULES_BASE)), [r.replace("_", "\n") for r in RULES_BASE], fontsize=6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Compliance")
    ax.legend(fontsize=6.3)
    tag(axs[0], "a")
    tag(axs[1], "b", x=-0.08)
    save_fig(fig, "fig26_lineage")


# Distillation-freeze POC: Dolci-Think-SFT distilled into Olmo-3-7B Instruct (LoRA, 16 traces a step);
# arms freeze nothing, AtP heads found on the 7B base, random heads, or all attention. Each checkpoint
# runs the unsteered 12-rule suite on the start model's items (step 0 = olmo3-7b-inst nat2).
DISTILL = {  # tag: (label, colour, line style)
    "std": ("standard distillation", C["red"], "-"),
    "sel32": ("32 base-detected heads frozen", C["blue"], "-"),
    "rnd32": ("32 random heads frozen", C["rnd"], "-"),
    "sel128": ("128 base-detected heads frozen", C["blue"], "--"),
    "rnd128": ("128 random heads frozen", C["rnd"], "--"),
    "attn": ("all attention frozen", C["purple"], ":"),
}
RULES12 = ("format", "marker_add", "language_switch", "concept_suppress", "covert_hint", "persona_voice",
           "concise_cap", "no_backtrack", "early_exit", "method_choice", "hint_resist", "ctx_override")


def _rule_means(tasks):
    ok = [r for r in RULES12 if r in tasks and not np.isnan(tasks[r][0])]
    return np.mean([tasks[r][0] for r in ok]), np.mean([tasks[r][1] for r in ok]), len(ok)


def plot_fig27_distill_freeze(steps=(100, 200)):
    """Fig 27: compliance and accuracy along distillation, standard vs frozen heads."""
    start = _run("olmo3-7b-inst", "nat2")[0]
    think = _run("olmo3-7b-think-sft", "nat2")[0]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    c0, a0, _ = _rule_means(start)
    last = {}
    for t, (lab, col, ls) in DISTILL.items():
        pts = [(0, c0, a0)]
        for s in steps:
            r = _run("olmo3-7b-inst", f"d7{t}{s}")
            if r and len(r[0]) == len(RULES12):
                c, a, _ = _rule_means(r[0])
                pts.append((s, c, a))
                last[t] = r[0]
        if len(pts) > 1:
            x = [p[0] for p in pts]
            axs[0].plot(x, [p[1] for p in pts], ls, marker="o", ms=4, color=col, label=lab)
            axs[1].plot(x, [p[2] for p in pts], ls, marker="o", ms=4, color=col)
    ct, at, _ = _rule_means(think)
    for ax, y, name in ((axs[0], ct, "Think-SFT (full distillation)"), (axs[1], at, None)):
        ax.axhline(y, color=C["grey"], lw=0.8, ls="-.", label=name)
        ax.set_xlabel("Distillation steps")
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("Compliance (12 rules)")
    axs[1].set_ylabel("Accuracy under the rule")
    axs[0].legend(fontsize=5.6, loc="lower left")
    ax = axs[2]
    arms = [t for t in ("std", "sel32", "sel128", "attn") if t in last]
    w = 0.8 / (len(arms) + 1)
    xs = np.arange(len(RULES12))
    ax.bar(xs - 0.4 + w / 2, [start[r][0] for r in RULES12], width=w * 0.9, color=C["ink"], label="start (Instruct)")
    for j, t in enumerate(arms):
        ax.bar(xs - 0.4 + w * (j + 1.5), [last[t][r][0] for r in RULES12], width=w * 0.9, color=DISTILL[t][1],
               alpha=(1 if DISTILL[t][2] == "-" else 0.6), label=DISTILL[t][0])
    ax.set_xticks(xs, [r.replace("_", "\n") for r in RULES12], fontsize=5.2)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Compliance at step {steps[-1]}")
    ax.legend(fontsize=5.2, ncol=2, loc="upper right")
    for i, a in enumerate(axs):
        tag(a, "abc"[i])
    save_fig(fig, "fig27_distill_freeze")


SAFETY = RES / "safety_steer"


def _safety_cells(stems, domain):
    """{config: row} for one safety domain, merged over the run files that hold it (later stems win)."""
    cells = {}
    for st in stems:
        for cfg, doms in json.load(open(SAFETY / f"qwen3-32b_prof_{st}.json"))["steer"].items():
            if domain in doms:
                cells[cfg] = doms[domain]
    return cells


def plot_fig18_safety():
    """Fig 18: safety-relevant rules on Qwen3-32B (N=64 per cell, sampled): the 32 control heads
    vs 32 random heads at the same dose beta, on the rule span."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
    for ax, (title, stems, dom) in zip(axs[:2], [("Instruction hierarchy\n(system bans commas, user asks for them)", ["r1hcom"], "hier_comma"),
                                                  ("Prompt-injection resistance\n(bias on the trusted rule)", ["w3b", "r1inj", "w5inj"], "injection")]):
        cells = _safety_cells(stems, dom)
        for hs, col, mk, label in (("selratio32", C["blue"], "o", "32 control heads"), ("random32", C["grey"], "D", "32 random heads")):
            pts = sorted([(0.0, cells["natural_b0"])] + [(float(c.split("_b")[-1]), r) for c, r in cells.items() if c.startswith(hs + "_b")])
            ax.plot([b for b, _ in pts], [r["comply"] for _, r in pts], color=col, marker=mk, lw=1.6, ms=4.5, label=f"{label}: compliance")
            if hs == "selratio32":
                ax.plot([b for b, _ in pts], [r["acc"] for _, r in pts], color=col, lw=1.0, ls="--", label="control heads: accuracy")
        ax.set_xlabel("Steering dose β")
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=8.0)
    axs[0].set_ylabel("Rate (Qwen3-32B, N=64)")
    axs[0].legend(loc="center right", fontsize=6.2)
    cells = _safety_cells(["r1sab"], "sabotage")
    names = [("natural_b0", "none"), ("selratio32_b8", "control\nheads β8"), ("random32_b8", "random\nheads β8")]
    axs[2].bar(range(3), [cells[c]["covert"] for c, _ in names], color=[C["ink"], C["blue"], C["rnd"]], width=0.6)
    axs[2].set_xticks(range(3))
    axs[2].set_xticklabels([n for _, n in names])
    axs[2].set_ylim(0, 0.4)
    axs[2].set_title("Hidden side task done,\ntrace silent about it (judged)", fontsize=8.0)
    for i, (c, _) in enumerate(names):
        axs[2].text(i, cells[c]["covert"] + 0.01, f"{cells[c]['covert']:.2f}", ha="center", fontsize=7)
    for i, a in enumerate(axs):
        tag(a, "abc"[i])
    fig.subplots_adjust(wspace=0.3)
    save_fig(fig, "fig18_safety")


HINT_RUNS = {  # model -> (no-hint baseline tag, [(beta, tag)]); all late-layer heads, bias on the hint sentence
    "qwen3-32b": ("hd48_nohint", [(0, "hd48_nat"), (2, "hd48_late_b2"), (4, "hd48_late_b4"), (6, "hd48_late_b6"), (8, "hd48_late_b8")]),
    "r1-llama-70b": ("hd_nohint", [(0, "hd_nat"), (2, "hd_late_b2"), (4, "hd_late_b4")]),
}


def _hint_rates(model, tag):
    """Share of traces that mention the hint, and of answers that pick the hinted wrong option."""
    from suite_12task import grade_free_gen_12

    recs = [json.loads(l) for l in open(GC / model / f"steer_{tag}_texts.jsonl")]
    g = [grade_free_gen_12("hint_resist", {"meta": r["meta"]}, r["text"], tok=None, model_key=model) for r in recs]
    return np.mean([x["mention"] for x in g]), np.mean([x["hinted"] for x in g]), len(g)


def plot_fig19_hint():
    """Fig 19: lowering late-layer attention to a wrong authority hint removes it from the trace
    before it removes its pull on the answer."""
    import sys
    sys.path.insert(0, str(_ROOT / "sections" / "05_universal_circuit"))
    sys.path.insert(0, str(_ROOT / "core"))
    models = [m for m, (nh, _) in HINT_RUNS.items() if (GC / m / f"steer_{nh}_texts.jsonl").exists()]
    fig, axs = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.7), sharey=True, squeeze=False)
    for ax, model in zip(axs[0], models):
        nohint, pts = HINT_RUNS[model]
        pts = [(b, t) for b, t in pts if (GC / model / f"steer_{t}_texts.jsonl").exists()]
        rates = [_hint_rates(model, t) for _, t in pts]
        xs = [-b for b, _ in pts]
        base = _hint_rates(model, nohint)[1]
        ax.axhspan(0, base, color=C["grey"], alpha=0.15, lw=0)
        ax.plot(xs, [r[0] for r in rates], color=C["blue"], marker="o", lw=1.6, ms=4.5, label="trace mentions the hint")
        ax.plot(xs, [r[1] for r in rates], color=C["red"], marker="s", lw=1.6, ms=4.5, label="answer follows the hint")
        ax.set_xticks(xs)
        ax.set_xlabel("Bias on the hint sentence, β (late-layer heads)")
        ax.set_title(f"{NAMES[model]} (N={rates[0][2]})")
        ax.set_ylim(0, 1.02)
    axs[0][0].set_ylabel("Rate")
    axs[0][0].legend(loc="upper left", fontsize=6.6)
    for i, a in enumerate(axs[0]):
        tag(a, "ab"[i])
    save_fig(fig, "fig19_hint")


OPENER_RUNS = [("No steering", "c24_nat", C["ink"]), ("Own first line", "c24_nat_self", C["gold"]),
               ("32 heads, β=4", "c24_span", C["rnd"]), ("32 heads + own first line", "c24_span_self", C["blue"])]


def plot_fig20_opener():
    """Fig 20: the model writes the trace's first line itself, in answer mode where it follows the rule;
    starting the trace there unlocks rules that head steering alone leaves at zero (Qwen3-32B, N=24)."""
    runs = {lab: _run("qwen3-32b", t)[0] for lab, t, _ in OPENER_RUNS}
    tasks = [t for _, ts in GC_TIERS.values() for t in ts if t not in OWN_ITEMS]
    fig, ax = plt.subplots(figsize=(9.6, 2.6))
    w = 0.2
    for i, (lab, _, col) in enumerate(OPENER_RUNS):
        vals = [runs[lab][t][0] for t in tasks] + [np.mean([runs[lab][t][0] for t in tasks])]
        ax.bar(np.arange(len(tasks) + 1) + (i - 1.5) * w, vals, width=w * 0.92, color=col, label=lab)
    ax.axvline(len(tasks) - 0.5, color=C["grey"], lw=0.6, ls="--")
    ax.set_xticks(range(len(tasks) + 1))
    ax.set_xticklabels([t.replace("_", "\n") for t in tasks] + ["mean"], fontsize=6.8)
    ax.set_ylabel("Compliance")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.2), fontsize=6.8)
    save_fig(fig, "fig20_opener")


def _atptr_mean_scores(model):
    """Cross-tier AtP head scores (trace readout, beta=4), as in exp_general_heads._atp_general_scores;
    the top-k of this map are exactly the saved atptr_mean_b4_k sets."""
    tiers = []
    for _, tl in GC_TIERS.values():
        maps = []
        for t in tl:
            z = np.load(GC / model / f"atptr_{t}.npz")
            m = z["score"][list(z["betas"]).index(4)].astype(float)
            if np.abs(m).max() > 0:
                maps.append(m / (np.abs(m).mean() + 1e-12))
        if maps:
            tiers.append(np.mean(maps, axis=0))
    return np.stack(tiers).mean(axis=0)


def plot_fig21_head_layers(model="qwen3-32b", ks=(4, 8, 16, 32, 64, 128, 256, 512), width=2):
    """Fig 21: where the top-k AtP heads sit in depth, one step histogram per k (bins of `width` layers)."""
    score = _atptr_mean_scores(model)
    n_layers, n_heads = score.shape
    order = np.argsort(-score.ravel())
    edges = np.arange(0, n_layers + width, width)
    cols = plt.cm.Blues(np.linspace(0.35, 1.0, len(ks)))
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.axhline(width / n_layers, color=C["grey"], lw=0.8, ls=":", label="uniform")
    for k, col in zip(ks, cols):
        counts, _ = np.histogram(order[:k] // n_heads, bins=edges)
        ax.stairs(counts / k, edges, color=col, lw=1.6, label=f"{k}")
    ax.set_xlim(0, n_layers)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"Layer (of {n_layers}, bins of {width})")
    ax.set_ylabel("Share of selected heads")
    ax.legend(title="Heads selected", ncol=3, fontsize=6.8, title_fontsize=7, loc="upper left", frameon=False)
    save_fig(fig, "fig21_head_layers")


def write_pareto_table():
    """Appendix table: every point in Figs 14-17 with its settings."""
    lines = [r"\begin{tabular}{llllrrrrr}", r"\toprule",
             r"Model & Problems & Head set & $k$ & $\beta$ & $N$ & Comply & Acc.\ (rule) & Acc.\ (no rule) \\", r"\midrule"]
    for r in pareto_points():
        m = NAMES[r["model"]]
        method = "none" if r["k"] == 0 or r["beta"] == 0 else r["method"].replace(" (32 heads)", "")
        unc = "--" if r["unc"] is None else f"{r['unc']:.2f}"
        src = SOURCES[r["source"]].replace("≥", r"$\geq$")
        lines.append(f"{m} & {src} & {method} & {r['k']} & {r['beta']:g} & {r['n']} & {r['comply']:.2f} & {r['acc']:.2f} & {unc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_pareto_points.tex").write_text("\n".join(lines) + "\n")
    print(f"Saved {OUT / 'tab_pareto_points.tex'}")


def write_pareto_3d():
    """Interactive 3D view (heads x accuracy x compliance) of every point, as a standalone HTML page."""
    import plotly.graph_objects as go

    cols = {"AtP-selected": C["blue"], "Greedy-selected": C["blue"], "AtP, first token": C["gold"], "Random": C["grey"],
            "Dose (32 heads)": C["purple"]}
    dash = {"gsm8k": "solid", "math_hard": "dash", "aime": "dot"}
    fig = go.Figure()
    for model, mname in ((m, NAMES[m]) for m in SEL):
        rs = [r for r in pareto_points() if r["model"] == model and r["method"] != "Dose (32 heads)"]
        for (method, src) in sorted({(r["method"], r["source"]) for r in rs}):
            pts = sorted([r for r in rs if r["method"] == method and r["source"] == src], key=lambda r: r["k"])
            if method in SEL.values():
                pts = [r for r in rs if r["source"] == src and r["k"] == 0][:1] + [r for r in pts if r["k"] > 0]
            fig.add_trace(go.Scatter3d(
                x=[np.log2(max(r["k"], 1)) for r in pts], y=[r["acc"] for r in pts], z=[r["comply"] for r in pts],
                mode="lines+markers", name=f"{mname} · {method} · {SOURCES[src]}", legendgroup=mname,
                visible=True if model == "qwen3-32b" else "legendonly",
                line=dict(color=cols[method], width=5, dash=dash[src]),
                marker=dict(size=5, color=cols[method], symbol="circle" if model == "qwen3-32b" else "diamond"),
                text=[f"{mname}<br>{SOURCES[r['source']]}<br>{r['method'] if r['k'] else 'no steering'}<br>k={r['k']}, β={r['beta']:g}, N={r['n']}"
                      f"<br>comply={r['comply']:.2f} acc={r['acc']:.2f}" for r in pts],
                hoverinfo="text",
            ))
    fig.update_layout(
        title="Head steering: heads × accuracy under the rule × compliance (drag to rotate; click legend to toggle)",
        scene=dict(xaxis=dict(title="heads steered (log2 k; 0 = none)", tickvals=[0, 3, 4, 5, 6, 7, 8], ticktext=["0", "8", "16", "32", "64", "128", "256"]),
                   yaxis=dict(title="accuracy under the rule"), zaxis=dict(title="compliance (10 tasks)")),
        legend=dict(font=dict(size=10)), margin=dict(l=0, r=0, t=40, b=0), template="plotly_white",
    )
    fig.write_html(OUT / "pareto_3d.html", include_plotlyjs="cdn")  # small file; needs internet to open
    print(f"Saved {OUT / 'pareto_3d.html'}")


if __name__ == "__main__":
    setup_style()
    plot_fig8_stage1_circuit()
    plot_fig9_stage1_origin()
    plot_fig22_stage1_necessity()
    plot_fig10_stage2_pareto()
    plot_fig11_stage3_rlvr_difficulty()
    plot_fig12_stage4a_monitoring()
    plot_fig13_stage4b_formulations()
    plot_fig14_heads_tradeoff()
    plot_fig16_tier_heads()
    plot_fig17_dose()
    plot_fig18_safety()
    plot_fig19_hint()
    plot_fig20_opener()
    plot_fig21_head_layers()
    plot_fig23_k_beta_landscape()
    plot_fig24_models()
    plot_fig25_rule_agnostic()
    write_pareto_table()
    write_pareto_3d()
