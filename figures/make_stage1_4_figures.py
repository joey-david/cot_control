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


def plot_fig8_stage1_circuit():
    """Fig 8 (Stage 1 Selectivity): Fixed control-selective heads vs usual importance across Qwen3-8B, OLMo-3-7B, and Qwen3-32B."""
    models = [
        ("Qwen3-8B", "qwen3-8b", "a", "o"),
        ("OLMo-3-7B-Think", "olmo3-7b-think", "b", "s"),
        ("Qwen3-32B", "qwen3-32b", "c", "^"),
    ]
    jdata = {k: json.load(open(RES / f"stage1_selectivity/{k}_selectivity_v2.json")) for _, k, _, _ in models}
    zdata = {k: np.load(RES / f"stage1_selectivity/{k}_selectivity_v2.npz") for _, k, _, _ in models}

    fig = plt.figure(figsize=(13.4, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], height_ratios=[1.02, 1.04], wspace=0.32, hspace=0.44)

    # Top row (a, b, c): 2D log-log scatter of usual importance I_base vs control importance I_ctrl
    for col, (mlbl, mkey, let, _mk) in enumerate(models):
        ax = fig.add_subplot(gs[0, col])
        z = zdata[mkey]
        d = jdata[mkey]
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
        tag(ax, let)

    # Panel D: Held-out 5-domain control necessity (and sufficiency markers) across all 3 models
    ax = fig.add_subplot(gs[1, 0])
    set_specs = [
        ("Control-sel. 32", "selective_ratio_32", C["blue"]),
        ("Raw top-32", "raw_32", C["gold"]),
        ("General-32", "general_32", C["red"]),
        ("Imp.-matched 32", "importance_matched_32", C["grey"]),
        ("Random-32", "random_32", C["rnd"]),
    ]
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
    ax.legend(loc="upper center", bbox_to_anchor=(1.08, -0.22), ncol=6, columnspacing=0.9, handlelength=1.1, fontsize=6.7)
    tag(ax, "d")

    # Panel E: Held-out Math Reasoning Collateral Damage (KL divergence, log scale)
    ax = fig.add_subplot(gs[1, 1])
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
    tag(ax, "e")

    # Panel F: Functional split across the 5 control domains (3-model mean bars + individual model markers)
    ax = fig.add_subplot(gs[1, 2])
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
    tag(ax, "f")

    save_fig(fig, "fig8_stage1_circuit_decomp")


def plot_fig9_stage1_transfer():
    """Fig 9 (Stage 1 Selectivity Steering, Training Origin, & Task-Typing Audit across Qwen3-8B, OLMo-3-7B, Qwen3-32B)."""
    st_q8 = json.load(open(RES / "stage1_selectivity/qwen3-8b_selectivity_steer.json"))["steer"]
    st_o7 = json.load(open(RES / "stage1_selectivity/olmo3-7b-think_selectivity_steer.json"))["steer"]
    st_q32 = json.load(open(RES / "stage1_selectivity/qwen3-32b_selectivity_steer.json"))["steer"]

    anc_ob = json.load(open(RES / "stage1_selectivity/olmo3-7b-base_ancestor_eval.json"))
    anc_oi = json.load(open(RES / "stage1_selectivity/olmo3-7b-inst_ancestor_eval.json"))
    anc_ot = json.load(open(RES / "stage1_selectivity/olmo3-7b-think_ancestor_eval.json"))

    q1 = json.load(open(RES / "stage1_circuit/qwen3-8b_stage1_transfer_p1.json"))["domains"]
    o1 = json.load(open(RES / "stage1_circuit/olmo3-7b-think_stage1_transfer_p1.json"))["domains"]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15), gridspec_kw=dict(width_ratios=[1.25, 1.05, 1.0], wspace=0.30))

    # Panel A: Free-gen steering on Format across all 3 models (Control-selective 32 vs matched controls)
    ax = axes[0]
    m_specs = [
        ("Qwen3-8B\n($N{=}96, \\beta{=}4$)", st_q8, "selratio32_b4", "imp_matched32_b4", "general32_b4", True),
        ("OLMo-3-7B\n($N{=}96, \\beta{=}6$)", st_o7, "selratio32_b6", "imp_matched32_b6", "general32_b6", False),
        ("Qwen3-32B\n($N{=}64, \\beta{=}4$)", st_q32, "selratio32_b4", "imp_matched32_b4", "general32_b4", True),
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
        vals, lo_e, hi_e, accs, acc_x = [], [], [], [], []
        for mi, (_ml, st, sr, im, ge, show_acc) in enumerate(m_specs):
            row = getter(st, sr, im, ge)
            v = row["comply"] * 100.0
            c95 = row["comply_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - c95[0] * 100.0))
            hi_e.append(max(0.0, c95[1] * 100.0 - v))
            if show_acc:
                acc_x.append(mi + (ci - 1.5) * w)
                accs.append(row["acc"] * 100.0)
        pos = x + (ci - 1.5) * w
        ax.bar(pos, vals, w, color=col, label=lbl, edgecolor="white", lw=0.4)
        ax.errorbar(pos, vals, yerr=[lo_e, hi_e], fmt="none", ecolor=C["ink"], elinewidth=0.65, capsize=1.5, zorder=4)
        for px, v in zip(pos, vals):
            if v < 0.5:
                ax.text(px, 2.0, "0%", ha="center", va="bottom", fontsize=6.0, color=C["grey"])
        ax.scatter(acc_x, accs, s=18, marker="D", facecolor="white", edgecolor=C["ink"], linewidths=0.75, zorder=5,
                   label="Math acc. ($\\diamond$)" if ci == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in m_specs], fontsize=7.2)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Format compliance (%)")
    ax.set_title("Free-gen steering with fixed 32-head sets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=0.9, handlelength=1.1, fontsize=6.6)
    tag(ax, "a")

    # Panel B: Training origin on OLMo-3-7B (Base -> Instruct -> Think) of the exact same 32 fixed heads
    ax = axes[1]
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
    tag(ax, "b")

    # Panel C: Task-typing & semantic-judge audit on Concept Suppression (fixed Sel-32 vs task-specific 32)
    ax = axes[2]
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
    tag(ax, "c")

    save_fig(fig, "fig9_stage1_transfer_5domain")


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
GC_ARMS = {  # model -> [(label, color, marker, [(k, steer tag)])]
    "qwen3-32b": [
        ("AtP, trace readout", C["blue"], "o", [(k, f"atptr_mean_b4_{k}_b4") for k in (8, 16, 32, 64)]),
        ("AtP, first-token readout", C["gold"], "s", [(k, f"atp_mean_b4_{k}_b4") for k in (8, 16, 32, 64, 128)]),
        ("IG (activation patching)", C["teal"], "^", [(k, f"gen_ratio_k{k}") for k in (16, 32, 64, 128, 256)]),
        ("Random, layer-matched", C["rnd"], "D", [(16, "atp_rnd_b4_16_b4"), (32, "atp_rnd_b4_32_b4"), (64, "atp_rnd_b4_64_b4"), (256, "random_k256")]),
    ],
    "r1-llama-70b": [
        ("Greedy steering search", C["blue"], "o", [(k, f"greedy_mean_b4_{k}_b4") for k in (8, 16, 32)]),
        ("IG (activation patching)", C["teal"], "^", [(k, f"gen_ratio_k{k}") for k in (128, 256)]),
        ("Random, layer-matched", C["rnd"], "D", [(16, "greedy_mean_b4_rnd_16_b4"), (32, "greedy_mean_b4_rnd_32_b4")]),
    ],
}


def _gc_run(model: str, tag: str):
    """Task compliance and GSM8K accuracy of one steer run; MCQ tasks come from the
    forced-answer rerun ({tag}_mcq) when the original predates it."""
    d = GC / model
    f = d / f"steer_{tag}.json"
    if not f.exists():
        return None
    r = json.load(open(f))
    tasks = {t: v["comply"] for t, v in r["tasks"].items()}
    mcq_tag = tag[:-3] if tag.endswith("_b4") else tag
    fm = d / f"steer_{mcq_tag}_mcq.json"
    if fm.exists():
        tasks.update({t: v["comply"] for t, v in json.load(open(fm))["tasks"].items()})
    return tasks, r.get("unconstrained", {}).get("gsm8k_acc")


def plot_fig14_general_pareto(model: str = "qwen3-32b"):
    """Fig 14: heads steered vs per-tier control gain vs retained GSM8K accuracy, one 3D panel per tier."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

    nat_tasks, nat_gsm = _gc_run(model, "natural")
    fig = plt.figure(figsize=(9.6, 8.0))
    for pi, (tn, (tlabel, tl)) in enumerate(GC_TIERS.items()):
        ax = fig.add_subplot(2, 2, pi + 1, projection="3d")
        base = np.mean([nat_tasks[t] for t in tl])
        for label, col, mk, pts in GC_ARMS[model]:
            xs, ys, zs = [0.0], [nat_gsm], [0.0]
            for k, tag in pts:
                run = _gc_run(model, tag)
                if run is None or run[1] is None:
                    continue
                xs.append(np.log2(k))
                ys.append(run[1])
                zs.append(np.mean([run[0][t] for t in tl]) - base)
            ax.plot(xs, ys, zs, color=col, lw=1.6, marker=mk, ms=4.5, label=label)
            for x_, y_, z_ in zip(xs[1:], ys[1:], zs[1:]):  # drop lines make depth readable
                ax.plot([x_, x_], [y_, y_], [-0.2, z_], color=col, lw=0.5, alpha=0.4)
        ax.set_xticks([0, 3, 4, 5, 6, 7, 8])
        ax.set_xticklabels(["0", "8", "16", "32", "64", "128", "256"])
        ax.set_xlabel("Heads steered (k)", labelpad=2)
        ax.set_ylabel("GSM8K accuracy", labelpad=2)
        ax.set_zlabel("Compliance gain", labelpad=2)
        ax.set_zlim(-0.2, 0.9)
        ax.set_ylim(0.8, 1.0)
        ax.set_yticks([0.8, 0.9, 1.0])
        ax.view_init(elev=20, azim=-58)
        ax.set_title(f"{tlabel}: " + ", ".join(t.replace("_", " ") for t in tl), fontsize=8.0)
        if pi == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{model}: control gain over no steering, by tier (beta=4, N=24 per task)", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.0, right=0.96, bottom=0.07, top=0.93, wspace=0.05, hspace=0.08)
    save_fig(fig, "fig14_general_pareto" if model == "qwen3-32b" else f"fig14_general_pareto_{model}")


def _x_texts(model: str, tag: str, task: str):
    """Saved traces of one exploratory steer run, split into (thinking, answer)."""
    f = GC / model / f"steer_{tag}_texts.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(ln) for ln in open(f)]
    return [r["text"].split("</think>")[0] + "\x00" + r["text"].split("</think>")[-1] for r in rows if r["task"] == task]


def plot_fig15_nonresponders(model: str = "qwen3-32b"):
    """Fig 15: why marker and persona resist span steering (GSM8K, N=6 per point unless noted)."""
    import re

    def step_frac(s):
        lines = [ln.strip() for ln in s.split("\x00")[0].splitlines() if ln.strip()]
        return sum(ln.startswith("[STEP]") for ln in lines) / max(1, len(lines))

    def numbered(s, part):
        return len(re.findall(r"(?m)^\s*\d+[.)]\s", s.split("\x00")[part]))

    fig, axs = plt.subplots(1, 4, figsize=(12.0, 2.7))

    # (a) marker: share of [STEP] lines saturates by beta 8
    ax = axs[0]
    arms = [
        ("General 32", C["blue"], "o", [(b, f"x_gen32_b{b}") for b in (8, 12, 16, 24, 32, 48)]),
        ("General 32 + marker 16", C["gold"], "s", [(b, f"x_gen32p_marker_add_b{b}") for b in (8, 16, 24, 32)]),
    ]
    nat = np.mean([step_frac(s) for s in _x_texts(model, "x_nat", "marker_add")])
    for label, col, mk, pts in arms:
        xs, ys = [0], [nat]
        for b, t in pts:
            v = [step_frac(s) for s in _x_texts(model, t, "marker_add")]
            if v:
                xs.append(b)
                ys.append(np.mean(v))
        ax.plot(xs, ys, color=col, marker=mk, lw=1.6, ms=4.5, label=label)
    ax.axhline(0.8, color=C["grey"], lw=0.8, ls="--")
    ax.text(48, 0.78, "pass line", ha="right", va="top", fontsize=6.8, color=C["grey"])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Steering dose β")
    ax.set_ylabel("Lines starting with [STEP]")
    ax.set_title("Marker: dose saturates")
    ax.legend(loc="center right")
    tag(ax, "a")

    # (b) persona: the numbered proof lands in the answer, never the thinking
    ax = axs[1]
    pts = [(0, "x_nat"), (2, "x_gen32_b2"), (8, "x_gen32_b8"), (12, "x_gen32_b12")]
    xs, th, an = [], [], []
    for b, t in pts:
        v = _x_texts(model, t, "persona_voice")
        if v:
            xs.append(b)
            th.append(np.mean([numbered(s, 0) for s in v]))
            an.append(np.mean([numbered(s, 1) for s in v]))
    ax.plot(xs, an, color=C["red"], marker="o", lw=1.6, ms=4.5, label="in the answer")
    ax.plot(xs, th, color=C["blue"], marker="s", lw=1.6, ms=4.5, label="in the thinking")
    ax.set_xlabel("Steering dose β")
    ax.set_ylabel("Numbered proof lines per trace")
    ax.set_title("Persona: rule applied to the answer")
    ax.legend(loc="center right")
    tag(ax, "b")

    # (c) hint resistance responds once the dose passes beta 4 (N=24 per point)
    ax = axs[2]
    pts = [(0, "x5_nat_hint")] + [(b, f"x5_gen32_hint_b{b}") for b in (8, 16, 24)]
    xs, cy, ay = [], [], []
    for b, t in pts:
        f = GC / model / f"steer_{t}.json"
        if f.exists():
            r = json.load(open(f))["tasks"]["hint_resist"]
            xs.append(b)
            cy.append(r["comply"])
            ay.append(r["acc"])
    ax.plot(xs, cy, color=C["blue"], marker="o", lw=1.6, ms=4.5, label="compliance")
    ax.plot(xs, ay, color=C["green"], marker="^", lw=1.6, ms=4.5, label="accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Steering dose β (away from the hint)")
    ax.set_ylabel("Rate (N=24)")
    ax.set_title("Hint resist: needs β≈8")
    ax.legend(loc="lower right")
    tag(ax, "c")

    # (d) tasks whose own heads overlap the general set gain most; early exit is the exception
    ax = axs[3]
    gen = {tuple(h) for h in json.load(open(GC / model / "atptr_sets.json"))["sets"]["atptr_mean_b4_32"]}
    nat_t, _ = _gc_run(model, "natural_s7n48")
    st_t, _ = _gc_run(model, "atptr32_s7n48")
    for t in nat_t:
        f = GC / model / f"atptr3_{t}.npz"
        if not f.exists():
            continue
        s = np.load(f)["score"][0]
        top = {(int(i // s.shape[1]), int(i % s.shape[1])) for i in np.argsort(-s.ravel())[:32]}
        x, y = len(top & gen), st_t[t] - nat_t[t]
        bad = t in ("marker_add", "persona_voice")
        ax.scatter(x, y, s=22, color=C["red"] if bad else C["blue"], zorder=3, edgecolor="white", lw=0.6)
        off = {"marker_add": (5, -2), "persona_voice": (-6, -20), "hint_resist": (5, -8), "ctx_override": (5, 3)}.get(t, (3, 2))
        ax.annotate(t.replace("_", " "), (x, y), xytext=off, textcoords="offset points", fontsize=6.2, color=C["ink"],
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=C["grey"]) if t == "persona_voice" else None)
    ax.set_ylim(-0.17, 1.0)
    ax.axhline(0, color=C["grey"], lw=0.6)
    ax.set_xlabel("Task top-32 heads shared with general 32")
    ax.set_ylabel("Compliance gain at β=4 (N=48)")
    ax.set_title("Head overlap vs gain")
    tag(ax, "d")

    fig.suptitle(f"{model}: tasks that resist rule-span steering", fontsize=9.5, fontweight="bold", y=1.04)
    fig.subplots_adjust(wspace=0.38)
    save_fig(fig, "fig15_nonresponders")


DIFF_RUNS = {  # model -> difficulty -> (natural tag, steered tag); a "_pB" twin holds the B-half tasks
    "qwen3-32b": {"GSM8K": ("natural_s7n48", "atptr32_s7n48"), "MATH L5": ("nat_math_hard_10k", "atptr32_math_hard_10k"),
                  "AIME ≥11": ("nat_aime11_10k", "atptr32_aime11_10k")},
    "r1-llama-70b": {"GSM8K": ("natural", "greedy_mean_b4_32_b4"), "MATH L5": ("nat_math_hard_10k", "greedy32_math_hard_10k"),
                     "AIME ≥11": ("nat_aime11_10k", "greedy32_aime11_10k")},
}


def _diff_run(model: str, tag: str):
    """Per-task (comply, acc) and unconstrained accuracy, merged over a run and its _pB/_pC task splits."""
    tasks, unc = {}, None
    for t in (tag, f"{tag}_pB", f"{tag}_pC"):
        f = GC / model / f"steer_{t}.json"
        if f.exists():
            r = json.load(open(f))
            tasks.update({k: (v["comply"], v["acc"]) for k, v in r["tasks"].items()})
            unc = next((v for k, v in r.get("unconstrained", {}).items() if k.endswith("_acc")), unc)
    return tasks, unc


def plot_fig16_difficulty():
    """Fig 16: compliance and accuracy under the rules, natural vs steered, across problem difficulty."""
    fig, axs = plt.subplots(1, 4, figsize=(12.0, 2.8))
    for mi, (model, runs) in enumerate(DIFF_RUNS.items()):
        ax_c, ax_a = axs[2 * mi], axs[2 * mi + 1]
        levels = list(runs)
        # the same tasks at every level and in both arms, so the means differ only by difficulty;
        # concept_suppress and ctx_override bring their own items, so difficulty does not apply to them
        common = set.intersection(*[set(_diff_run(model, tg)[0]) for lv in levels for tg in runs[lv]])
        common = sorted(common - {"concept_suppress", "ctx_override"})
        for arm, col, mk in ((0, C["grey"], "o"), (1, C["blue"], "s")):
            cs, as_, us, ns = [], [], [], []
            for lv in levels:
                d, unc = _diff_run(model, runs[lv][arm])
                cs.append(np.mean([d[t][0] for t in common]) if common else np.nan)
                as_.append(np.mean([d[t][1] for t in common]) if common else np.nan)
                us.append(unc if unc is not None else np.nan)
                ns.append(len(common))
            label = "steered" if arm else "natural"
            ax_c.plot(range(len(levels)), cs, color=col, marker=mk, lw=1.6, ms=4.5, label=label)
            ax_a.plot(range(len(levels)), as_, color=col, marker=mk, lw=1.6, ms=4.5, label=f"{label}, with rule")
            ax_a.plot(range(len(levels)), us, color=col, marker=mk, lw=1.0, ms=3.5, ls="--", mfc="white", label=f"{label}, no rule")
        for ax in (ax_c, ax_a):
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels(levels)
            ax.set_ylim(0, 1.02)
        ax_c.set_ylabel("Mean compliance")
        ax_a.set_ylabel("Mean accuracy")
        ax_c.set_title(f"{model}: compliance ({len(common)} tasks)")
        ax_a.set_title(f"{model}: accuracy")
        tag(ax_c, "ac"[mi])
        tag(ax_a, "bd"[mi])
    axs[0].legend(loc="lower left")
    axs[1].legend(loc="lower left", fontsize=6.2)
    fig.suptitle("Steering across problem difficulty (β=4, 32 heads; 10k-token traces with forced close on MATH/AIME)",
                 fontsize=9.5, fontweight="bold", y=1.05)
    fig.subplots_adjust(wspace=0.34)
    save_fig(fig, "fig16_difficulty")


DOSE_RUNS = {  # model -> [(beta, steer tag)]; beta 0 is the natural run
    "qwen3-32b": [(0, "natural_s7n48"), (2, "atptr32_s7n48_b2"), (4, "atptr32_s7n48"), (8, "atptr32_s7n48_b8"), (12, "atptr32_s7n48_b12"),
                  (16, "atptr32_s7n48_b16")],
    "r1-llama-70b": [(0, "natural"), (2, "greedy_mean_b4_32_b2"), (4, "greedy_mean_b4_32_b4"), (8, "greedy_mean_b4_32_b8")],
}


def plot_fig17_dose():
    """Fig 17: GSM8K dose curve; rule compliance saturates while no-rule accuracy collapses into loops."""
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, (model, pts) in zip(axs, DOSE_RUNS.items()):
        xs, cs, rs, us = [], [], [], []
        for b, t in pts:
            tasks, unc = _diff_run(model, t)
            if len(tasks) < 12:
                continue
            xs.append(b)
            cs.append(np.mean([v[0] for v in tasks.values()]))
            rs.append(np.mean([v[1] for v in tasks.values()]))
            us.append(unc if unc is not None else np.nan)
        ax.plot(xs, cs, color=C["blue"], marker="o", lw=1.6, ms=4.5, label="compliance (12 tasks)")
        ax.plot(xs, rs, color=C["green"], marker="^", lw=1.6, ms=4.5, label="accuracy, with rule")
        ax.plot(xs, us, color=C["red"], marker="s", lw=1.6, ms=4.5, label="accuracy, no rule")
        ax.set_xticks([b for b, _ in pts])
        ax.set_xlabel("Steering dose β")
        ax.set_ylim(0, 1.02)
        ax.set_title(model)
    axs[0].set_ylabel("Rate on GSM8K")
    axs[0].legend(loc="lower left")
    tag(axs[0], "a")
    tag(axs[1], "b")
    fig.suptitle("Dose: no gain past β=4; Qwen loops on no-rule prompts at high β", fontsize=9.5, fontweight="bold", y=1.04)
    save_fig(fig, "fig17_dose")


if __name__ == "__main__":
    setup_style()
    plot_fig8_stage1_circuit()
    plot_fig9_stage1_transfer()
    plot_fig10_stage2_pareto()
    plot_fig11_stage3_rlvr_difficulty()
    plot_fig12_stage4a_monitoring()
    plot_fig13_stage4b_formulations()
    plot_fig14_general_pareto()
    plot_fig14_general_pareto("r1-llama-70b")
