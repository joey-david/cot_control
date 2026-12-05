"""Generate publication-quality vector PDF + PNG summary figures for Sections 01-04."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_BASE = Path(__file__).resolve().parent
_ROOT = _BASE.parent if (_BASE.name == "figures" and (_BASE.parent / "results").exists()) else _BASE
RES = _ROOT / "results"
OUT = _ROOT / "figures"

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


def setup_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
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


def tag(ax, letter, x=-0.10, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="right", color=C["ink"])


def jload(rel):
    with open(RES / rel) as f:
        return json.load(f)


def _mv(x):
    return float(x["mean"]) if isinstance(x, dict) else float(x)


def save_fig(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {OUT / name}.[pdf|png]")


def plot_fig1_sec01_repaired():
    """Fig 1: Unfiltered S01 pooled_R vs pooled_R_cond with orthogonal-grad & same-lemma baselines."""
    l_rep = jload("sec01_repaired/llama3.1-8b_opreg_repaired.json")
    q_rep = jload("sec01_repaired/qwen3-8b_opreg_repaired.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), gridspec_kw=dict(wspace=0.28))

    ax = axes[0]
    arms = [
        ("Full $\\Delta h$", "full_delta"),
        ("$\\Delta h_{\\perp\\nabla}$\n(dose)", "delta_perp_grad_dose"),
        ("Output-only\n(mask $X$)", "output_only"),
        ("Grad $-\\alpha\\hat{g}$\n(dose)", "grad_neg_dose"),
        ("Random\n(norm)", "random_norm_matched"),
    ]
    x = np.arange(len(arms))
    w = 0.20
    la = l_rep["layers"]["L22_hs23"]["unfiltered_all"]
    qa = q_rep["layers"]["L25_hs26"]["unfiltered_all"]
    series = [
        ("Llama L22 pooled $R$", [la[k]["pooled_R_full"] for _, k in arms], C["blue_soft"], C["blue"]),
        ("Llama L22 pooled $R_{\\mathrm{cond}}$", [la[k]["pooled_R_cond"] for _, k in arms], C["blue"], C["ink"]),
        ("Qwen3 L25 pooled $R$", [qa[k]["pooled_R_full"] for _, k in arms], C["red_soft"], C["red"]),
        ("Qwen3 L25 pooled $R_{\\mathrm{cond}}$", [qa[k]["pooled_R_cond"] for _, k in arms], C["red"], C["ink"]),
    ]
    for si, (lbl, ys, fc, ec) in enumerate(series):
        bars = ax.bar(x + (si - 1.5) * w, ys, width=w, facecolor=fc, edgecolor=ec, linewidth=0.7, label=lbl)
        for b, v in zip(bars, ys):
            va = "bottom" if v >= 0 else "top"
            dy = 0.025 if v >= 0 else -0.025
            v_str = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v + dy, v_str, ha="center", va=va, fontsize=5.6, rotation=90)
    ax.axhline(0.0, color=C["ink"], linewidth=0.7)
    ax.set_xticks(x, [a[0] for a in arms], fontsize=6.8)
    ax.set_ylim(-0.68, 1.22)
    ax.set_ylabel(r"Unfiltered pooled recovery ($R$ vs. $R_{\mathrm{cond}}$)")
    ax.set_title("Unfiltered attribution against orthogonal-grad & random baselines")
    ax.legend(loc="upper right", fontsize=6.2, ncol=2)
    tag(ax, "a")

    ax = axes[1]
    arms_b = [
        ("Grad $-\\alpha\\hat{g}$", "grad_neg_dose"),
        ("Random", "random_norm_matched"),
        ("Output-only", "output_only"),
        ("$\\Delta h_{\\perp\\nabla}$", "delta_perp_grad_dose"),
        ("Full $\\Delta h$", "full_delta"),
    ]
    xb = np.arange(len(arms_b))
    lines_b = [
        ("Llama L22 (N=282)", l_rep["layers"]["L22_hs23"]["unfiltered_all"], C["blue"], "-o"),
        ("Llama L29 (N=282)", l_rep["layers"]["L29_hs30"]["unfiltered_all"], C["teal"], "--s"),
        ("Qwen3 L25 (N=285)", q_rep["layers"]["L25_hs26"]["unfiltered_all"], C["red"], "-^"),
        ("Qwen3 L28 (N=285)", q_rep["layers"]["L28_hs29"]["unfiltered_all"], C["purple"], "--D"),
    ]
    for lbl, arm_dict, col, fmt in lines_b:
        ys = [_mv(arm_dict[k]["kl_cond_reduction_nats"]) for _, k in arms_b]
        ax.plot(xb, ys, fmt, color=col, linewidth=1.7, markersize=5.0, label=lbl)
    ax.axhline(0.0, color=C["grey"], linestyle=":", linewidth=0.9)
    ax.set_xticks(xb, [a[0] for a in arms_b], fontsize=6.9)
    ax.set_ylim(-0.34, 0.58)
    ax.set_ylabel(r"Conditional KL reduction $\Delta\mathrm{KL}_{\mathrm{cond}}$ (nats, $\uparrow$ better)")
    ax.set_title("Unfiltered conditional shift across both families & depths")
    ax.legend(loc="upper left", fontsize=6.5)
    tag(ax, "b")

    save_fig(fig, "fig1_sec01_repaired")


def plot_fig2_sec02_two_stage():
    """Fig 2: Cross-context two-stage circuit, rank basis scaling, and FormatLoc late_attn separation."""
    lt = jload("sec02_transplant/llama3.1-8b_heldout_transplant.json")
    qt = jload("sec02_transplant/qwen3-8b_heldout_transplant.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), gridspec_kw=dict(wspace=0.30))

    # Panel A: Cross-context net (dlogp_donor_sub - dlogp_recip_sub)
    ax = axes[0]
    stages = [
        ("Wrong-rule\nheads", "cross_wrong_rule__top_heads"),
        ("Top heads\n($\\Delta$ swap)", "cross_delta_swap__top_heads"),
        ("Attn band\n($\\Delta$ swap)", "cross_delta_swap__attn_band"),
        ("MLP band\n($\\Delta$ swap)", "cross_delta_swap__mlp_band"),
        ("Peak resid\n($\\Delta$ swap)", "cross_delta_swap__resid_peak"),
    ]
    xs = np.arange(len(stages))
    w = 0.34
    for mlbl, td, col, off in [
        ("Llama-3.1-8B (N=49 lemmas)", lt["cross_transplant_summary"], C["blue"], -w / 2),
        ("Qwen3-8B (N=49 lemmas)", qt["cross_transplant_summary"], C["red"], +w / 2),
    ]:
        ys, lo, hi = [], [], []
        for _, k in stages:
            if "net_donor_minus_recip" in td[k]:
                v = td[k]["net_donor_minus_recip"]
                m, c_lo, c_hi = v["mean"], v["ci95"][0], v["ci95"][1]
            else:
                v = td[k]["d_log_odds_rw"]
                m, c_lo, c_hi = -v["mean"], -v["ci95"][1], -v["ci95"][0]
            ys.append(m)
            lo.append(m - c_lo)
            hi.append(c_hi - m)
        bars = ax.bar(xs + off, ys, width=w, color=col, alpha=0.9, label=mlbl, yerr=[lo, hi], capsize=2.8, error_kw=dict(lw=0.9, color=C["ink"]))
        for idx_s, (b, v) in enumerate(zip(bars, ys)):
            if v >= 0:
                ax.text(b.get_x() + b.get_width() / 2, v + hi[idx_s] + 0.05, f"{v:+.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v - lo[idx_s] - 0.05, f"{v:+.2f}", ha="center", va="top", fontsize=5.8, fontweight="bold")
    ax.axhline(0.0, color=C["ink"], linewidth=0.75)
    ax.set_xticks(xs, [s[0] for s in stages], fontsize=6.8)
    ax.set_ylim(-1.25, 2.30)
    ax.set_ylabel(r"$\Delta\log P(\mathrm{donor\ sub}) - \Delta\log P(\mathrm{recip\ sub})$")
    ax.set_title("Polysemy swap: heads carry generic rule;\nlate resid binds choice", fontsize=8.5)
    ax.text(0.03, 0.96, "$(+)$ Donor sub favored\n$(-)$ Recip own sub favored", transform=ax.transAxes, va="top", ha="left", fontsize=6.3, color=C["grey"])
    ax.legend(loc="lower right", fontsize=6.3)
    tag(ax, "a")

    # Panel B: Basis rank scaling on held-out 49 lemmas
    ax = axes[1]
    ranks = [1, 4, 16, 64, 128]
    xr = np.arange(len(ranks))
    for lbl, bdict, key_pref, col, fmt in [
        ("Llama proj SVD upper", lt["basis_upper_bound_summary"], "proj_upper", C["blue"], "-o"),
        ("Qwen3 proj SVD upper", qt["basis_upper_bound_summary"], "proj_upper", C["red"], "-s"),
        ("Llama pred ($W_U$+ctx)", lt["basis_upper_bound_summary"], "pred_wu_ctx", C["teal"], "--o"),
        ("Qwen3 pred ($W_U$+ctx)", qt["basis_upper_bound_summary"], "pred_wu_ctx", C["gold"], "--s"),
    ]:
        ys = [bdict[f"{key_pref}_r{r}"]["R_cond"]["mean"] for r in ranks]
        ax.plot(xr, ys, fmt, color=col, linewidth=1.65, markersize=4.6, label=lbl)
    ax.axhline(0.0, color=C["grey"], linestyle=":", linewidth=0.8)
    ax.set_xticks(xr, [str(r) for r in ranks])
    ax.set_xlabel("Subspace rank $r$")
    ax.set_ylabel(r"Held-out conditional recovery $R_{\mathrm{cond}}$")
    ax.set_ylim(-0.15, 0.50)
    ax.set_title("Shared subspace scales with rank;\nlinear prediction limited", fontsize=8.6)
    ax.legend(loc="upper left", fontsize=6.3)
    tag(ax, "b")

    # Panel C: Format-rule localization (mid_attn vs late_attn vs late_mlp fraction of natural shift)
    ax = axes[2]
    fl_l = lt["format_rule_localization"]
    fl_q = qt["format_rule_localization"]
    cats_c = [
        ("Llama\nlowercase", fl_l["lowercase"]),
        ("Llama\nno_commas", fl_l["no_commas"]),
        ("Qwen3\nlowercase", fl_q["lowercase"]),
        ("Qwen3\nno_commas", fl_q["no_commas"]),
    ]
    xc = np.arange(len(cats_c))
    wb = 0.25
    for bi, (blbl, bkey, col) in enumerate([
        ("Mid attn ($L_{1/3..2/3}$)", "mid_attn", C["gold"]),
        ("Late attn ($L_{2/3..L}$)", "late_attn", C["blue"]),
        ("Late MLP ($L_{2/3..L}$)", "late_mlp", C["purple"]),
    ]):
        ys = [fv["band_d_log_odds"][bkey] / max(fv["natural_d_log_odds_mean"], 1e-6) for _, fv in cats_c]
        bs = ax.bar(xc + (bi - 1) * wb, ys, width=wb, color=col, alpha=0.9, label=blbl)
        for b, v in zip(bs, ys):
            va = "bottom" if v >= 0 else "top"
            dy = 0.02 if v >= 0 else -0.02
            ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:.2f}", ha="center", va=va, fontsize=5.8, rotation=90)
    ax.axhline(0.0, color=C["ink"], linewidth=0.7)
    ax.axhline(1.0, color=C["grey"], linestyle=":", linewidth=0.8)
    ax.set_xticks(xc, [c[0] for c in cats_c], fontsize=6.9)
    ax.set_ylim(-0.20, 1.48)
    ax.set_ylabel(r"Fraction of rule $\Delta\log\text{-odds}$ recovered")
    ax.set_title("Format execution: late_attn &\nlate_mlp (rule- & family-dependent)", fontsize=8.4)
    ax.legend(loc="upper left", fontsize=6.3)
    tag(ax, "c")

    save_fig(fig, "fig2_sec02_two_stage")


def plot_fig3_sec03_rlvr_wr():
    """Fig 3: Single dissociation in RLVR: Format Writer collapses while Lexical Writer stays intact."""
    wr = jload("sec03_rlvr_wr/llama3.1-8b_rlvr_writer_reader.json")
    traj_sup = wr["trajectory"]
    traj_lc = wr["format_rule_writer_reader"]["lowercase"]["trajectory"]
    sw_sup = wr["writer_x_reader_swaps"]["L22"]
    sw_lc = wr["format_rule_writer_reader"]["lowercase"]["writer_x_reader"]["L22"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2), gridspec_kw=dict(wspace=0.28))

    # Panel A: Normalized L22 gain_per_norm (Suppress vs Lowercase) along OpenR1 (s0, s1), MCtrl, GSM140
    ax = axes[0]
    o1_s0 = ["base", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step50", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step100", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step150"]
    g1_s0 = ["base", "ckpt_gate_llama3_1-8b_std_grpo_s0_gsm140__step35", "ckpt_gate_llama3_1-8b_std_grpo_s0_gsm140__step70", "ckpt_gate_llama3_1-8b_std_grpo_s0_gsm140__step140"]
    b_sup = traj_sup["base"]["layers"]["L22"]["gain_per_norm"]["mean"]
    b_lc = traj_lc["base"]["layers"]["L22"]["gain_per_norm"]["mean"]

    ax.plot([0, 50, 100, 150], [traj_sup[c]["layers"]["L22"]["gain_per_norm"]["mean"] / b_sup for c in o1_s0], "--o", color=C["red"], alpha=0.65, lw=1.5, ms=4.4, label="OpenR1: Lexical suppress")
    ax.plot([0, 35, 70, 140], [traj_sup[c]["layers"]["L22"]["gain_per_norm"]["mean"] / b_sup for c in g1_s0], "--s", color=C["blue"], alpha=0.65, lw=1.5, ms=4.4, label="GSM140: Lexical suppress")
    ax.plot([0, 50, 100, 150], [traj_lc[c]["layers"]["L22"]["gain_per_norm"]["mean"] / b_lc for c in o1_s0], "-o", color=C["red"], lw=2.0, ms=5.2, label="OpenR1: Lowercase format")
    ax.plot([0, 35, 70, 140], [traj_lc[c]["layers"]["L22"]["gain_per_norm"]["mean"] / b_lc for c in g1_s0], "-s", color=C["blue"], lw=2.0, ms=5.2, label="GSM140: Lowercase format")

    s1_lc = traj_lc["ckpt_exp7_llama3_1-8b_std_grpo_s1__step150"]["layers"]["L22"]["gain_per_norm"]["mean"] / b_lc
    mc_lc = traj_lc["ckpt_exp7_llama3_1-8b_mctrl_comp_reg_s0__step150"]["layers"]["L22"]["gain_per_norm"]["mean"] / b_lc
    ax.scatter([150], [s1_lc], color=C["red"], marker="D", s=46, zorder=6, label=f"OpenR1 s1@150 lc ({s1_lc:.2f})")
    ax.scatter([150], [mc_lc], color=C["green"], marker="*", s=85, zorder=6, label=f"MCtrl@150 lc ({mc_lc:.2f})")
    ax.axhline(1.0, color=C["grey"], linestyle=":", linewidth=0.9)
    ax.set_xlim(-6, 162)
    ax.set_ylim(0.30, 2.15)
    ax.set_xlabel("RLVR update steps")
    ax.set_ylabel(r"Normalized $L22$ gain/norm (vs. Base = 1.0)")
    ax.set_title("OpenR1 RLVR collapses format gain (-61%); GSM8K boosts it (+66%)")
    ax.legend(loc="upper left", fontsize=6.1, ncol=2)
    tag(ax, "a")

    # Panel B: Double dissociation bar chart — Writer vs Reader swap at equal Base norm (L22)
    ax = axes[1]
    base_sup = -sw_sup["W=base__R=base"]["doses"]["common_norm_1.0x"]["delta_logp_X"]["mean"]
    base_lc = sw_lc["W=base__R=base"]["cmn1x_d_log_odds"]["mean"]
    sw_nc = wr["format_rule_writer_reader"]["no_commas"]["writer_x_reader"]["L22"]
    base_nc = sw_nc["W=base__R=base"]["cmn1x_d_log_odds"]["mean"]

    cells = [
        ("W=Base\nR=Base", "base", "base"),
        ("W=Base\nR=OpenR1", "base", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step150"),
        ("W=OpenR1\nR=Base", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step150", "base"),
        ("W=OpenR1\nR=OpenR1", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step150", "ckpt_exp7_llama3_1-8b_std_grpo_s0__step150"),
        ("W=GSM140\nR=Base", "ckpt_gate_llama3_1-8b_std_grpo_s0_gsm140__step140", "base"),
        ("W=Base\nR=GSM140", "base", "ckpt_gate_llama3_1-8b_std_grpo_s0_gsm140__step140"),
    ]
    xb = np.arange(len(cells))
    wb = 0.25
    sup_vals = [-sw_sup[f"W={wk}__R={rk}"]["doses"]["common_norm_1.0x"]["delta_logp_X"]["mean"] / base_sup for _, wk, rk in cells]
    lc_vals = [sw_lc[f"W={wk}__R={rk}"]["cmn1x_d_log_odds"]["mean"] / base_lc for _, wk, rk in cells]
    nc_vals = [sw_nc[f"W={wk}__R={rk}"]["cmn1x_d_log_odds"]["mean"] / base_nc for _, wk, rk in cells]

    for bi, (lbl, ys, col) in enumerate([
        ("Lexical suppress (L22 W$\\times$R)", sup_vals, C["purple"]),
        ("Lowercase format (L22 W$\\times$R)", lc_vals, C["blue"]),
        ("No-commas format (L22 W$\\times$R)", nc_vals, C["teal"]),
    ]):
        bs = ax.bar(xb + (bi - 1) * wb, ys, width=wb, color=col, alpha=0.9, label=lbl)
        for b, v in zip(bs, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.axhline(1.0, color=C["grey"], linestyle=":", linewidth=0.9)
    ax.set_xticks(xb, [c[0] for c in cells], fontsize=6.7)
    ax.set_ylim(0.0, 2.85)
    ax.set_ylabel("Normalized equal-norm swap effect (Base/Base = 1.0)")
    ax.set_title("Writer × Reader single dissociation at equal injected norm")
    ax.legend(loc="upper left", fontsize=6.3)
    tag(ax, "b")

    save_fig(fig, "fig3_sec03_rlvr_wr")


def plot_fig4_sec04_restoration():
    """Fig 4: Zero-training bidirectional A_inst vs B_ctrl routing bias + matched-budget ablations."""
    tw_l = jload("sec04_restoration/llama3.1-8b_bidirectional_attn_tweak.json")["models"]
    tw_q = jload("sec04_restoration/qwen3-8b_bidirectional_attn_tweak.json")["models"]
    ab = jload("sec04_restoration/llama3.1-8b_controlled_ablations.json")["vllm_eval"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.35), gridspec_kw=dict(wspace=0.26))

    # Panel A: Zero-training bidirectional pre-softmax attention bias beta on A_inst vs B_ctrl (N=64)
    ax = axes[0]
    betas_a = ["beta_-5.0", "beta_+0.0", "beta_+2.0"]
    betas_c = ["ctrl_span_beta_-5.0", "beta_+0.0", "ctrl_span_beta_+2.0"]
    xb = np.arange(len(betas_a))
    ax.plot(xb, [tw_l["openr1_std"][b]["ifeval_avg"] for b in betas_a], "-o", color=C["red"], lw=2.0, ms=5.4, label="Llama OpenR1: $A_{\\mathrm{inst}}$")
    ax.plot(xb, [tw_l["openr1_std"][b]["ifeval_avg"] for b in betas_c], ":o", color=C["red"], lw=1.4, ms=4.2, alpha=0.70, label="Llama OpenR1: $B_{\\mathrm{ctrl}}$")
    ax.plot(xb, [tw_l["base"][b]["ifeval_avg"] for b in betas_a], "-^", color=C["blue"], lw=1.7, ms=4.8, label="Llama Base: $A_{\\mathrm{inst}}$")
    ax.plot(xb, [tw_l["base"][b]["ifeval_avg"] for b in betas_c], ":^", color=C["blue"], lw=1.3, ms=4.0, alpha=0.70, label="Llama Base: $B_{\\mathrm{ctrl}}$")
    ax.plot(xb, [tw_q["qwen3-8b"][b]["ifeval_avg"] for b in betas_a], "-D", color=C["teal"], lw=2.0, ms=5.0, label="Qwen3-8B: $A_{\\mathrm{inst}}$")
    ax.plot(xb, [tw_q["qwen3-8b"][b]["ifeval_avg"] for b in betas_c], ":D", color=C["teal"], lw=1.3, ms=4.0, alpha=0.70, label="Qwen3-8B: $B_{\\mathrm{ctrl}}$")
    ax.set_xticks(xb, [r"$\beta = -5.0$" + "\n(attenuate)", r"$\beta = 0.0$" + "\n(natural)", r"$\beta = +2.0$" + "\n(amplify)"])
    ax.set_ylim(-0.04, 0.62)
    ax.set_ylabel("IFEval avg across 3 rules ($N=64$)")
    ax.set_title("Attention-routing tweak ($A_{\\mathrm{inst}}$ vs. $B_{\\mathrm{ctrl}}$, Llama $L_{18..31}$, Qwen $L_{22..35}$)")
    ax.legend(loc="upper left", fontsize=6.1, ncol=2)
    tag(ax, "a")

    # Panel B: Out-of-rule controlled ablations (train={lowercase, max_words}; unseen={no_periods})
    ax = axes[1]
    ab_groups = [
        ("Base", ["baseline"]),
        ("OpenR1\nstd@150", ["openr1_degraded"]),
        ("Late MLP\n(6.2M)", ["late_mlp_rw0.9_s11", "late_mlp_rw0.9_s22"]),
        ("KL-only\n(6.0M)", ["late_attn_rw0.0_s11"]),
        ("Late Attn\n(6.0M)", ["late_attn_rw0.9_s11", "late_attn_rw0.9_s22"]),
        ("S02 Mid\nAttn (6.0M)", ["s02_mid_attn_rw0.9_s11", "s02_mid_attn_rw0.9_s22"]),
        ("Rand Attn\n(6.0M)", ["random_attn_rw0.9_s11", "random_attn_rw0.9_s22"]),
        ("All LoRA\n(41.9M)", ["all_lora_rw0.9_s11"]),
    ]
    xa = np.arange(len(ab_groups))
    wa = 0.19
    metrics_b = [
        ("Lowercase (trained)", "think_ifeval_lowercase", C["blue"]),
        ("No-commas (UNSEEN)", "think_ifeval_nocommas", C["purple"]),
        ("No-periods (UNSEEN)", "think_ifeval_noperiods", C["teal"]),
        ("MATH closed", "math_closed_rate", C["gold"]),
    ]
    for bi, (lbl, mkey, col) in enumerate(metrics_b):
        means, lo, hi = [], [], []
        for _, keys in ab_groups:
            vals = [ab[k][mkey] for k in keys]
            m_val = float(np.mean(vals))
            means.append(m_val)
            lo.append(m_val - float(np.min(vals)))
            hi.append(float(np.max(vals)) - m_val)
        yerr = [lo, hi] if any(v > 0 for v in lo + hi) else None
        bs = ax.bar(xa + (bi - 1.5) * wa, means, width=wa, color=col, alpha=0.92, label=lbl, yerr=yerr, capsize=1.8, error_kw=dict(lw=0.7, color=C["ink"]))
        for idx_b, (b, v) in enumerate(zip(bs, means)):
            ax.text(b.get_x() + b.get_width() / 2, v + hi[idx_b] + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.1, rotation=90)
    ax.set_xticks(xa, [lbl for lbl, _ in ab_groups], fontsize=6.2)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Compliance / closing rate")
    ax.set_title("Matched-budget ablations (2-seed min/max; 1-seed baselines)")
    ax.legend(loc="upper left", fontsize=6.0, ncol=2)
    tag(ax, "b")

    save_fig(fig, "fig4_sec04_restoration")


if __name__ == "__main__":
    setup_style()
    plot_fig1_sec01_repaired()
    plot_fig2_sec02_two_stage()
    plot_fig3_sec03_rlvr_wr()
    plot_fig4_sec04_restoration()
