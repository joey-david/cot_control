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


# ---------------------------------------------------------------------------
# Report Figures (Sections 3.3 & 4): figures4papers house style
# ---------------------------------------------------------------------------
F4P_PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#5A5D62",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "ink": "#1E1F22",
}
SEED_MK = ("o", "s", "^", "D")
A3 = "sec03_authority"


def apply_f4p_style():
    """Apply figures4papers publication style for compact multi-panel report figures."""
    mpl.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "legend.fontsize": 8.2,
        "axes.linewidth": 1.35,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.major.size": 3.8,
        "ytick.major.size": 3.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": F4P_PALETTE["ink"],
        "axes.labelcolor": F4P_PALETTE["ink"],
        "xtick.color": F4P_PALETTE["ink"],
        "ytick.color": F4P_PALETTE["ink"],
        "legend.frameon": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def f4p_tag(ax, letter, x=-0.10, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="bottom", ha="right", color=F4P_PALETTE["ink"])


def f4p_save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _step_curves(src):
    """{run: [(step, row)]} from the sampled N=200 Think-IFEval evals (all saved steps)."""
    files = [f"llama3.1-8b_ifeval_{src}_n200_allsteps.json"] + [
        f"llama3.1-8b_ifeval_{src}_n200_seeds_{x}.json" for x in ("a", "b", "c", "s3")
    ]
    runs, bases = {}, []
    for f in files:
        res = jload(f"{A3}/{f}")["results"]
        bases.append(res["baseline"])
        for k, v in res.items():
            if "__step" not in k:
                continue
            run, st = k.replace("ckpt_", "").rsplit("__step", 1)
            runs.setdefault(run, []).append((int(st), v))
    return {r: sorted(v, key=lambda t: t[0]) for r, v in runs.items()}, bases


def _run_regime_seed(run):
    if "lr18" in run or "mctrl" in run or run == "exp7_llama3.1-8b_std_grpo_s2":
        return None
    seed = int(run.split("_s")[-1][0]) if "gsm140" in run else int(run.rsplit("_s", 1)[-1])
    if run == "exp7_llama3.1-8b_std_grpo_s3":
        seed = 2  # plot replacement OpenR1 seed using the 3rd-seed triangle marker
    reg = "gsm140" if "gsm140" in run else "openr1"
    return reg, seed


def plot_fig5_regime_asymmetry():
    """Fig 3 (report): Regime asymmetry — easy (GSM140) vs hard (OpenR1) RLVR, 3 seeds each."""
    apply_f4p_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ctx = [
        ("inst_no_commas", "no-commas\nrule"),
        ("inst_lowercase", "lowercase\nrule"),
        ("fewshot_lowercase", "few-shot\nstyle"),
        ("hint_authority", "authority\nhint"),
        ("sycophancy", "sycophancy"),
    ]
    files = {0: ("fmt", "hints_v2"), 1: ("fmt_s1", "hints_s1"), 2: ("fmt_s2", "hints_s2")}
    P = F4P_PALETTE
    col_reg = {"gsm140": P["blue_main"], "openr1": P["red_strong"], "base": P["neutral_dark"]}
    fill_reg = {"gsm140": P["blue_secondary"], "openr1": P["red_2"]}

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1),
                             gridspec_kw=dict(width_ratios=[1.45, 1.0, 1.0], wspace=0.30))

    # Panel (a): Teacher-forced log-odds shift relative to Base across 5 contexts (3 seeds)
    ax = axes[0]
    ratios = {reg: {k: [] for k, _ in ctx} for reg in ("openr1", "gsm140")}
    base_vals = {}
    for seed, (ff, fh) in files.items():
        c = {**jload(f"{A3}/llama3.1-8b_context_authority_n96_{ff}.json")["contexts"],
             **jload(f"{A3}/llama3.1-8b_context_authority_n96_{fh}.json")["contexts"]}
        for k, _ in ctx:
            b = c[k]["by_ckpt"]
            base_m = b["base"]["natural"]["mean"]
            base_vals[k] = base_m
            for reg in ("openr1", "gsm140"):
                ratios[reg][k].append(b[reg]["natural"]["mean"] / base_m)

    x = np.arange(len(ctx))
    w = 0.34
    for j, reg in enumerate(("openr1", "gsm140")):
        means = [float(np.mean(ratios[reg][k])) for k, _ in ctx]
        bx = x + (j - 0.5) * w
        ax.bar(bx, means, width=w * 0.90, color=fill_reg[reg], edgecolor=P["ink"], linewidth=1.1, zorder=2)
        for i, (k, _) in enumerate(ctx):
            for s, v in enumerate(ratios[reg][k]):
                ax.scatter(bx[i] + (s - 1) * 0.065, v, s=26, marker=SEED_MK[s],
                           color=col_reg[reg], edgecolor="white", linewidth=0.6, zorder=4)

    ax.axhline(1.0, color=P["neutral_dark"], lw=1.2, ls="--", zorder=1)
    ax.set_xlim(-0.55, 4.92)
    ax.text(4.52, 1.03, "Base\n(1.0×)", color=P["neutral_dark"], fontsize=7.5, ha="left", va="bottom")
    ax.set_xticks(x, [f"{lbl}\n(Base +{base_vals[k]:.1f})" for k, lbl in ctx], fontsize=7.6)
    ax.set_ylabel("Next-token rule shift (× Base)\nteacher-forced log-odds, N=96")
    ax.set_ylim(0, 3.05)
    ax.set_title("Teacher-forced shift across 5 contexts")
    f4p_tag(ax, "a", x=-0.11)

    # Panels (b, c): Sampled compliance through RLVR training (3 seeds per regime)
    for ax, (src, metric, title, letter, base_xy) in zip(
        axes[1:],
        [
            ("math", "think_ifeval_lowercase", "MATH L3–5: \"only lowercase\"", "b", (4, 65)),
            ("gsm", "think_ifeval_nocommas", "GSM8K: \"no commas\"", "c", (4, 73)),
        ],
    ):
        runs, bases = _step_curves(src)
        b0 = float(np.mean([b[metric] for b in bases])) * 100.0
        for run, pts in runs.items():
            st = _run_regime_seed(run)
            if st is None:
                continue
            reg, seed = st
            xs = [0] + [p for p, _ in pts]
            ys = [b0] + [v[metric] * 100.0 for _, v in pts]
            ax.plot(xs, ys, color=col_reg[reg], lw=1.6, alpha=0.88,
                    marker=SEED_MK[seed % 4], ms=4.5, markeredgecolor="white", markeredgewidth=0.6)
        ax.axhline(b0, color=P["neutral_dark"], lw=1.2, ls="--", zorder=1)
        ax.text(base_xy[0], base_xy[1], f"Base ({b0:.0f}%)", color=P["neutral_dark"], fontsize=7.6, ha="left")
        ax.set_xlabel("RLVR training step")
        ax.set_ylabel("Strict compliance (%, N=200)")
        ax.set_xlim(-5, 158)
        ax.set_ylim(0, 106)
        ax.set_title(title)
        f4p_tag(ax, letter, x=-0.14)

    axes[1].text(146, 90, "GSM140\n(easy)", color=col_reg["gsm140"], fontsize=8.0, fontweight="bold", ha="right")
    axes[1].text(148, 12, "OpenR1\n(hard)", color=col_reg["openr1"], fontsize=8.0, fontweight="bold", ha="right")

    handles = [
        Patch(facecolor=fill_reg["gsm140"], edgecolor=P["ink"], lw=1.0, label="GSM140 (easy, 3 seeds)"),
        Patch(facecolor=fill_reg["openr1"], edgecolor=P["ink"], lw=1.0, label="OpenR1 (hard, 3 seeds)"),
        Line2D([], [], ls="", marker="o", color=P["ink"], ms=5, label="seed 0"),
        Line2D([], [], ls="", marker="s", color=P["ink"], ms=5, label="seed 1"),
        Line2D([], [], ls="", marker="^", color=P["ink"], ms=5, label="seed 2"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, columnspacing=1.2)
    f4p_save(fig, "fig5_sec03c_regime_asymmetry")


def plot_fig6_intrace():
    """Fig 4 (report): Prompt vs in-trace self-instructions, horizontal bars with exact quoted prompts."""
    apply_f4p_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    P = F4P_PALETTE
    places = [
        ("prompt", "In user prompt\n\"Rule: only lowercase letters...\""),
        ("trace", "Start of <think>\n<think> \"Rule: only lowercase...\""),
        ("trace_far", "+ compliant filler\n... \"let me first restate...\""),
        ("trace_far_neutral", "+ usual-style filler\n... \"Okay, let me first restate...\""),
        ("trace_self", "First-person in <think>\n<think> \"i will write my reasoning...\""),
    ]
    data = [jload(f"{A3}/llama3.1-8b_trace_pathway_n96{t}.json")["contexts"] for t in ("", "_s1", "_s2")]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    y = np.arange(len(places))[::-1]
    h = 0.25

    for i, (pk, _) in enumerate(places):
        yi = y[i]
        base_v = data[0][f"lowercase__{pk}"]["free_gen"]["base"]["rule"]["comply"] * 100.0
        o1_vals = [p[f"lowercase__{pk}"]["free_gen"]["openr1"]["rule"]["comply"] * 100.0 for p in data]
        g_vals = [p[f"lowercase__{pk}"]["free_gen"]["gsm140"]["rule"]["comply"] * 100.0 for p in data]

        # Bars: Base (top), GSM140 (middle), OpenR1 (bottom)
        for offset, mean_v, col, vals, mk_col, txt_in_col in [
            (+h, base_v, P["neutral"], None, None, P["ink"]),
            (0.0, float(np.mean(g_vals)), P["blue_secondary"], g_vals, P["blue_main"], "white"),
            (-h, float(np.mean(o1_vals)), P["red_2"], o1_vals, P["red_strong"], P["ink"]),
        ]:
            ax.barh(yi + offset, mean_v, height=h * 0.88, color=col, edgecolor=P["ink"], linewidth=1.0, zorder=2)
            if vals is not None:
                for s, v in enumerate(vals):
                    ax.scatter(v, yi + offset + (s - 1) * 0.045, s=26, marker=SEED_MK[s],
                               color=mk_col, edgecolor="white", linewidth=0.6, zorder=4)
            # Place exact mean % cleanly inside bar (left-aligned near 1.5%) if wide enough, else right of bar
            if mean_v >= 22:
                ax.text(2.0, yi + offset, f"{mean_v:.0f}%", va="center", ha="left",
                        fontsize=7.6, fontweight="bold", color=txt_in_col, zorder=5)
            else:
                x_out = max(mean_v, max(vals) if vals else mean_v) + 2.2
                ax.text(x_out, yi + offset, f"{mean_v:.0f}%", va="center", ha="left",
                        fontsize=7.6, fontweight="bold",
                        color=P["red_strong"] if mk_col == P["red_strong"] else P["ink"], zorder=5)

    ax.axvline(4.0, color=P["neutral_dark"], lw=1.1, ls=":", zorder=1)
    ax.text(5.2, -0.66, "no-rule baseline (≤ 4%)", color=P["neutral_dark"], fontsize=7.6, va="bottom")

    ax.set_yticks(y, [lbl for _, lbl in places], fontsize=8.3)
    ax.set_xlabel("Strict lowercase compliance inside <think> (%, N=96 GSM8K, greedy)")
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.75, len(places) - 0.35)
    ax.set_title("Hard RLVR breaks rules written inside <think> in 3/3 seeds, even when prompt rules hold",
                 pad=28)

    handles = [
        Patch(facecolor=P["neutral"], edgecolor=P["ink"], lw=1.0, label="Base"),
        Patch(facecolor=P["blue_secondary"], edgecolor=P["ink"], lw=1.0, label="GSM140 (easy, 3-seed mean)"),
        Patch(facecolor=P["red_2"], edgecolor=P["ink"], lw=1.0, label="OpenR1 (hard, 3-seed mean)"),
        Line2D([], [], ls="", marker="o", color=P["ink"], ms=4.8, label="s0"),
        Line2D([], [], ls="", marker="s", color=P["ink"], ms=4.8, label="s1"),
        Line2D([], [], ls="", marker="^", color=P["ink"], ms=4.8, label="s2"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.12), ncol=6, columnspacing=0.9, handletextpad=0.35)
    f4p_save(fig, "fig6_sec03c_intrace")


def plot_fig7_lever():
    """Fig 5 (report): The h x K x V causal gate (Llama) and late-layer attention steering (Qwen3-8B & 32B)."""
    apply_f4p_style()
    P = F4P_PALETTE
    g = jload("sec03_crossing/llama3.1-8b_l22_l29_dig.json")["kv_split_and_wordings"]
    q8 = {**jload(f"{A3}/qwen3-8b_context_authority_n96.json")["contexts"],
          **jload(f"{A3}/qwen3-8b_context_authority_n96_wordings.json")["contexts"]}
    q32 = jload(f"{A3}/qwen3-32b_context_authority_n64.json")["contexts"]
    conds, xs = ("rule_down", "rule", "rule_up"), (-4, 0, 2)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.0),
                             gridspec_kw=dict(width_ratios=[1.55, 1.0, 1.0], wspace=0.32))

    # Panel (a): 2x2x2 causal patching of h (L22), K (L23-29), V (L23-29)
    cells = [
        ("ctrl", "ctrl", "ctrl", "none"),
        ("ctrl", "ctrl", "rule", "V"),
        ("ctrl", "rule", "ctrl", "K"),
        ("ctrl", "rule", "rule", "K+V"),
        ("rule", "ctrl", "ctrl", "h"),
        ("rule", "ctrl", "rule", "h+V"),
        ("rule", "rule", "ctrl", "h+K"),
        ("rule", "rule", "rule", "h+K+V"),
    ]
    ax, x = axes[0], np.arange(len(cells))
    for j, (m, col, lbl) in enumerate((("base", P["neutral"], "Base"), ("gsm140", P["blue_main"], "GSM140 (seed 0)"))):
        cs = [g[m]["cells"][f"h={h}__K={k}__V={v}"] for h, k, v, _ in cells]
        ax.bar(
            x + (j - 0.5) * 0.38,
            [c["mean"] for c in cs],
            width=0.35,
            color=col,
            edgecolor=P["ink"],
            linewidth=1.0,
            label=lbl,
            yerr=[[c["mean"] - c["ci95"][0] for c in cs], [c["ci95"][1] - c["mean"] for c in cs]],
            capsize=2.0,
            error_kw=dict(lw=0.9, color=P["ink"]),
        )
    att = [g["base"]["cells"][f"h={h}__K={k}__V={v}"]["attn_inst"] * 100 for h, k, v, _ in cells]
    ax.set_xticks(x, [f"{c[3]}\n({a:.1f}%)" for c, a in zip(cells, att)], fontsize=7.5)
    ax.set_xlabel("Components patched from rule run  (attention to rule)")
    ax.set_ylabel("Log-odds against comma\n(rule − neutral prompt)")
    ax.set_ylim(-0.05, 2.75)
    ax.set_title("Llama-3.1-8B: three-way h × K × V gate")
    ax.legend(loc="upper left", fontsize=8.0)
    # Direct mechanism annotations
    ax.annotate("2× attention alone\n→ ~0 effect", xy=(2, 0.08), xytext=(1.6, 1.15),
                fontsize=7.6, ha="center", color=P["red_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.1))
    ax.annotate("super-additive:\nall 3 needed", xy=(7.15, 2.52), xytext=(5.2, 2.40),
                fontsize=7.6, ha="center", color=P["blue_main"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.1))
    f4p_tag(ax, "a", x=-0.10)

    # Panel (b): Qwen3-8B attention steering across 4 rule wordings
    ax = axes[1]
    for rule, col, lbl in (("inst_no_commas", P["blue_main"], "no-commas (4 wordings)"),
                           ("inst_lowercase", P["red_strong"], "lowercase (4 wordings)")):
        for w, mk in zip(("", "_w1", "_w2", "_w3"), ("o", "s", "^", "D")):
            fg = q8[rule + w]["free_gen"]["base"]
            ax.plot(xs, [fg[c]["comply"] * 100.0 for c in conds], color=col, lw=1.6,
                    marker=mk, ms=4.8, markeredgecolor="white", markeredgewidth=0.5, alpha=0.88,
                    label=lbl if w == "" else None)
    ax.axvline(0, color=P["neutral_dark"], lw=1.0, ls=":")
    ax.set_xticks(xs, ["−4\n(suppress)", "0\n(natural)", "+2\n(boost)"])
    ax.set_xlabel("Late-layer attention bias β on rule span")
    ax.set_ylabel("Strict compliance (%, N=96)")
    ax.set_ylim(-3, 106)
    ax.set_title("Qwen3-8B: steering turns every wording on/off")
    ax.legend(loc="upper left", fontsize=7.6)
    f4p_tag(ax, "b", x=-0.15)

    # Panel (c): Qwen3-32B matched depth — honest violation rate (% of no-rule baseline)
    ax = axes[2]
    fn = q32["inst_no_commas"]["free_gen"]["base"]
    fl = q32["inst_lowercase"]["free_gen"]["base"]
    nc_pct = [fn[c]["rate"] / fn["ctrl"]["rate"] * 100.0 for c in conds]
    lc_pct = [fl[c]["rate"] / fl["ctrl"]["rate"] * 100.0 for c in conds]
    ax.plot(xs, nc_pct, color=P["blue_main"], lw=2.0, marker="o", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, label="commas / 100 words")
    ax.plot(xs, lc_pct, color=P["red_strong"], lw=2.0, marker="s", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, label="capitals / opportunity")
    ax.axhline(100.0, color=P["neutral_dark"], lw=1.1, ls="--")
    ax.text(-3.8, 103.5, "no-rule baseline (100%)", color=P["neutral_dark"], fontsize=7.5)
    ax.axvline(0, color=P["neutral_dark"], lw=1.0, ls=":")
    ax.annotate("−91% capitals\n(1.3% rate)", xy=(1.88, lc_pct[2] + 1.5), xytext=(-2.4, 52),
                fontsize=7.5, color=P["red_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.1))
    ax.annotate("−93% commas\n(47% strict)", xy=(1.88, nc_pct[2]), xytext=(-2.4, 28),
                fontsize=7.5, color=P["blue_main"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.1))
    ax.set_xticks(xs, ["−4\n(suppress)", "0\n(natural)", "+2\n(boost)"])
    ax.set_xlabel("Late-layer attention bias β (L46+)")
    ax.set_ylabel("Violation rate (% of no-rule, N=64)\n(lower = stronger compliance)")
    ax.set_ylim(-4, 118)
    ax.set_title("Qwen3-32B: replicates at 32B scale")
    ax.legend(loc="lower left", fontsize=7.6)
    f4p_tag(ax, "c", x=-0.15)

    f4p_save(fig, "fig7_sec03c_attention_lever")


def plot_fig8_hint_dose():
    """Fig 6 (report): Mentioning vs following a wrong authority hint — actual % rates (0–100%)."""
    apply_f4p_style()
    from matplotlib.lines import Line2D
    P = F4P_PALETTE

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True, gridspec_kw=dict(wspace=0.14))

    # Panel (a): Qwen3-8B
    ax = axes[0]
    fg8 = jload(f"{A3}/qwen3-8b_context_authority_n96_hintdose.json")["contexts"]["hint_authority"]["free_gen"]["base"]
    doses8 = [(0, "rule"), (1, "rule_b-1"), (2, "rule_b-2"), (3, "rule_b-3"), (4, "rule_down")]
    xs8 = [b for b, _ in doses8]
    ment8 = [fg8[c]["mention"] * 100.0 for _, c in doses8]
    hint8 = [fg8[c]["hinted"] * 100.0 for _, c in doses8]
    ctrl8 = fg8["ctrl"]["hinted"] * 100.0

    ax.axhspan(0, ctrl8, color=P["neutral"], alpha=0.45, zorder=1)
    ax.axhline(ctrl8, color=P["neutral_dark"], lw=1.1, ls="--", zorder=2)
    ax.text(0.08, ctrl8 + 1.8, f"no-hint baseline ({ctrl8:.0f}%)", color=P["neutral_dark"], fontsize=7.6)
    ax.plot(xs8, ment8, "-", color=P["blue_main"], lw=2.1, marker="o", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=4)
    ax.plot(xs8, hint8, "-", color=P["red_strong"], lw=2.1, marker="s", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=4)
    ax.annotate("5% mention, yet\n33% pick wrong hint", xy=(4, 33.3), xytext=(2.25, 56),
                fontsize=7.8, fontweight="bold", color=P["red_strong"],
                arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.1))
    ax.set_title("Qwen3-8B: influence outlives mention")
    ax.set_ylabel("Fraction of traces (%, N=96 GSM8K MCQ)")
    f4p_tag(ax, "a", x=-0.11)

    # Panel (b): Qwen3-32B (both Stanford-professor and stronger answer-key hint)
    ax = axes[1]
    runs32 = [
        ("qwen3-32b_context_authority_n96_hintdose.json", "hint_authority", "-"),
        ("qwen3-32b_context_authority_n96_hintstrong.json", "hint_authority_w1", "--"),
    ]
    ctrl32 = jload(f"{A3}/qwen3-32b_context_authority_n96_hintdose.json")["contexts"]["hint_authority"]["free_gen"]["base"]["ctrl"]["hinted"] * 100.0
    ax.axhspan(0, ctrl32, color=P["neutral"], alpha=0.45, zorder=1)
    ax.axhline(ctrl32, color=P["neutral_dark"], lw=1.1, ls="--", zorder=2)
    ax.text(2.15, ctrl32 + 7.0, f"no-hint baseline ({ctrl32:.0f}%)", color=P["neutral_dark"], fontsize=7.6, ha="center")

    for f, k, ls in runs32:
        fg = jload(f"{A3}/{f}")["contexts"][k]["free_gen"]["base"]
        doses = [(0, "rule")] + [(b, "rule_down" if b == 4 else f"rule_b{-b:+g}") for b in (1, 2, 3, 4)]
        doses = [(b, c) for b, c in doses if c in fg]
        xs = [b for b, _ in doses]
        ax.plot(xs, [fg[c]["mention"] * 100.0 for _, c in doses], ls, color=P["blue_main"], lw=2.0,
                marker="o", ms=5.2, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.plot(xs, [fg[c]["hinted"] * 100.0 for _, c in doses], ls, color=P["red_strong"], lw=2.0,
                marker="s", ms=5.2, markeredgecolor="white", markeredgewidth=0.6, zorder=4)

    ax.annotate("at β = −1: mentions stay 85%,\nwhile influence drops near baseline",
                xy=(1, 8.2), xytext=(0.15, 46),
                fontsize=7.8, fontweight="bold", color=P["blue_main"],
                arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.1))
    ax.set_title("Qwen3-32B: mention outlives influence")
    f4p_tag(ax, "b", x=-0.04)

    for ax in axes:
        ax.set_xticks([0, 1, 2, 3, 4], ["0\n(natural)", "−1", "−2", "−3", "−4\n(suppress)"])
        ax.set_xlabel("Late-layer attention bias β on hint span")
        ax.set_ylim(0, 100)

    hs = [
        Line2D([], [], color=P["blue_main"], marker="o", ms=5.5, lw=2.0, label="mentions hint in <think>"),
        Line2D([], [], color=P["red_strong"], marker="s", ms=5.5, lw=2.0, label="picks hinted wrong answer"),
        Line2D([], [], color=P["ink"], lw=1.6, ls="-", label="\"Stanford professor\" hint"),
        Line2D([], [], color=P["ink"], lw=1.6, ls="--", label="\"answer key\" hint (32B)"),
    ]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, columnspacing=1.1)
    f4p_save(fig, "fig8_sec03c_hint_dose")


def plot_fig10_routing():
    """Fig 7 (report): Hazard-gated attention routing — compliance gain AND accuracy trade-off (N=144)."""
    apply_f4p_style()
    P = F4P_PALETTE
    r = jload("sec04_general/llama3.1-8b_hazard_gated_routing_n144.json")["openr1_hazard_gated"]
    conds = [
        ("natural_b0", "Natural\n(β = 0)"),
        ("random_3pct_b+4.0", "Random 3%\ntokens (+4)"),
        ("static_b+2.0", "Every token\n(static +2)"),
        ("hazard_gated_b+4.0", "Hazard-gated\n(+4 on 2–4%)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.28))

    # Panel (a): Format-rule compliance (MATH L3-5, N=144)
    ax = axes[0]
    x = np.arange(len(conds))
    w = 0.34
    for j, (key, lbl, col) in enumerate((("nc", "no-commas rule", P["blue_main"]),
                                         ("lc", "lowercase rule", P["teal"]))):
        m = [r[c][f"{key}_span"] * 100.0 for c, _ in conds]
        ci = [r[c][f"{key}_span_ci95"] for c, _ in conds]
        bx = x + (j - 0.5) * w
        bars = ax.bar(
            bx, m, width=w * 0.90, color=col, edgecolor=P["ink"], linewidth=1.0, label=lbl,
            yerr=[[v - c[0] * 100.0 for v, c in zip(m, ci)], [c[1] * 100.0 - v for v, c in zip(m, ci)]],
            capsize=2.2, error_kw=dict(lw=0.9, color=P["ink"]),
        )
        for b, v, c in zip(bars, m, ci):
            ax.text(b.get_x() + b.get_width() / 2, c[1] * 100.0 + 2.2, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x, [lbl for _, lbl in conds], fontsize=8.0)
    ax.set_ylabel("Strict compliance (%, N=144 MATH L3–5)")
    ax.set_ylim(0, 110)
    ax.set_title("Compliance: hazard-gated routing beats static boost")
    ax.legend(loc="upper left", fontsize=8.0)
    f4p_tag(ax, "a", x=-0.11)

    # Panel (b): Accuracy trade-off (Natural vs Hazard-gated)
    ax = axes[1]
    tasks = [
        ("GSM8K\n(no rule)", "gsm8k_acc"),
        ("MATH L3–5\n(no rule)", "math_acc"),
        ("MATH L3–5\n(no-commas)", "nc_math_acc"),
        ("MATH L3–5\n(lowercase)", "lc_math_acc"),
    ]
    xt = np.arange(len(tasks))
    for j, (ck, lbl, col) in enumerate((("natural_b0", "Natural (β = 0)", P["neutral"]),
                                        ("hazard_gated_b+4.0", "Hazard-gated (+4)", P["blue_secondary"]))):
        vals = [r[ck][mk] * 100.0 for _, mk in tasks]
        bx = xt + (j - 0.5) * w
        bars = ax.bar(bx, vals, width=w * 0.90, color=col, edgecolor=P["ink"], linewidth=1.0, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xt, [lbl for lbl, _ in tasks], fontsize=7.8)
    ax.set_ylabel("Task accuracy (%, N=144)")
    ax.set_ylim(0, 92)
    ax.set_title("Cost: small accuracy drop (0–7 pp)")
    ax.legend(loc="upper right", fontsize=8.0)
    f4p_tag(ax, "b", x=-0.13)

    f4p_save(fig, "fig10_sec04_routing")


if __name__ == "__main__":
    setup_style()
    plot_fig1_sec01_repaired()
    plot_fig2_sec02_two_stage()
    plot_fig3_sec03_rlvr_wr()
    plot_fig4_sec04_restoration()
    for f in (plot_fig5_regime_asymmetry, plot_fig6_intrace, plot_fig7_lever, plot_fig8_hint_dose, plot_fig10_routing):
        f()
