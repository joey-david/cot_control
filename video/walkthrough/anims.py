"""Custom 3Blue1Brown-style animations and real code spotlights for the CoT control walkthrough.
Every figure, metric, and code snippet traces strictly to docs/experiments.md, sec3/results/, sec3/*.py,
and novelty_chatgpt.md.
"""
from __future__ import annotations

import numpy as np
from manim import *  # noqa: F403
from vk.walk import (
    ACCENT, BG, DIM, FAINT, GOLD, GREEN_, INK, ORANGE_, PINK_, PURPLE_, RED_, TEAL_,
    M, T, Tx, bar_chart, code, compare, fit, flow, heat, keep_in_frame, line_plot,
    para, rebar, stack, threads, tokens,
)

# Shared colour legend across every visual in this video
SIG_COL = ACCENT     # blue: instruction signal v_l / Llama-3.1-8B
READ_COL = ORANGE_   # orange: downstream readout sensitivity J / OpenR1-Math
GOOD_COL = GREEN_    # green: preserved/improved control (GSM8K, full_delta)
BAD_COL = RED_       # red: collapse / failure / negative control
QWEN_COL = PURPLE_   # purple: Qwen family / contextual state h_none


def show_code_card(scene, area, title_str: str, src: str, note_lines: list[tuple[str, int, str, str]],
                   pad: float = 0.25):
    """Display a real sec3/ snippet inside `area`, with synced `.mark(line)` highlights."""
    head = T(title_str, size=24, color=DIM)
    blk = code(src, size=19, line_gap=0.13)
    blk.lines[0].set_color(SIG_COL)
    panel = VGroup(head, blk).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
    fit(panel, area, buff=0.2)
    scene.play(FadeIn(head, shift=DOWN * 0.1), Write(blk, run_time=1.2))
    marks = []
    for text, row_idx, col, cue in note_lines:
        mk = blk.mark(row_idx, col=col, opacity=0.28)
        with scene.voice(text, pad=pad) as n:
            if cue:
                n.wait_until(cue)
            scene.play(FadeIn(mk), run_time=0.45)
        marks.append(mk)
        scene.qa_event("code", f"{title_str}#L{row_idx}", 0.2)
    scene.play(*[FadeOut(m) for m in marks], FadeOut(panel), run_time=0.5)


def anim_control_hypotheses(scene, area):
    """Animate the naive rank-1 switch picture vs the high-D context-conditioned view."""
    hdr = T("Two Views of Instruction Control Inside Hidden States", size=26, color=INK)
    left_flow = flow(["rule prompt", "one knob -alpha g", "word X suppressed"], [SIG_COL, BAD_COL, DIM], size=24, gap=0.65)
    right_top = stack(
        "read instruction in KV(A) at late layers",
        "combine W_U(X) with current state h_none(t)",
        "shift whole next-token distribution via M_rule",
        size=22, color=GOOD_COL, buff=0.22,
    )
    comp = compare(left_flow, right_top, "Naive Hypothesis: Rank-1 Switch", "High-D Mechanism Tested Here", gap=0.9)
    g = VGroup(hdr, comp).arrange(DOWN, buff=0.45)
    fit(g, area, buff=0.25)
    with scene.voice("Most intuition imagines rule control as a single volume knob pushing down the banned token. What we test instead is whether late attention reads the instruction against your current contextual state to reshape the whole next-token distribution.", pad=0.25) as n:
        scene.play(FadeIn(hdr), FadeIn(left_flow), run_time=1.0)
        n.wait_until("What we test instead")
        scene.play(FadeIn(right_top, shift=UP * 0.12), run_time=1.1)
    scene.qa_event("concept", "switch_vs_highd", 0.25)
    scene.play(FadeOut(g), run_time=0.45)


def anim_closing_and_inst_eff(scene, area):
    """Show extract_think_span + no-instruction baseline code from sec3/eval_rl_vllm.py."""
    src = (
        "# sec3/eval_rl_vllm.py: span isolation & no-rule baseline\n"
        "th, fin, closed = extract_think_span(txt, pr_s, model_key)\n"
        "# Evaluate lowercase violations on ALL reasoning spans,\n"
        "# never filtering out unclosed traces before scoring!\n"
        "\"inst_effect_lc_span\": mean(lc_span_ok) - mean(ni_lc_ok),\n"
        "\"inst_effect_lc_viol_opp_no_math\": ni_vopp_nm - lc_vopp_nm,\n"
        "\"inst_effect_nc_commas_100w\": ni_c100_m - nc_c100_m"
    )
    notes = [
        ("Notice the fix: we extract the thinking span even when the closing tag never appears, so stopping behavior cannot masquerade as rule compliance.",
         1, GOLD, "closing tag"),
        ("And by subtracting the baseline violation rate without any rule, we isolate true instruction sensitivity from shifts in default writing style.",
         5, GOOD_COL, "without any rule"),
    ]
    show_code_card(scene, area, "sec3/eval_rl_vllm.py · Lines 252 & 332–336", src, notes)


def anim_double_bos_fix(scene, area):
    """Show the real vLLM double-BOS fix in sec3/eval_rl_vllm.py and train/eval sync drop 1.80 -> 0.01375."""
    src = (
        "# sec3/eval_rl_vllm.py: bypass vLLM re-adding BOS\n"
        "def _vllm_gen(prompts_str, sampling_p, lr_req):\n"
        "    if clean_bos:\n"
        "        inps = [TokensPrompt(prompt_token_ids=\n"
        "            tok.encode(p, add_special_tokens=False))\n"
        "            for p in prompts_str]\n"
        "    else:\n"
        "        inps = prompts_str\n"
        "    return llm.generate(inps, sampling_p, lora_request=lr_req)"
    )
    notes = [
        ("Passing formatted strings into v L L M silently prepends a second start-of-sequence token, creating a huge mismatch between training and sampling.",
         7, BAD_COL, "second start-of-sequence"),
        ("Encoding once without extra special tokens and passing token ids explicitly cuts the top-one log-probability gap from one point eight down to zero point zero one four.",
         3, GOOD_COL, "without extra special tokens"),
    ]
    show_code_card(scene, area, "sec3/eval_rl_vllm.py · Lines 169–174", src, notes)


def anim_kv_splice_code(scene, area):
    """Show RoPE-aligned equal-length KV cache splicing in sec3/exp_causal_mechanism.py."""
    src = (
        "# sec3/exp_causal_mechanism.py: equal-length KV splice\n"
        "def _build_mixed_kv(kv_f, kv_m, pos_mask_bool, layer_lo, layer_hi):\n"
        "    c = DynamicCache()\n"
        "    m_base = pos_mask_bool.view(1, 1, -1, 1)\n"
        "    for li in range(len(kv_f)):\n"
        "        kf, vf = kv_f[li]; km, vm = kv_m[li]\n"
        "        if layer_lo <= li < layer_hi:\n"
        "            m_4d = m_base.to(kf.device)\n"
        "            k_out = torch.where(m_4d, kf, km.to(kf.device))\n"
        "            v_out = torch.where(m_4d, vf, vm.to(vf.device))\n"
        "        c.update(k_out, v_out, li)"
    )
    notes = [
        ("Because forbid and mention prompts share exact token lengths, rotary positions align index by index without length confounds.",
         3, SIG_COL, "rotary positions"),
        ("Inside a layer band, `pos_mask_bool` selects keys and values solely from the rule tokens, the prompt body, or the partial reasoning trace.",
         8, GOOD_COL, "rule tokens"),
    ]
    show_code_card(scene, area, "sec3/exp_causal_mechanism.py · Lines 147–168", src, notes)


def anim_operator_code(scene, area):
    """Show weighted ridge + reduced-rank SVD projection in sec3/exp_operator_regression.py."""
    src = (
        "# sec3/exp_operator_regression.py: M_rule reduced-rank ridge\n"
        "def _fit_reduced_rank_ridge(Z_tr, Y_tr, w_tr, ranks):\n"
        "    # Group-split by held-out keyword lemma; pick ridge lam\n"
        "    B_full = np.linalg.solve(\n"
        "        Zw.T @ Zw + best_lam * eye, Zw.T @ Yw)\n"
        "    # Truncate SVD of fitted predictions (Velu & Reinsel)\n"
        "    Y_hat_tr = Zw @ B_full\n"
        "    _, _, Vt_y = np.linalg.svd(Y_hat_tr, full_matrices=False)\n"
        "    B_by_r = {r: B_full @ Vt_y[:r].T @ Vt_y[:r] for r in ranks}"
    )
    notes = [
        ("We fit weighted ridge regression from features Z, stacking the unembedding and neutral context state, onto the instruction residual shift.",
         3, QWEN_COL, "weighted ridge"),
        ("Crucially, cross-validation splits are grouped by keyword lemma so every test word is completely unseen, while rank sweeps from one to two hundred fifty-six.",
         8, GOLD, "grouped by keyword lemma"),
    ]
    show_code_card(scene, area, "sec3/exp_operator_regression.py · Lines 62–105", src, notes)


def anim_trio_code(scene, area):
    """Show 32B Trio readout gain & normalized PR measurement in sec3/exp_32b_trio.py."""
    src = (
        "# sec3/exp_32b_trio.py: residual patch, gain, & grad alignment\n"
        "lp_full = _run_patch_L(dh_L)\n"
        "m_full = _kl_full_and_nonx(pf1, pm1, softmax(lp_full), tgt_id)\n"
        "gain_by_L[L].append(-m_full['delta_logp_X'] / max(n_dh, 1e-6))\n"
        "# Autograd of target log P(X) w.r.t. hidden state h_L:\n"
        "lp_x = F.log_softmax(lg, dim=-1)[tgt_id]\n"
        "gh = torch.autograd.grad(lp_x, box['hv'])[0][0]\n"
        "grad_align_by_L[L].append(cos_sim(gh, dh_L))"
    )
    notes = [
        ("We inject the instruction shift at layer L and divide keyword suppression by shift magnitude to read downstream gain per unit norm.",
         3, READ_COL, "divide keyword suppression"),
        ("Separately, autograd computes how well the shift aligns with the local output gradient, separating signal shrinkage from reader indifference.",
         6, SIG_COL, "local output gradient"),
    ]
    show_code_card(scene, area, "sec3/exp_32b_trio.py · Lines 302–328", src, notes)


def anim_fig1_aside(scene, area):
    """Animate full_delta vs grad_neg_dose vs mean_delta beside Figure 1."""
    title = T("Llama L22 vs L29: Whole-Distribution Recovery R", size=24, color=INK)
    names = ["Full shift", "Grad dose", "Mean dir"]
    chart, bars, nums = bar_chart(names, [0.85, 0.49, 0.03], [GOOD_COL, GOLD, BAD_COL],
                                  top=1.05, bottom=-0.6, fmt="{:+.2f}", height=3.2, bar_w=0.85, gap=0.45)
    g = VGroup(title, chart).arrange(DOWN, buff=0.3)
    fit(g, area, buff=0.25)
    with scene.voice("At Lahma layer twenty-two, the full shift recovers zero point eight five of the next-token distribution, while the dose-matched single gradient stalls near half, and the average direction gets almost zero.", pad=0.25) as n:
        n.wait_until("zero point eight five")
        scene.play(FadeIn(title), Create(chart[0]),
                   LaggedStart(*[AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(v)) for b, v in zip(bars, nums)], lag_ratio=0.25),
                   run_time=1.8)
    with scene.voice("Move later to layer twenty-nine and the gap sharpens: full shift hits zero point nine four, the gradient stays around zero point five two, and the mean direction actually goes negative.", pad=0.25) as n:
        n.wait_until("layer twenty-nine")
        scene.play(*rebar(chart, [0.94, 0.52, -0.52]), run_time=1.4)
    scene.qa_event("anim", "fig1_aside_bars", 0.2)
    scene.play(FadeOut(g), run_time=0.45)


def anim_fig2_operator(scene, area):
    """Show rank-scaling cosine for [W_U, h_none] vs W_U alone & other_ctx beside Figure 2."""
    title = T("Held-Out Lemma Cosine vs Operator Rank", size=24, color=INK)
    ranks_x = [1, 2, 3, 4, 5]
    plt = line_plot(
        {
            "W_U + h_none": (ranks_x, [0.342, 0.348, 0.371, 0.387, 0.395], GOOD_COL),
            "W_U alone": (ranks_x, [0.345, 0.345, 0.345, 0.345, 0.345], DIM),
            "Wrong context": (ranks_x, [0.325, 0.325, 0.325, 0.325, 0.325], BAD_COL),
        },
        x_range=[1, 5, 1], y_range=[0.30, 0.42, 0.04],
        x_label="log4 Rank (1 to 256)", y_label="Llama L22 Cosine",
        x_len=5.4, y_len=3.3, smooth=False,
    )
    g = VGroup(title, plt).arrange(DOWN, buff=0.25)
    fit(g, area, buff=0.25)
    with scene.voice("As operator rank climbs from one to two hundred fifty-six, including the neutral predictive state lifts held-out cosine steadily above both controls.", pad=0.25) as n:
        n.wait_until("operator rank")
        scene.play(FadeIn(title), *plt.draw(run_time=1.1))
    with scene.voice("Causally on Lahma layer twenty-two, predicted shifts beat both controls, though with oracle norm they hit zero point four nine of the full patch, a narrow miss against zero point five, and on Kwen three causal recovery turns negative.", pad=0.25) as n:
        n.wait_until("oracle norm")
        tag = T("Oracle norm: 0.49x (gate 0.50) | Qwen3 R < 0", size=21, color=GOLD).next_to(plt, DOWN, buff=0.18)
        keep_in_frame(tag)
        scene.play(FadeIn(tag, shift=UP * 0.1), run_time=0.6)
    scene.qa_event("anim", "fig2_operator_cos", 0.2)
    scene.play(FadeOut(g), FadeOut(tag), run_time=0.45)


def anim_fig3_trio_decomposition(scene, area):
    """Visual decomposition of Inst -> R1 -> QwQ across PR_norm, Norm, and Readout Gain."""
    title = T("L53 Relative to Instruct: Signal vs Sensitivity", size=24, color=INK)
    names = ["PR norm", "Norm ||dh||", "Readout gain"]
    chart, bars, nums = bar_chart(names, [1.00, 1.00, 1.00], [SIG_COL, QWEN_COL, READ_COL],
                                  top=1.35, fmt="{:.2f}", height=3.2, bar_w=0.9, gap=0.55)
    sub = T("Model: Qwen2.5-32B-Instruct", size=22, color=INK)
    g = VGroup(title, sub, chart).arrange(DOWN, buff=0.24)
    fit(g, area, buff=0.22)
    with scene.voice("Starting from base Instruct normalized to one on every axis, watch what reasoning post-training actually alters.", pad=0.25) as n:
        scene.play(FadeIn(title), FadeIn(sub), Create(chart[0]),
                   LaggedStart(*[AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(v)) for b, v in zip(bars, nums)], lag_ratio=0.2),
                   run_time=1.4)
    with scene.voice("In R one Kwen thirty-two B, normalized participation ratio actually edges up to one point two five of baseline. Shift norm softens to zero point eight zero, while readout gain plunges to zero point one six.", pad=0.25) as n:
        n.wait_until("R one")
        s1 = T("Model: R1-Qwen-32B", size=22, color=GOLD).move_to(sub)
        scene.play(Transform(sub, s1), *rebar(chart, [1.25, 0.80, 0.16]), run_time=1.3)
    with scene.voice("In Kyu W Kyu thirty-two B, effective rank remains intact at one point two five, vector norm drops further to zero point five nine, and gain sits near one fifth.", pad=0.25) as n:
        n.wait_until("Kyu W Kyu")
        s2 = T("Model: QwQ-32B", size=22, color=BAD_COL).move_to(sub)
        scene.play(Transform(sub, s2), *rebar(chart, [1.25, 0.59, 0.21]), run_time=1.3)
    scene.qa_event("anim", "fig3_trio_bars", 0.2)
    scene.play(FadeOut(g), run_time=0.45)


def anim_fig4_data_vs_dose(scene, area):
    """Compare OpenR1 vs GSM8K across KL drift and Weights x Text Shapley attribution."""
    title = T("Same RL Algorithm (GRPO), Opposite Outcomes", size=24, color=INK)
    plt = line_plot(
        {
            "GSM8K (rew 0.49->0.91)": ([0.0, 0.033, 0.044, 0.056], [0.098, 0.106, 0.104, 0.113], GOOD_COL),
            "OpenR1 (rew 0.13)": ([0.0, 0.006, 0.015, 0.026], [0.099, 0.087, 0.058, 0.037], BAD_COL),
        },
        x_range=[0.0, 0.06, 0.02], y_range=[0.02, 0.13, 0.03],
        x_label="Policy Drift KL", y_label="Lowercase Inst Effect",
        x_len=5.4, y_len=3.2, smooth=False,
    )
    g = VGroup(title, plt).arrange(DOWN, buff=0.25)
    fit(g, area, buff=0.25)
    with scene.voice("Watch lowercase instruction effect against policy K L drift. On hard low-reward Open R one Math, control drops sixty-two percent by K L zero point zero two six.", pad=0.25) as n:
        n.wait_until("Open R one")
        scene.play(FadeIn(title), *plt.draw(order=["OpenR1 (rew 0.13)"], run_time=1.0))
    with scene.voice("On solvable G S M eight K, training crosses zero point zero five six K L, more than twice the drift, with zero control tax and stronger compliance.", pad=0.25) as n:
        n.wait_until("G S M eight K")
        scene.play(*plt.draw(order=["GSM8K (rew 0.49->0.91)"], axes=False, run_time=1.1))
    scene.qa_event("anim", "fig4_rlvr_curves", 0.2)
    scene.play(FadeOut(g), run_time=0.45)


def anim_weights_text_matrix(scene, area):
    """Animate the key Base vs std-150 Weights x Text Shapley split (71% weights)."""
    title = T("OpenR1 Weights x Text Gap: log P(upper) - log P(lower)", size=23, color=INK)
    # 2x2 highlighted corner from exp_wxt_llama_s0.json (Base vs std150)
    vals = np.array([[-10.46, -9.09], [-9.19, -9.09]])
    # Shift by +11 so heat shading highlights magnitude cleanly; actual values printed
    h = heat(
        [[10.46, 9.09], [9.19, 9.09]],
        row_labels=["W Base", "W std150"],
        col_labels=["T Base", "T std150"],
        color=READ_COL, cell=1.15, fmt="-{:.2f}", vmax=11.0,
    )
    cap = T("Weights explain +0.974 (71%) of +1.372 total shift", size=22, color=GOLD)
    g = VGroup(title, h, cap).arrange(DOWN, buff=0.28)
    fit(g, area, buff=0.25)
    with scene.voice("Evaluating old weights on new traces versus new weights on old traces yields a Shahp-lee attribution: seventy-one percent of the weaker suppression sits directly in the updated weights, not the generated text.", pad=0.25) as n:
        n.wait_until("Shahp-lee")
        scene.play(FadeIn(title), FadeIn(h), FadeIn(cap, shift=UP * 0.1), run_time=1.2)
    scene.qa_event("anim", "wxt_shapley", 0.2)
    scene.play(FadeOut(g), run_time=0.45)


def anim_writer_reader_heat(scene, area):
    """Visualize the L53 <think> Writer x Reader cross-checkpoint swap matrix (dlogP(X))."""
    title = T("L53 <think> Writer x Reader Swap: -Delta log P(X)", size=23, color=INK)
    h = heat(
        [[3.08, 1.07, 0.39], [1.15, 0.31, 0.14], [4.62, 1.31, 0.32]],
        row_labels=["R: Inst", "R: R1", "R: QwQ"],
        col_labels=["W: Inst", "W: R1", "W: QwQ"],
        color=SIG_COL, cell=1.40, fmt="-{:.2f}", vmax=4.8,
    )
    note = T("Instruct obeys R1 (-1.15) & QwQ (-0.39) more than R1 (-0.31) or QwQ (-0.32) do", size=20, color=GOLD)
    g = VGroup(title, h, note).arrange(DOWN, buff=0.26)
    fit(g, area, buff=0.24)
    with scene.voice("Here is the three-by-three cross-swap matrix inside layer fifty-three reasoning spans. Drop an R one shift into Instruct and suppression hits minus one point one five; drop that same shift into R one itself and suppression stalls at minus zero point three one.", pad=0.25) as n:
        n.wait_until("cross-swap matrix")
        scene.play(FadeIn(title), FadeIn(h), run_time=1.2)
        n.wait_until("minus zero point three one")
        scene.play(FadeIn(note, shift=UP * 0.1), run_time=0.6)
    scene.qa_event("anim", "writer_reader_heat", 0.2)
    scene.play(FadeOut(g), run_time=0.45)


def anim_next_tracks(scene, area):
    """Final roadmap: three high-leverage follow-up experiments from novelty_chatgpt.md."""
    hdr = T("Three Crucial Follow-Ups for Causal Closure", size=28, color=INK)
    items = threads([
        ("1. Easy / Medium / Hard on ONE Dataset",
         "Match policy KL on the same task to isolate difficulty from data & trace length", GOOD_COL),
        ("2. Track ||v_l|| & Readout Gain Across Checkpoints",
         "Compute Eq. 4 directly along OpenR1 vs GSM8K Llama checkpoints", SIG_COL),
        ("3. Task vs Format Gradients + Weight Drift ||dTheta||",
         "Separate format bonus chasing, use fixed prefixes & per-token hazards", READ_COL),
    ], size=24)
    g = VGroup(hdr, items).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
    fit(g, area, buff=0.28)
    with scene.voice("First, split one single dataset into easy, medium, and hard bands stopping at matched K L, cleanly separating problem difficulty from dataset identity.", pad=0.25) as n:
        scene.play(FadeIn(hdr), FadeIn(items[0], shift=RIGHT * 0.15), run_time=0.9)
    with scene.voice("Second, track instruction vector norm and downstream readout gain across our controlled Lahma checkpoints, tying the thirty-two B mechanism straight into training dynamics.", pad=0.25) as n:
        scene.play(FadeIn(items[1], shift=RIGHT * 0.15), run_time=0.9)
    with scene.voice("Third, separate task-reward gradients from format-reward updates, measure true parameter displacement rather than K L alone, and score semantic suppression separately from formatting.", pad=0.25) as n:
        scene.play(FadeIn(items[2], shift=RIGHT * 0.15), run_time=0.9)
    scene.qa_event("roadmap", "next_tracks", 0.3)
    scene.play(FadeOut(g), run_time=0.45)
