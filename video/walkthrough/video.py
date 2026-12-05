"""Represented but Not Obeyed? : mechanistic audit of CoT control walkthrough.

STORY:
- Takeaways: (1) CoT control is a late-layer contextual instruction read across many dimensions, not a rank-1 switch;
  (2) Reasoning post-training preserves PR_norm while cutting vector norm ~40% and downstream readout gain 5-6x;
  (3) RLVR control loss tracks hard low-reward training data (-62% on OpenR1) rather than KL dose (GSM8K 2x KL, 0 tax).
- Chapters: 1 Title & abstract -> 2 Intro & puzzle -> 3 Literature & novelty -> 4 Three measurement pitfalls (+ code)
  -> 5 Methods & causal code -> 6 Results: late-layer & M_rule -> 7 Results: 32B trio & RLVR -> 8 Mechanism & next tracks.
"""
from __future__ import annotations

from vk.walk import *  # noqa: F403
from anims import (
    BAD_COL, GOOD_COL, QWEN_COL, READ_COL, SIG_COL,
    anim_closing_and_inst_eff, anim_control_hypotheses, anim_double_bos_fix,
    anim_fig1_aside, anim_fig2_operator, anim_fig3_trio_decomposition, anim_fig4_data_vs_dose,
    anim_kv_splice_code, anim_next_tracks, anim_operator_code, anim_trio_code,
    anim_weights_text_matrix, anim_writer_reader_heat,
)

# Shared colour legend:
# SIG_COL  (ACCENT, blue)   = instruction signal v_l / Llama-3.1-8B
# READ_COL (ORANGE_, orange)= downstream readout sensitivity J / OpenR1-Math
# GOOD_COL (GREEN_, green)  = preserved or full causal effect (GSM8K, full_delta)
# BAD_COL  (RED_, red)      = degraded / failure / negative control
# QWEN_COL (PURPLE_, purple)= Qwen family / neutral predictive state h_none


class Paper(Video):
    title = "Represented but Not Obeyed?"

    @chapter("Title and abstract")
    def title_abstract(self, p):
        self.beat(
            "Does learning to reason erase a model's ability to obey rules about its chain of thought, or does it keep representing your rule while ceasing to listen?",
            ("obey rules", "box", p.find("Represented but Not Obeyed?", page=1)),
            ("chain of thought", "hl", p.find("chain-of-thought control", page=1)),
        )
        self.beat(
            "In this walkthrough we audit both hypotheses mechanistically, stripping away three measurement bugs that had produced misleading results.",
            ("three measurement bugs", "hl", p.block("Reasoning models often fail", page=1)),
        )
        self.beat(
            "We show that rule compliance lives in late attention and residual states as a context-sensitive shift spread across many dimensions, not one simple scalar knob.",
            ("late attention", "hl", "late layers as a context-dependent shift"),
        )
        self.beat(
            "Across thirty-two B reasoning checkpoints, that instruction shift keeps its full spread of dimensions, but drops about forty percent in magnitude and loses five to six times its downstream readout gain.",
            ("forty percent", "circle", p.find("40%", page=1)),
            ("readout gain", "circle", p.find("five- to six-fold", page=1)),
        )
        self.beat(
            "And in our own R L V R training runs, losing control tracks whether the training problems are solvable rather than how far the weights drift in K L.",
            ("R L V R", "hl", "In controlled Llama RLVR runs"),
            ("drift in K L", "circle", p.find("twice the policy KL", page=1)),
        )
        self.bubble(
            self.here("readout gain"),
            "Signal vs Readout",
            "Control drops either when the hidden rule vector shrinks or when downstream layers stop obeying it.",
            kind="concept",
            say="Keep this signal versus readout distinction in mind through every experiment ahead.",
        )
        self.clear_marks()

    @chapter("Introduction and the oversight tension")
    def intro(self, p):
        self.travel(p.section("1  Introduction"))
        self.beat(
            "Why study chain-of-thought controllability? Monitoring plain-text reasoning is one of our main oversight tools, resting on a quiet bet that models cannot smoothly mask their reasoning on command.",
            ("oversight tools", "hl", p.find("oversight tools", page=1)),
            ("quiet bet", "hl", "quiet assumption"),
        )
        self.beat(
            "This tension cuts both ways: weak controllability makes evasion harder, yet also breaks benign formatting requests, whereas strong controllability threatens monitor reliability.",
            ("cuts both ways", "hl", p.find("cuts both ways", page=1)),
        )
        self.beat(
            "Not all control is the same: enforcing lowercase or banning commas is surface formatting, quite distinct from suppressing a named concept mid-thought.",
            ("surface formatting", "circle", p.find("formatting control", page=1)),
            ("suppressing", "circle", p.find("semantic suppression", page=1)),
        )
        self.beat(
            "Prior work by Yoo-eh Hahn and collaborators established a troubling pattern: reasoning models and R L trained reasoners obey trace rules much worse than instruct baselines.",
            ("Yoo-eh Hahn", "hl", p.block("The puzzle we start from", page=1)),
        )
        self.read("Either the instruction is no longer represented, or it is represented and no longer acted upon.")
        area = self.stage("over")
        anim_control_hypotheses(self, area)
        self.unstage(to=p.find("Contributions.", page=1))
        self.beat(
            "Our project tests both explanations across four steps: cleaning three eval artifacts, mapping late-layer geometry, decomposing the thirty-two B transition, and isolating R L V R data regimes.",
            ("eval artifacts", "hl", p.find("Contributions.", page=1)),
            ("late-layer", "hl", "late layers, many dimensions"),
            ("thirty-two B", "hl", "reduces readout gain far more"),
            ("R L V R data regimes", "hl", "depends on the training"),
        )
        self.clear_marks()

    @chapter("Literature positioning and protected novelty")
    def lit_novelty(self, p):
        self.travel(p.section("2  Related work and positioning"))
        self.beat(
            "To anchor these experiments against fast-moving twenty-twenty-six preprints, we audited novelty explicitly in our December third literature pass.",
            ("literature pass", "hl", p.block("This summary follows", page=2)),
        )
        self.beat(
            "OpenAI Astra in November showed that R L need not erase controllability and can actually raise it on a thirty-two B model, while Van Deventer showed that rules already boost compliant opening tokens even when traces fail.",
            ("OpenAI", "hl", p.find("OpenAI", page=2)),
            ("Van Deventer", "hl", p.find("Van Deventer", page=2)),
        )
        self.beat(
            "Redwood Research traced automated steering in G P T O S S twenty B to six late attention layers, and Dole-ev recovered compliance simply by placing the instruction inside the thinking block.",
            ("Redwood", "hl", p.find("Redwood Research", page=2)),
            ("Dole-ev", "hl", p.find("Dolev", page=2)),
        )
        self.beat(
            "Meanwhile Cheng linked overly difficult R L problems to degraded priors, Prasanth tied R L V R collapse to exploding entropy, and Low-brock proved post-training often changes how representations are read out rather than whether they exist.",
            ("Cheng", "hl", p.find("Cheng", page=2)),
            ("Prasanth", "hl", p.find("Prasanth", page=2)),
            ("Low-brock", "hl", p.find("Laubrock", page=2)),
        )
        self.beat(
            "This positions our findings clearly: simply demonstrating latent control or an exception to R L tax is no longer novel on its own.",
            ("no longer novel", "ul", p.block("What is new here", page=2)),
        )
        self.read("The novelty worth protecting is the decomposition of control loss into attenuated instruction signal and reduced downstream causal sensitivity, and the link between the training regime and which of the two happens.")
        self.clear_marks()

    @chapter("Measurement pitfalls and code fixes")
    def pitfalls(self, p):
        self.travel(p.section("3  Measurement pitfalls"))
        self.beat(
            "Before trusting any causal curve, our rebuild uncovered three hidden implementation bugs that had manufactured fake effects in wave one.",
            ("three hidden implementation bugs", "hl", p.block("Three artifacts had to be removed", page=2)),
        )
        self.beat(
            "First is closing entanglement. Scoring lowercase compliance only on traces that finish with a closing think tag conflates rule adherence with early stopping, and raw violation rates hide baseline habits.",
            ("closing entanglement", "hl", p.block("Closing entanglement", page=2)),
            ("baseline habits", "circle", p.find("no-instruction baseline", page=2)),
        )
        area = self.stage("over")
        anim_closing_and_inst_eff(self, area)
        self.unstage(to=p.block("Double BOS", page=2))
        self.beat(
            "Second is the double B O S trap. Feeding already-formatted chat prompts as raw text to v L L M made Lahma prepend a second start-of-sequence token, opening a one point eight logit discrepancy against Hugging Face.",
            ("double B O S", "hl", p.block("Double BOS", page=2)),
            ("one point eight", "circle", p.find("1.80", page=2)),
        )
        area = self.stage("over")
        anim_double_bos_fix(self, area)
        self.unstage(to=p.block("Repeat-addition saturation", page=2))
        self.beat(
            "Third is repeat-addition saturation. Adding a layer residual delta cumulatively across five layers multiplies the intervention five times and saturates logits, blowing recovery to minus three hundred thirty-five thousand.",
            ("repeat-addition", "hl", p.block("Repeat-addition saturation", page=2)),
            ("blow", "circle", p.find("335,747", page=2)),
        )
        self.bubble(
            self.here("replace5L"),
            "Residual Replacement",
            "Replacing the residual vector once matches single-layer patching cleanly without 5x accumulation.",
            kind="note",
        )
        self.clear_marks()

    @chapter("Methods and causal tooling in code")
    def methods(self, p):
        self.travel(p.section("4  Methods"))
        eq1 = self.lift_equation(
            p.eq(1),
            r"R", "=", r"1", "-", r"\frac{\mathrm{KL}(p_f \| p_\pi)}{\mathrm{KL}(p_f \| p_m)}",
            colors={"R": GOOD_COL},
        )
        self.explain(
            eq1,
            "Our yardstick R measures how well a causal patch recovers the entire next-token distribution of a forbid prompt relative to an unpatched mention prompt, not merely one keyword probability.",
            ("forbid prompt", 4, "KL ratio", BAD_COL, DOWN),
            ("entire next-token", 0, "Recovery R", GOOD_COL, UP),
            pad=0.25,
        )
        self.unstage(to=p.subsection("4.2  Job 1: KV and activation patching"))
        self.beat(
            "In Job one, forbid and mention prompts share identical length so rotary positions match index by index. That lets us splice keys and values cleanly by token group and layer depth.",
            ("rotary positions", "hl", p.block("Because both prompts", page=3)),
        )
        area = self.stage("over")
        anim_kv_splice_code(self, area)
        self.unstage(to=p.find("grad_neg_dose", page=3))
        self.beat(
            "To test whether control is just a single scalar direction, we binary-search the local logit gradient until it suppresses keyword X by the exact same amount as the full hidden shift.",
            ("binary-search", "hl", p.find("grad_neg_dose", page=3)),
        )
        self.travel(p.subsection("4.3  Job 2: operator regression"))
        eq2 = self.lift_equation(
            p.eq(2),
            r"[\,W_U(X),", r"\;h_{\mathrm{none}}(t)\,]", r"\longmapsto", r"\Delta h_j",
            colors={r"\;h_{\mathrm{none}}(t)\,]": QWEN_COL, r"\Delta h_j": SIG_COL},
        )
        self.explain(
            eq2,
            "In Job two, operator M rule maps two inputs onto the hidden rule vector: the banned word vector W U and the neutral state h none right before writing, tested on twelve hundred unseen keyword events.",
            ("word vector", 0, "Target Token", GOLD, DOWN),
            ("neutral state", 1, "Context State", QWEN_COL, UP),
            ("hidden rule vector", 3, "Residual Shift", SIG_COL, DOWN),
            pad=0.25,
        )
        self.unstage(to=p.subsection("4.3  Job 2: operator regression"))
        area = self.stage("over")
        anim_operator_code(self, area)
        self.unstage(to=p.subsection("4.4  Job 3: the 32B trio"))
        self.beat(
            "In Job three, three checkpoints sharing the Kwen thirty-two B architecture let us separate tail-dimension pruning, readout gain loss, and uniform vector shrinkage inside aligned layers.",
            ("aligned layers", "hl", p.block("Qwen2.5-32B-Instruct", page=3)),
        )
        area = self.stage("over")
        anim_trio_code(self, area)
        self.unstage(to=p.subsection("4.5  Jobs 0 and 4 to 8: controlled RLVR"))
        eq3 = self.lift_equation(
            p.eq(3),
            r"\mathrm{inst\_eff}", "=", r"\mathrm{viol}(\text{no rule})", "-", r"\mathrm{viol}(\text{rule})",
            colors={r"\mathrm{inst\_eff}": GOOD_COL, r"\mathrm{viol}(\text{rule})": BAD_COL},
        )
        self.explain(
            eq3,
            "For controlled R L V R runs, the instruction effect subtracts ruled violations from the no-rule baseline violations per opportunity, alongside a five-by-five weights-times-text Shapley split.",
            ("no-rule baseline", 2, "Baseline Habit", SIG_COL, UP),
            ("ruled violations", 4, "Under Constraint", BAD_COL, DOWN),
            pad=0.25,
        )
        self.unstage()
        self.clear_marks()

    @chapter("Results: late-layer map and context operator")
    def results_mech(self, p):
        self.travel(p.section("5  Results"))
        self.beat(
            "First, where does control live? Splicing keys and values on just the instruction tokens recovers zero point five six on Kwen three and zero point seven two on Lahma.",
            ("instruction tokens", "hl", p.block("Splicing only the instruction", page=4)),
            ("zero point seven two", "circle", p.find("+0.721", page=4)),
        )
        self.look(p.figure(1, caption=False))
        self.beat(
            "Panels a and b confirm prompt rest B and trace C carry little on Kwen and modest signal on Lahma, while panel c shows single late-layer patches climbing straight to meet the five-layer replacement.",
            ("Panels a and b", "box", p.sub(p.figure(1, caption=False), 0.34, 0.05, 0.67, 0.95)),
            ("panel c", "box", p.sub(p.figure(1, caption=False), 0.67, 0.05, 0.99, 0.95)),
        )
        area = self.stage("aside", target=p.figure(1, caption=False), frac=0.42)
        anim_fig1_aside(self, area)
        self.unstage(to=p.find("context-dependent operator", page=4))
        self.beat(
            "Notice the divergence between models: on Lahma the distributed patch decisively beats the matched single gradient, whereas on Kwen three both perform alike.",
            ("decisively beats", "hl", p.find("+0.845 at L22", page=4)),
            ("alike", "circle", p.find("+0.589", page=4)),
        )
        self.beat(
            "Next, does the shift depend on what the model is thinking next? On unseen lemmas, feeding both the word unembedding and neutral predictive state pushes prediction cosine up to rank two hundred fifty-six.",
            ("unseen lemmas", "hl", p.block("Held-out lemma cosine", page=4)),
        )
        area = self.stage("aside", target=p.figure(2, caption=False), frac=0.44)
        anim_fig2_operator(self, area)
        self.unstage()
        self.clear_marks()

    @chapter("Results: 32B reasoning post-training")
    def results_trio(self, p):
        self.travel(p.subsection("5.3  What reasoning post-training changes"))
        self.beat(
            "Turning to the thirty-two B trio: hypothesis one expected reasoning models to prune tail dimensions, yet normalized participation ratio at layer fifty-three actually edges upward from zero point eight five to one point zero seven.",
            ("participation ratio", "hl", p.block("H1 predicts a falling", page=4)),
        )
        area = self.stage("aside", target=p.figure(3, caption=False), frac=0.44)
        anim_fig3_trio_decomposition(self, area)
        self.unstage(to=p.figure(3, caption=False))
        area_wr = self.stage("aside", target=p.figure(3, caption=False), frac=0.44)
        anim_writer_reader_heat(self, area_wr)
        self.unstage(to=p.subsection("5.3  What reasoning post-training changes"))
        self.beat(
            "Those writer-by-reader swaps prove the instruction code survived inside R one and Kyu W Kyu, though note honestly that final-answer positions behave far less cleanly and yield unstable negative recovery.",
            ("Instruct", "hl", p.find("Instruct reader", page=4)),
            ("unstable", "ul", p.find("Swaps on answer positions", page=4)),
        )
        self.bubble(
            self.here("answer positions"),
            "Caveat: Answer Swaps",
            "Writer x Reader swaps hold cleanly in <think>; answer positions yield unstable negative R.",
            kind="note",
        )
        self.clear_marks()

    @chapter("Results: RLVR data versus KL dose")
    def results_rlvr(self, p):
        self.travel(p.subsection("5.4  Data, not dose"))
        self.beat(
            "Finally, our controlled R L V R twist. On Open R one Math, standard G R P O stays stuck at reward zero point one three four, below even the zero point two close bonus, while entropy explodes upward.",
            ("Open R one Math", "hl", p.block("OpenR1 std-GRPO runs", page=4)),
            ("explodes", "circle", p.find("OpenR1 std-GRPO", page=4)),
        )
        area = self.stage("aside", target=p.figure(4, caption=False), frac=0.45)
        anim_fig4_data_vs_dose(self, area)
        self.unstage(to=p.figure(4, caption=False))
        area2 = self.stage("aside", target=p.figure(4, caption=False), frac=0.45)
        anim_weights_text_matrix(self, area2)
        self.unstage(to=p.figure("Table 1", caption=False))
        tbl = p.figure("Table 1", caption=False)
        self.look(tbl)
        self.beat(
            "Table one summarizes every preregistered verdict honestly: G S M eight K reaches point zero five six K L with zero tax, while our Llama operator narrowly misses half at point four nine and Kwen three fails causally.",
            ("zero tax", "circle", p.cell(tbl, "Pass", nth=2)),
            ("narrowly misses", "circle", p.cell(tbl, row="Operator", col="Verdict")),
        )
        self.unstage()
        self.bubble(
            p.find("Verdict", page=5),
            "Dose Confound Checked",
            "OpenR1 mctrl at step 150 (KL 0.0046) matches std step 50 (KL 0.0058), so preservation is dose-confounded.",
            kind="note",
        )
        self.clear_marks()

    @chapter("Mechanistic framing and next tracks")
    def takeaway_next(self, p):
        self.travel(p.section("6  Discussion"))
        eq4 = self.lift_equation(
            p.eq(4),
            r"\Delta z", r"\approx", r"J_{F_{\theta,l}}(h)", r"v_l(x, c)",
            colors={"J_{F_{\theta,l}}(h)": READ_COL, "v_l(x, c)": SIG_COL},
        )
        self.explain(
            eq4,
            "To first order, output logit change equals downstream sensitivity times the hidden instruction vector.",
            ("downstream sensitivity", 2, "Readout Jacobian J", READ_COL, DOWN),
            ("instruction vector", 3, "Instruction Signal v_l", SIG_COL, UP),
            pad=0.25,
        )
        self.unstage(to=p.block("Caveats.", page=5))
        self.beat(
            "Five honest caveats remain: R one and Kyu W Kyu mix training pipelines, Open R one and G S M eight K differ on problem length and reward variance simultaneously, and K L divergence is not weight displacement.",
            ("Five honest caveats", "hl", p.block("Caveats.", page=5)),
        )
        self.travel(p.section("7  Next experiments"))
        self.beat(
            "Guided by our novelty review, three focused follow-up tracks turn these pieces into an airtight publication.",
            ("three focused follow-up", "hl", p.block("Same-dataset difficulty", page=6)),
        )
        area = self.stage("full")
        anim_next_tracks(self, area)
        self.unstage(to=p.section("8  Conclusion"))
        self.dim(p.block("Instructions about reasoning", page=6))
        self.read("Instructions about reasoning remain represented in reasoning models; what training erodes is their causal authority over the computation that follows, and whether it does so depends on the training regime.")
        self.beat(
            "Pinpointing what inside a hard low-reward regime erodes that causal authority is the exact target next.",
            ("erodes that causal authority", "ul", "which property of a hard, low-reward regime causes the erosion"),
        )
        self.clear_marks()
