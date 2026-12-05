"""Represented but Not Obeyed? : walkthrough of the CoT-control / RLVR working note. Build: vk build . all -q h

STORY
Takeaways: (1) the instruction is read late, from its own keys and values, as a shift spread over many
dimensions that depends on context (Llama; on Qwen3 one direction suffices); (2) reasoning post-training keeps
the shift's dimensions but cuts its norm ~40% and the downstream gain 5-6x: represented, less obeyed;
(3) whether RLVR taxes control depends on the training regime, not the KL dose.
Running picture: instruction -> signal v (orange) -> sensitivity J (pink) -> effect, i.e. dz ~ J v.
Chapters
 1 question: why CoT control matters, the puzzle, two answers -> running picture -> four claims
 2 positioning: 2026 literature -> what is established vs open -> novelty sentence
 3 traps: closing entanglement, double BOS, add5L, each with its code fix -> effects left are the model's
 4 design A: recovery R (eq 1) -> KV splice code -> dose-matched gradient code
 5 design B: operator inputs (eq 2) + lemma splits -> 32B trio hypotheses + PR/gain/swap code
 6 design C: RLVR runs, inst_eff (eq 3), Shapley weights x text code
 7 fig1: KV A_inst, replace5L ~ 1L -> instruction read late
 8 fig2: full vs dose-matched gradient (Llama pass, Qwen3 null), context operator, honest misses
 9 fig3: H1 rejected, norm -40%, gain /5-6 on running picture, writer x reader swaps
10 fig4: OpenR1 reward/entropy, inst_eff vs KL, flat-KL step, GSM8K, 71% weights, mctrl confound
11 next: dz ~ J v (eq 4), proposed framing + novelty scores, three experiments
12 conclusion: read claim, underline open question, recap over the running picture
Numbers: docs/experiments.md (git dbd7728_d567ff49) and sec3/results/*.json, cited inline.
"""
from vk.walk import *  # noqa: F403
from anims import (BASE, CONTEXT, GAIN, GSM, KEYWORD, OPENR1, SIGNAL, code_walk, control_picture, formula,
                   novelty_chart, room)
import anims_code as C


class Paper(Video):
    title = "Represented but Not Obeyed?"

    # ------------------------------------------------------------------ 1
    @chapter("The question")
    def question(self, p):
        self.beat("This working note on chain of thought control asks one question: are instructions about "
                  "reasoning still represented inside the model, but no longer obeyed?",
                  ("one question", "box", p.find("Represented but Not Obeyed?")), go=p.find("Represented but Not Obeyed?"))
        self.beat("Ask a reasoning model to write its thoughts in lowercase, or never to name a certain word, "
                  "and it often fails.",
                  ("often fails", "hl", "often fail to follow instructions"), go=p.block("Reasoning models often fail"))
        self.clear_marks()
        self.beat("Why care? Monitoring reads a model's reasoning in plain text, and works best if the model cannot "
                  "steer that text on request. So control matters in both directions: too little, and instructions "
                  "are ignored; too much, and a monitor can be fooled.",
                  ("monitoring", "hl", "one of the few oversight tools"), ("both", "hl", "cuts both ways"),
                  go=p.block("Chain-of-thought monitoring is one"))
        self.beat("Two kinds of control behave differently: formatting, such as lowercase or no commas, and "
                  "semantic suppression, such as never mentioning a word.",
                  ("formatting", "hl", "formatting control"), ("semantic", "hl", "semantic suppression"))
        self.clear_marks()
        # p.1 Introduction, second paragraph (Yueh-Han et al. 2026 as summarized in novelty_chatgpt.md)
        self.beat("The puzzle: reasoning models trained with R L were found to control their chains of thought less. "
                  "Why would learning to reason remove the ability to obey an instruction about reasoning?",
                  ("trained with", "hl", "RL-trained reasoners control them less"),
                  go=p.block("The puzzle we start from"))
        self.beat("There are two possible answers. Either the instruction is no longer represented, or it is "
                  "represented and the rest of the computation no longer acts on it.",
                  ("Either", "hl", "no longer represented, or it is represented"))
        area = self.stage("over")
        pic = control_picture(1.0, 1.0)
        fit(pic, area.copy().stretch_to_fit_height(area.height * 0.65).align_to(area, UP))
        eq = formula().next_to(pic, DOWN, buff=0.5)
        with self.voice("Here is the picture this video keeps coming back to. The instruction writes a signal "
                        "into the residual stream, in orange. Later layers read it with some sensitivity, in pink.") as n:
            n.play_at("instruction", FadeIn(pic[0]), run_time=0.6)
            n.play_at("writes", GrowArrow(pic[1]), FadeIn(pic[2]), run_time=0.8)
            n.play_at("Later", FadeIn(pic[3]), FadeIn(pic[4]), Create(pic[5]), run_time=0.8)
        with self.voice("The effect on the next token is roughly the product of the two.") as n:
            self.play(GrowFromEdge(pic[6], DOWN), FadeIn(pic[7]), FadeIn(pic[8]), run_time=0.8)
            n.play_at("product", Write(eq), run_time=0.8)
        self.source("schematic")
        hold = pic.copy()
        with self.voice("So a model can lose control in two ways: by writing a weaker signal, or by reading it "
                        "less. The note's answer, in short: both happen, and the reading drops far more.") as n:
            weak = fit(control_picture(0.55, 1.0), hold).move_to(hold)
            n.play_at("weaker", Transform(pic, weak), run_time=0.9)
            less = fit(control_picture(1.0, 0.3), hold).move_to(hold)
            n.play_at("reading it", Transform(pic, less), run_time=0.9)
        self.unstage(to=p.block("Contributions."))
        self.beat("The note makes four claims: three measurement artifacts removed, then a causal map of where "
                  "control lives, a comparison of thirty-two B checkpoints, and a controlled R L experiment.",
                  ("artifacts", "hl", "A measurement audit"), ("causal map", "hl", "A causal map of where control lives"),
                  ("comparison", "hl", "A 32B checkpoint comparison"), ("controlled", "hl", "controlled RLVR experiment"))

    # ------------------------------------------------------------------ 2
    @chapter("What 2026 already showed")
    def positioning(self, p):
        self.beat("Where does this sit? A lot happened in twenty twenty-six, and the positioning pass from "
                  "December third is blunt about it. The summaries that follow come from that pass, which judged "
                  "several recent preprints from their abstracts.",
                  ("positioning", "hl", "positioning pass of December 3, 2026"), go=p.heading("Related work"))
        self.beat("Yueh-Han and colleagues set out the original trends that tie R L V R and task difficulty to "
                  "lower controllability.", ("trends", "hl", "establish the original trends"))
        self.beat("OpenAI's Astra report found the reverse in frontier models: controllability can rise during R L "
                  "with only final-answer grading. They note R L lowered it for a seven B model, but not at thirty-two B.", ("rise", "hl", "can increase during RL"), ("seven", "hl", "for a 7B model"))
        self.beat("Van Deventer and colleagues trace low controllability to the opening tokens: instructions raise "
                  "the probability of compliant tokens even when the model visibly fails.",
                  ("opening", "hl", "initiation problem"), ("visibly", "hl", "even when the model visibly fails"))
        self.beat("Redwood Research traced over seventy percent of a steering gain to attention in six late layers. "
                  "And Dolev and colleagues show that placing the instruction inside the reasoning trace raises control.",
                  ("seventy", "hl", "six late layers"), ("placing", "hl", "inside the reasoning trace raises controllability"))
        self.clear_marks()
        self.beat("On training, Cheng and colleagues find that overly hard R L V R problems give poor learning "
                  "signals, Prasanth and colleagues tie collapse to entropy growth, and Laubrock shows post-training "
                  "can change how a model reads out what it still represents.",
                  ("overly", "hl", "overly difficult RLVR problems"), ("entropy", "hl", "sharp entropy"),
                  ("reads out", "hl", "how a model reads out what it represents"),
                  go=p.block("On training, Cheng"))
        area = self.stage("over")
        known = threads([("Latent control survives", "Dolev et al.; Van Deventer et al.", BASE),
                         ("RL can raise control", "OpenAI, Astra models", BASE),
                         ("Late layers mediate steering", "Redwood Research", BASE),
                         ("Hard RLVR degrades training", "Cheng et al.; Prasanth et al.", BASE)], size=26)
        open_ = threads([("Signal versus downstream sensitivity", "novelty 8.5 out of 10", GAIN),
                         ("Training regime decides which", "novelty 8 out of 10", OPENR1)], size=26)
        board = compare(known, open_, "ALREADY ESTABLISHED", "OPEN, AND OURS TO PROTECT")
        fit(board, area)
        with self.voice("So the broad claims are not new. That control survives in reasoning models, and that R L can "
                        "raise it, are both established."):
            self.play(FadeIn(board[0], shift=UP * 0.1), run_time=0.8)
        with self.voice("What the pass rates as most original is narrower: splitting control loss into a weaker signal "
                        "versus weaker downstream sensitivity, and tying that split to the training regime."):
            self.play(FadeIn(board[1], shift=UP * 0.1), Create(board[2]), run_time=0.8)
        self.unstage(to=p.block("What is new here."))
        self.read("The novelty worth protecting is the decomposition of control loss into attenuated instruction "
                  "signal and reduced downstream causal sensitivity")

    # ------------------------------------------------------------------ 3
    @chapter("Three measurement traps")
    def traps(self, p):
        self.beat("First, three artifacts had to go. Each had produced effects that looked real.",
                  ("three", "hl", "Three artifacts had to be removed"), go=p.heading("Measurement pitfalls"))
        self.beat("The first is closing entanglement. Score the lowercase rule only on traces that close their thinking "
                  "tag, and compliance gets tied to closing.",
                  ("closing", "hl", "Closing entanglement."), ("tied", "hl", "ties compliance to closing"))
        area = self.stage("over")
        code_walk(self, area, C.THINK_SPAN, [
            ("The helper splits the trace at the closing tag, but returns a closed flag instead of dropping "
             "traces that never close.", [4], "closed flag returned, open traces kept", SIGNAL),
            ("The grade is computed whether or not the trace closed, and the closed rate is kept apart.", [7, 8, 9], "graded either way; closed rate kept apart", SIGNAL),
            ("A run with no rule gives a baseline: the instruction effect is violations without the rule "
             "minus violations with it.", [11], "no rule minus rule", GAIN),
        ], title="sec3/common.py · sec3/eval_rl_vllm.py")
        self.unstage(to=p.block("Double BOS."))
        self.beat("The second trap is double B O S. Chat strings sent to v L L M made Llama see two beginning-of-sequence tokens, "
                  "so sampler and trainer disagreed.",
                  ("double", "hl", "Double BOS."), ("two beginning", "hl", "two BOS tokens"))
        area = self.stage("over")
        top = area.copy().stretch_to_fit_height(area.height * 0.62).align_to(area, UP)
        blk = code_walk(self, top, C.CLEAN_BOS, [
            ("The fix tokenizes once and hands v L L M the token ids, so it adds nothing.", [1, 2, 3, 4],
             "token ids in, no extra BOS", SIGNAL),
        ], title="sec3/eval_rl_vllm.py")
        logs = VGroup(M("step 1  vLLM vs HF top-1 logp diff = 1.80007   (before)", size=22, color=OPENR1),
                      M("step 1  vLLM vs HF top-1 logp diff = 0.01375   (after)", size=22, color=GSM)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        logs.next_to(blk[0], DOWN, buff=0.6).align_to(blk[0], LEFT)
        with self.voice("At step one the trainer compares the two engines. Before the fix, the top token's log "
                        "probability differed by 1.8. After it, by about 0.014.") as n:
            n.play_at("Before", FadeIn(logs[0], shift=UP * 0.1), run_time=0.6)
            n.play_at("After", FadeIn(logs[1], shift=UP * 0.1), run_time=0.6)
        self.source("Jean-Zay logs s3_smoke_wa-1153633 · s3_wb_gsm140-1156053")
        self.unstage(to=p.block("Repeat-addition saturation."))
        self.beat("The third is repeat-addition saturation. The shift at one layer already contains everything added "
                  "upstream, because the residual stream carries it forward.",
                  ("third", "hl", "Repeat-addition saturation."))
        area = self.stage("over")
        code_walk(self, area, C.ADD5L, [
            ("So adding the forbid minus mention shift at five consecutive layers counts it about five times.",
             [5], "same shift added at 5 layers", OPENR1),
            ("Recovery collapsed: to minus three hundred thousand on Qwen3, and minus twenty-five on Llama.",
             [5], "R = -335,747 Qwen3 · -25.5 Llama", OPENR1),
            ("Replacing instead of adding, or adding at one layer only, avoids this, and the two agree.", [7, 8], "replace5L ≈ one layer", GSM),
        ], title="sec3/exp_causal_mechanism.py")
        self.unstage(to=p.block("Replacing the residual instead"))
        self.beat("With these three gone, the effects that remain are about the model, not the harness.",
                  ("remain", "hl", "or adding at one layer avoids this"))

    # ------------------------------------------------------------------ 4
    @chapter("Design: recovery and Job 1")
    def design_job1(self, p):
        self.beat("Every causal test uses one setup: two prompts of equal token length, one forbidding a keyword "
                  "X, the other merely mentioning it.",
                  ("equal", "hl", "two prompts of equal token length"), ("merely", "hl", "one merely mentions it"),
                  go=p.heading("4.1 Recovery metric"))
        eq = self.lift_equation(p.eq(1), "R", "=", "1-", r"\mathrm{KL}(p_f\,\|\,p_\pi)", r"\,/\,",
                                r"\mathrm{KL}(p_f\,\|\,p_m)")
        self.explain(eq, "Recovery compares whole distributions, not one token. The term on the right is how far "
                         "the forbid distribution sits from the mention one: the instruction's full effect. The middle "
                         "term is how far it still sits after a patch.",
                     ("on the right", 5, "full effect of the rule", SIGNAL),
                     ("middle", 3, "what the patch leaves", BASE))
        self.say("One means the patch reproduces everything the instruction does; zero, nothing; below zero, worse.")
        self.unstage(to=p.heading("4.2 Job 1"))
        self.beat("Job one asks where the instruction acts. With equal lengths, rotary positions line up, so "
                  "key-value caches can be spliced by token group and layer band.",
                  ("rotary", "hl", "rotary positions align"), ("spliced", "hl", "spliced"))
        area = self.stage("over")
        code_walk(self, area, C.MIXED_KV, [
            ("This helper builds the mixed cache. A mask picks positions, say the instruction tokens, and a "
             "range picks layers.", [0, 2], "positions × layer band", SIGNAL),
            ("Inside the range, keys and values come from the forbid run at the masked positions, and from the "
             "mention run elsewhere.", [6, 7, 8], "forbid KV where masked", SIGNAL),
            ("Outside it, pure mention. One forward pass then gives the patched distribution.", [9, 10], "mention KV elsewhere", BASE),
        ], title="sec3/exp_causal_mechanism.py · _build_mixed_kv (condensed)")
        self.unstage(to=p.block("We compare"))
        self.beat("How many directions does control need? The cleanest rival to the full shift is the steepest "
                  "local direction: the gradient of the keyword's log probability.",
                  ("steepest", "hl", "steepest"))
        area = self.stage("over")
        code_walk(self, area, C.DOSE, [
            ("A binary search scales the gradient until it lowers the keyword's log probability exactly as much "
             "as the full shift does.",
             [0, 3, 4, 5, 6, 7, 8, 9, 10], "match the drop in log P(X)", BASE),
            ("Both now remove the keyword equally. If control were one switch, recovery would match too.", [11], "then compare R", SIGNAL),
        ], title="sec3/exp_operator_regression.py · grad_neg_dose (condensed)")
        self.unstage(to=p.block("If control were one switch"))

    # ------------------------------------------------------------------ 5
    @chapter("Design: operator and 32B trio")
    def design_job23(self, p):
        self.beat("Job two asks what the shift depends on. A linear map is fitted to predict it, and then tested "
                  "on keywords it never saw.",
                  ("linear", "hl", "reduced-rank ridge map"), go=p.heading("4.3 Job 2"))
        eq = self.lift_equation(p.eq(2), r"[\,W_U(X)", ",", r"h_{\mathrm{none}}(t)\,]", r"\;\longmapsto\;",
                                r"\Delta h_j")
        self.explain(eq, "Two inputs. The keyword's unembedding row says which word is forbidden. The context's "
                         "hidden state with no rule says what the model was about to predict. The output is the shift "
                         "the rule causes.",
                     ("keyword", 0, "which word", KEYWORD), ("context", 2, "what comes next", CONTEXT),
                     ("output", 4, "rule-induced shift", SIGNAL))
        self.unstage(to=p.block("grouped by keyword lemma"))
        self.beat("Folds are grouped by keyword lemma: twelve hundred events over about ninety-seven lemmas, so "
                  "every test keyword is unseen.", ("grouped", "hl", "grouped by keyword lemma"))
        area = self.stage("over")
        code_walk(self, area, C.OPREG, [
            ("Three input sets compete: the keyword alone, keyword plus this context, and keyword plus another "
             "context with the same keyword.", [1, 2, 3], "three rivals", INK),
            ("That third set is the key control: same word, wrong context.", [3], "same word, wrong context", BASE),
            ("And each fold holds out entire lemmas.", [5], "held-out keywords", CONTEXT),
        ], title="sec3/exp_operator_regression.py")
        self.unstage(to=p.heading("4.4 Job 3"))
        self.beat("Job three compares three thirty-two B models that share one architecture: Qwen 2.5 Instruct, "
                  "the R1 distill, and QwQ.",
                  ("one architecture", "hl", "share one architecture"))
        self.beat("Three hypotheses compete. H1: post-training prunes tail dimensions of the shift. H2: it lowers "
                  "the readout gain. H3: it shrinks the shift uniformly.",
                  ("prunes", "hl", "prunes tail dimensions"), ("lowers", "hl", "lowers the readout gain"),
                  ("shrinks", "hl", "shrinks the shift uniformly"))
        area = self.stage("over")
        code_walk(self, area, C.TRIO, [
            ("The participation ratio counts effective dimensions, divided by the count for paraphrase "
             "differences, so wording noise is not structure. H1 predicts it falls.",
             [0, 1, 2], "PR_norm: H1 says it falls", INK),
            ("Gain is the drop in the keyword's log probability per unit of shift norm. H2 predicts it falls.",
             [4], "gain: H2 says it falls", GAIN),
            ("Writer by reader swaps add one model's shift into another's state, separating what is written "
             "from how it is read.", [6, 7, 8], "writer's shift, reader's state", SIGNAL),
        ], title="sec3/exp_32b_trio.py (condensed)")
        self.unstage(to=p.block("Writer by reader swaps"))

    # ------------------------------------------------------------------ 6
    @chapter("Design: controlled RLVR")
    def design_rlvr(self, p):
        self.beat("Those checkpoints differ in more than R L, so the last design trains Llama eight B directly, "
                  "with G R P O on either OpenR1 math or G S M eight K.",
                  ("trains", "hl", "We train Llama-3.1-8B with GRPO"), go=p.heading("4.5 Jobs 0 and 4"))
        eq = self.lift_equation(p.eq(3), r"\mathrm{inst\_eff}", "=", r"\mathrm{viol}(\text{no rule})", "-",
                                r"\mathrm{viol}(\text{rule})")
        self.explain(eq, "The outcome is the instruction effect: how much the rule lowers violations per "
                         "opportunity, against the same model given no rule. A model that writes lowercase anyway gets "
                         "no credit.",
                     ("lowers", 4, "with the rule", SIGNAL), ("no rule", 2, "the model's habit", BASE))
        self.unstage(to=p.block("weights by text experiment"))
        self.beat("One more design: weights by text. Training changes both the weights and the traces the model "
                  "writes. Which one carries a loss of control?", ("weights by text", "hl", "weights by text experiment"))
        area = self.stage("over")
        code_walk(self, area, C.SHAPLEY, [
            ("Each checkpoint is teacher-forced on each checkpoint's traces, a five by five grid. The weights "
             "effect is measured on the base text and on the trained text.", [1, 2], "weights effect, two texts", SIGNAL),
            ("Their average is the Shapley share: the part of the change that belongs to the weights.", [3, 4],
             "share owed to weights", SIGNAL),
        ], title="sec3/exp_weights_x_text.py")
        self.unstage()

    # ------------------------------------------------------------------ 7
    @chapter("Result: where control lives")
    def result_fig1(self, p):
        self.beat("First result: where does the instruction act?", go=p.heading("5.1 Where control lives"))
        area = self.stage("aside", target=p.figure(1, caption=False))
        names = ["Qwen3 rule KV", "Llama rule KV", "Qwen3 trace KV", "Llama trace KV"]
        # kv_span_mixing A_inst__all / C_trace__all, sec3/results/exp_mech/*_causal_mechanism.json
        g, bars, nums = bar_chart(names, [0.556, 0.721, -0.013, 0.272], [SIGNAL, SIGNAL, BASE, BASE], top=0.85,
                                  bottom=-0.05, fmt="{:+.2f}", height=2.4, bar_w=0.8, gap=1.1)
        fit(g, room(area))
        with self.voice("Splice only the instruction tokens' keys and values, across all layers, and most of the "
                        "forbid shift comes back: 0.56 of it on Qwen3 eight B, and 0.72 on Llama.") as n:
            self.play(FadeIn(g[0]), FadeIn(g[3]), run_time=0.6)
            n.play_at("0.56", GrowFromEdge(bars[0], DOWN), FadeIn(nums[0]), run_time=0.6)
            n.play_at("0.72", GrowFromEdge(bars[1], DOWN), FadeIn(nums[1]), run_time=0.6)
        with self.voice("The trace's keys and values add some on Llama, 0.27, and nothing on Qwen3."):
            self.play(*[GrowFromEdge(bars[i], DOWN) for i in (2, 3)], FadeIn(nums[2]), FadeIn(nums[3]), run_time=0.8)
        self.source("sec3/results/exp_mech · N = 64 single-token items")
        with self.voice("Next, depth. A single late-layer residual patch does as well as replacing five layers: "
                        "0.76 against 0.75 on Qwen3, and 0.79 against 0.82 on Llama."):
            # multi_layer_audit replace5L / 1L_last5L
            # orange = replace five layers, grey = one layer (same slots as rule / trace above)
            self.play(*rebar(g, [0.745, 0.818, 0.755, 0.794],
                             ["Qwen3 replace 5 layers", "Llama replace 5 layers", "Qwen3 one layer", "Llama one layer"]),
                      run_time=1.2)
        self.say("And in panel c, recovery climbs with depth.")
        self.unstage(to=p.block("Splicing only the instruction"))
        self.beat("So the rule lives in its own tokens' keys and values, and late layers read it.",
                  ("late", "hl", "A single late-layer residual patch matches"))

    # ------------------------------------------------------------------ 8
    @chapter("Result: many directions, read in context")
    def result_fig2(self, p):
        self.beat("Is control one switch? On Llama, the full shift recovers 0.85 at layer twenty-two and 0.94 at "
                  "layer twenty-nine. The dose-matched gradient recovers only 0.49 and 0.52.",
                  ("0.85", "circle", "0.845"), ("0.49", "circle", "0.490"), go=p.block("On Llama the full shift"))
        area = self.stage("aside", target=p.figure(2, caption=False))
        names = ["Llama L22 full", "Llama L22 gradient", "Llama L29 full", "Llama L29 gradient",
                 "Qwen3 L25 full", "Qwen3 L25 gradient"]
        vals = [0.845, 0.490, 0.939, 0.515, 0.589, 0.562]   # sec3/results/exp_opreg/*.json patch_arms
        g, bars, nums = bar_chart(names, vals, [SIGNAL, BASE] * 3, top=1.0, fmt="{:.2f}", height=2.4, bar_w=0.7, gap=0.7)
        fit(g, room(area))
        with self.voice("Both patches remove the keyword equally, so on Llama about half of what the instruction does "
                        "to the distribution lies off the steepest direction."):
            self.play(FadeIn(g[0]), FadeIn(g[3]), *[GrowFromEdge(bars[i], DOWN) for i in range(4)],
                      *[FadeIn(nums[i]) for i in range(4)], run_time=1.0)
        with self.voice("Qwen3 differs. The gradient recovers 0.56, against 0.59 for the full shift: one direction "
                        "is enough there. The preregistered test passes on Llama and is null on Qwen3."):
            self.play(*[GrowFromEdge(bars[i], DOWN) for i in (4, 5)], FadeIn(nums[4]), FadeIn(nums[5]), run_time=0.8)
        self.play(FadeOut(g), run_time=0.4)
        names = ["Llama keyword + context", "Llama keyword only", "Llama wrong context",
                 "Qwen3 keyword + context", "Qwen3 keyword only", "Qwen3 wrong context"]
        vals = [0.395, 0.345, 0.325, 0.512, 0.467, 0.452]   # cos_by_arm rank 256, exp_opreg
        g2, bars2, nums2 = bar_chart(names, vals, [CONTEXT, KEYWORD, BASE] * 2, top=0.6, fmt="{:.2f}", height=2.4,
                                     bar_w=0.7, gap=0.7)
        fit(g2, room(area))
        with self.voice("Panel b asks what the shift depends on. On held-out keywords, adding the context's state "
                        "raises the cosine with the true shift, to 0.40 on Llama and 0.51 on Qwen3, above the keyword "
                        "alone and above the wrong context."):
            self.play(FadeIn(g2[0]), FadeIn(g2[3]), *[GrowFromEdge(b, DOWN) for b in bars2],
                      *[FadeIn(x) for x in nums2], run_time=1.2)
        self.source("held-out-lemma cosine, rank 256 · exp_opreg")
        self.unstage(to=p.block("Held-out lemma cosine"))
        self.beat("Causally, on Llama the predicted shift recovers 0.20, against 0.03 and 0.02 for the two controls, "
                  "and both gaps exclude zero.",
                  ("0.20", "circle", "0.204"), ("gaps", "hl", "with intervals excluding zero"))
        self.bubble(self.here("a narrow miss"), "Two honest misses", "Gate: operator recovers at least half of "
                    "full R. Llama reaches 0.49 of it. On Qwen3, causal R is negative: a fail.", kind="note",
                    say="Two misses, kept in view. The gate wanted half the full recovery, and Llama reaches 0.49 "
                        "of it. On Qwen3 the operator's causal recovery is negative, a clear fail.")
        self.beat("So on Llama, control is spread over many directions and depends on what the model was about to "
                  "say. The geometry of that dependence is still unexplained.",
                  ("depends", "hl", "above both controls"))

    # ------------------------------------------------------------------ 9
    @chapter("Result: what reasoning training changes")
    def result_fig3(self, p):
        self.beat("Now the 32 B trio. H1 predicted fewer dimensions. Instead, the normalized participation ratio at "
                  "layer fifty-three rises, from 0.85 to 1.06 and 1.07. Nothing is pruned.",
                  ("rises", "hl", "rises from 0.851 to 1.060"), go=p.heading("5.3 What reasoning"))
        area = self.stage("aside", target=p.figure(3, caption=False))
        # med_norm 228.0 -> 181.7 -> 134.5 ; L53 gain 0.0104 -> 0.0017 -> 0.0022 (trio_32b_report.json)
        pic = control_picture(1.0, 1.0, tag="Qwen2.5-32B Instruct")
        fit(pic, area)
        hold = pic.copy()
        self.play(FadeIn(pic), run_time=0.7)
        with self.voice("The signal does shrink. The median shift norm falls from 228 in the Instruct model to 182 "
                        "in R1 and 135 in QwQ, about forty percent.") as n:
            r1 = fit(control_picture(181.7 / 228, 1.0, tag="R1-Qwen-32B"), hold).move_to(hold)
            n.play_at("182", Transform(pic, r1), run_time=0.8)
            qwq = fit(control_picture(134.5 / 228, 1.0, tag="QwQ-32B"), hold).move_to(hold)
            n.play_at("135", Transform(pic, qwq), run_time=0.8)
        with self.voice("But the gain falls much further: from about 0.010 to 0.0017 and 0.0022, five to six times. "
                        "The instruction is still written. It is read far more weakly.") as n:
            last = fit(control_picture(134.5 / 228, 0.0022 / 0.0104, tag="QwQ-32B"), hold).move_to(hold)
            n.play_at("five", Transform(pic, last), run_time=1.0)
        self.source("L53 · trio_32b_report.json · sizes to scale")
        self.unstage()
        fig = p.figure(3, caption=False)
        self.look(p.sub(fig, 0.53, 0.0, 1.0, 1.0))
        # writer_x_reader_swap[reader]["W=writer__L53__think"], trio_32b_report.json (rows reader, columns writer)
        self.beat("The swaps add a second view. Put the R1 or QwQ shift into the Instruct model, and it suppresses the "
                  "keyword more, minus 1.07 and minus 0.39, than inside its own model, about minus 0.3.",
                  ("1.07", "circle", p.sub(fig, 0.70, 0.10, 0.80, 0.345)),
                  ("0.39", "circle", p.sub(fig, 0.82, 0.10, 0.92, 0.345)),
                  ("own", "circle", p.sub(fig, 0.70, 0.365, 0.80, 0.61)))
        self.beat("The reverse is not clean. The Instruct shift moves the QwQ reader a lot, minus 4.6, but recovery is "
                  "hugely negative: it scrambles the distribution instead of reproducing the rule. So the reasoning "
                  "reader is not deaf to everything; it is the trained model's own signal that it reads weakly.",
                  ("4.6", "circle", p.sub(fig, 0.575, 0.63, 0.68, 0.87)))
        self.unstage(to=p.block("H1 predicts a falling"))
        self.bubble(self.here("Swaps on answer positions are unstable"), "Caveats", "R1-Qwen and QwQ are not "
                    "checkpoints of one run; equal PR does not prove the same subspace; answer-region swaps are unstable.",
                    kind="note", say="Three caveats. These models are not checkpoints of one run, equal participation "
                    "ratio does not prove the same subspace, and swaps in the answer region are unstable.")
        self.beat("Reasoning post-training keeps the instruction represented, and cuts its causal authority.",
                  ("authority", "hl", "five- to six-fold"))

    # ------------------------------------------------------------------ 10
    @chapter("Result: data, not dose")
    def result_fig4(self, p):
        self.beat("The controlled runs. OpenR1 is hard for Llama: mean reward 0.134, below the 0.2 bonus a rollout "
                  "earns just for closing its thinking tag. Entropy rises from 1.48 to 2.44.",
                  ("0.134", "circle", "0.134"), ("bonus", "hl", "below the 0.20 bonus"),
                  ("Entropy", "hl", "entropy rises from 1.48 to 2.44"), go=p.heading("5.4 Data, not dose"))
        area = self.stage("over")
        code_walk(self, area, C.REWARD, [
            ("A wrong answer that at least closes the tag earns 0.2. A mean below that means most rollouts "
             "never close.", [0], "close bonus 0.2 · mean 0.134", OPENR1),
        ], title="sec3/exp7_8_rlvr.py", code_frac=0.75, size=20)
        self.unstage()
        area = self.stage("aside", target=p.figure(4, caption=False))
        # OpenR1 std_grpo steps 0/50/100/150: KL from eval_n200_wave1_allsteps.json, effect from job7_noinst_cleanbos.json
        # GSM8K steps 0/35/70/105/140: eval_gsm_140.json (kl_to_init, inst_effect_lc_viol_opp_no_math)
        plot = line_plot({"OpenR1": ([0, 0.0058, 0.0272, 0.0261], [0.0986, 0.0866, 0.0674, 0.0373], OPENR1),
                          "GSM8K": ([0, 0.0331, 0.0437, 0.0552, 0.0562], [0.0976, 0.1141, 0.1092, 0.1122, 0.1132], GSM)},
                         x_range=[0, 0.06, 0.02], y_range=[0, 0.12, 0.04], x_label="policy KL to start",
                         y_label="instruction effect", x_len=6.0, y_len=2.6, smooth=False)
        fit(plot, room(area, 0.6))
        with self.voice("Plot the lowercase instruction effect against how far the policy moved. OpenR1 falls from "
                        "0.099 to 0.037, a sixty-two percent loss, at a K L of 0.026."):
            self.play(*plot.draw(order=["OpenR1"]), run_time=2.0)
        with self.voice("Look at its last two checkpoints. K L stays flat, near 0.027 and then 0.026, while the effect "
                        "halves. Dose cannot explain that step."):
            pts = VGroup(*[Dot(plot.ax.c2p(x, y), color=GOLD, radius=0.07) for x, y in ((0.0272, 0.0674), (0.0261, 0.0373))])
            self.play(FadeIn(pts), run_time=0.6)
        with self.voice("G S M eight K moves more than twice as far, to a K L of 0.056, and the effect grows, from 0.098 "
                        "to 0.113, while reward rises from 0.49 to 0.91 and accuracy from 0.78 to 0.83."):
            self.play(Create(plot.curves["GSM8K"]), FadeIn(plot.labels["GSM8K"]), FadeOut(pts), run_time=1.2)
            commas = T("GSM8K no-commas effect: +2.18 → +3.72 commas per 100 words", size=22, color=GSM)
            commas.next_to(plot, DOWN, buff=0.15)
            self.play(FadeIn(commas), run_time=0.5)
        self.unstage()
        fig = p.figure(4, caption=False)
        self.look(p.sub(fig, 0.47, 0.0, 1.0, 1.0))
        # 71%: Shapley weights share W_0 -> W_150 on matrix_lc_logit_gap, exp_wxt_llama_s0.json (recomputed)
        self.say("Who carries the OpenR1 loss? In the weights by text grid, the weights explain seventy-one percent "
                 "of the shift in capitalization log odds.")
        self.unstage(to=p.block("The OpenR1 control-regularized"))
        self.bubble(self.here("so its preservation is confounded"), "Dose-confounded arm", "The control-regularized "
                    "run at step 150 has KL 0.0046, close to standard step 50 at 0.0058.", kind="note",
                    say="One arm is set aside: the control-regularized run kept its control, but had moved no further "
                        "than the standard run at step 50, so it may just be low dose.")
        self.bubble(self.here("so its preservation is confounded"), "Not yet causal", "OpenR1 and GSM8K differ in "
                    "difficulty, length, reward density and variance at once. KL is not weight drift.", kind="note",
                    say="And the comparison is not yet causal. The two datasets differ in difficulty, length and "
                        "reward density all at once.")
        self.beat("Whether R L V R taxes control depends on the training regime, not on how far the policy moves.",
                  ("regime", "hl", "Data, not dose"), go=p.heading("5.4 Data, not dose"))

    # ------------------------------------------------------------------ 11
    @chapter("Best next tracks")
    def next_tracks(self, p):
        self.beat("Where should this go next? The discussion writes the running picture as one line.",
                  go=p.heading("Discussion"))
        eq = self.lift_equation(p.eq(4), r"\Delta z", r"\;\approx\;", r"J_{F_{\theta,l}}(h)", r"\;", r"v_l(x,c)")
        self.explain(eq, "The effect on the logits is roughly the downstream sensitivity times the instruction signal.",
                     ("sensitivity", 2, "downstream sensitivity", GAIN), ("signal", 4, "instruction signal", SIGNAL),
                     keep=True)
        self.say("The trio shows both terms shrinking, the first far more. The R L runs show that the regime decides. "
                 "The strong paper joins the two.")
        self.unstage()
        area = self.stage("full")
        title = T("Represented but Not Obeyed", size=40, color=INK)
        sub = T("When does RL erode the causal authority of instructions over reasoning?", size=28, color=DIM)
        head = VGroup(title, sub).arrange(DOWN, buff=0.2).to_edge(UP, buff=0.6)
        with self.voice("The positioning pass suggests this framing: represented but not obeyed. When does R L erode "
                        "the causal authority of instructions over reasoning?") as n:
            self.play(FadeIn(title, shift=DOWN * 0.1), run_time=0.7)
            n.play_at("When", FadeIn(sub), run_time=0.6)
        low = area.copy().stretch_to_fit_height(area.height - head.height - 0.6).align_to(area, DOWN)
        chart, bars, nums = novelty_chart(low)
        with self.voice("Its originality scores set the priority: R L need not cut control, three out of ten; signal "
                        "versus sensitivity, eight and a half; the training-regime hypothesis, eight.") as n:
            self.play(FadeIn(chart[0]), FadeIn(chart[3]), run_time=0.5)
            n.play_at("three", GrowFromEdge(bars[0], DOWN), FadeIn(nums[0]), run_time=0.5)
            self.play(*[GrowFromEdge(bars[i], DOWN) for i in (1, 2)], FadeIn(nums[1]), FadeIn(nums[2]), run_time=0.5)
            n.play_at("eight and a half", GrowFromEdge(bars[4], DOWN), FadeIn(nums[4]), run_time=0.5)
            n.play_at("hypothesis", GrowFromEdge(bars[3], DOWN), FadeIn(nums[3]), run_time=0.5)
        tag = self.source("novelty_chatgpt.md, Dec 3 2026 · originality, not evidence")
        self.play(FadeOut(chart), FadeOut(tag), run_time=0.4)
        items = threads([
            ("1  Same-dataset difficulty at matched KL", "easy, medium and hard splits of one dataset; stop every run at equal policy KL", OPENR1),
            ("2  Signal and sensitivity along the Llama RLVR runs", "track signal norm ‖v‖ and downstream gain on the OpenR1 and GSM8K checkpoints", GAIN),
            ("3  What drives the updates", "task vs format reward gradients · ‖Δθ‖ · fixed-prefix per-token hazards · formatting vs suppression", SIGNAL),
        ], size=28)
        fit(items, low)
        with self.voice("Three experiments carry the most value. First, train on easy, medium and hard splits of one "
                        "dataset, stopping at the same policy K L, to isolate difficulty."):
            self.play(FadeIn(items[0], shift=RIGHT * 0.1), run_time=0.7)
        with self.voice("Second, and most important: measure signal norm and downstream gain along the controlled Llama "
                        "runs. That joins the mechanism and the training result into one account."):
            self.play(FadeIn(items[1], shift=RIGHT * 0.1), items[0].animate.set_opacity(0.4), run_time=0.7)
        with self.voice("Third, find what drives the updates. In G R P O, a group where every rollout fails has no "
                        "advantage at all, so split task and format reward gradients, and measure weight displacement."):
            self.play(FadeIn(items[2], shift=RIGHT * 0.1), items[1].animate.set_opacity(0.4), run_time=0.7)
        with self.voice("Across all three: fixed prefixes, per-token rates, and formatting kept apart from suppression."):
            self.play(*[it.animate.set_opacity(1) for it in items[:2]], run_time=0.8)
        self.unstage(to=p.heading("Next experiments"))

    # ------------------------------------------------------------------ 12
    @chapter("Conclusion")
    def conclusion(self, p):
        self.read("Instructions about reasoning remain represented in reasoning models", go=p.heading("Conclusion"))
        self.beat("What training erodes is their causal authority over the computation that follows, and whether it "
                  "does depends on the regime. The open question is what, in a hard, low-reward regime, causes it.",
                  ("open question", "ul", "The open question is which property"))
        area = self.stage("full")
        pic = control_picture(134.5 / 228, 0.0022 / 0.0104)
        rows = stack(T("1. The rule is read late, across many directions, in context.", size=28, color=SIGNAL),
                     T("2. Reasoning training keeps the signal, and turns its reader down.", size=28, color=GAIN),
                     T("3. Hard, low-reward RLVR erodes control; solvable RLVR does not.", size=28, color=OPENR1),
                     buff=0.3)
        rows.next_to(pic, DOWN, buff=0.7)
        fit(VGroup(pic, rows), area)
        with self.voice("To recap. The rule is read late, across many directions, and in context. Reasoning training "
                        "keeps the signal and turns its reader down. And hard, low-reward R L V R erodes control, "
                        "while solvable R L V R does not.") as n:
            self.play(FadeIn(pic), run_time=0.8)
            n.play_at("The rule", FadeIn(rows[0], shift=UP * 0.1), run_time=0.6)
            n.play_at("Reasoning", FadeIn(rows[1], shift=UP * 0.1), run_time=0.6)
            n.play_at("And hard", FadeIn(rows[2], shift=UP * 0.1), run_time=0.6)
        self.say("Represented, but not obeyed. Thanks for watching.")
        self.unstage(to=p.heading("Conclusion"))
