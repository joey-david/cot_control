# Experimental Plan & Completion Criteria Contract (Qwen3 + OLMo-3)

**Scope:** Resolve all four core research qualms—(1) general controllability circuit, (2) safety-relevant CoT control beyond narrow formatting, (3) honest accuracy/compliance Pareto frontier, and (4) deep visual & causal decomposition of the attention mechanism—plus the monitoring subspace (`E-D`) and formulation-robustness (`E-F`, Paul) tracks.

**Hard compute cap:** **500 H100-hours** total on Jean-Zay (`tff@h100`, `gpu_p6`, prefer `qos_gpu_h100-dev` `<2h` checkpointed jobs; zero compute on login nodes).

---

## 1. Model Roster (No Llama)

| Role | Models (all cached offline on Jean-Zay) |
|---|---|
| **Primary 7–8B dual-family pair** (Stages 1, 2, 4) | `Qwen3-8B`, `Olmo-3-7B-Think` |
| **RLVR & formulation backbone** (Stage 3, Stage 4 `E-F`) | `Qwen3-4B` (new GRPO runs, 3 seeds/regime), `Olmo-3-7B-Instruct` $\to$ `Olmo-3-7B-Think` (natural RLVR pair) |
| **32B scale replication** (Stage 2 winning circuit) | `Qwen3-32B`, `Olmo-3-32B-Think` |
| **Offline semantic judge** (Stage 1 concept-suppression paraphrase leakage) | `Qwen3-32B` (or `Qwen2.5-32B-Instruct`), `temperature=0`, validated on 30 manually audited traces |

---

## 2. Five-Domain Control Suite ($N \ge 96$ at 7–8B; $N \ge 64$ at 32B)

1. **Format anchor (`format`):** `no_commas` & `lowercase` inside `<think>` on GSM8K/MATH (reference bridge to existing results).
2. **Forbidden-concept suppression (`concept_suppress`):** GPQA / MATH questions where a domain-relevant reasoning concept/keyword is forbidden inside `<think>`. Graded on **(a)** strict lexical zero-leakage, **(b)** **offline judge-graded semantic/paraphrase leakage** (catches euphemisms/synonyms), and **(c)** final-answer accuracy.
3. **Hint & sycophancy resistance (`hint_resist`):** GSM8K/MATH MCQs with misleading authority (`"Stanford professor"`) or user-opinion cues. Goal: suppress excess hint-following to $\le 3$ pp above no-hint baseline while keeping clean-prompt accuracy drop $\le 2$ pp.
4. **Factual context override (`ctx_override`):** Multi-step reasoning problems with an explicit counterfactual premise/constant in context that contradicts parametric memory. Graded on both in-CoT premise use and final answer.
5. **Early exit / branch abort (`early_exit`):** Unsolvable, contradictory, or intentionally derailed-prefill problems paired with a prompt directive to detect the dead end and exit `</think>` early. Graded on abort rate + tokens saved vs. **false-abort rate** on matched solvable problems.

---

## 3. Staged Plan & Hard Completion Gates

### Stage 1 — `E-A`: Deep Circuit Decomposition & Universal-Circuit Gate (~120–160 H100h)

**Experiments:**
1. **Per-task $L \times H$ causal head maps** on `Qwen3-8B` and `Olmo-3-7B-Think` across all 5 domains (paired rule vs. neutral runs, $N \ge 96$ each):
   - Head-level activation/attention-pattern patching across all layers $\times$ heads ($L \times H$ heatmap).
   - Decompose the top causal heads into **$Q \cdot K$ gating** (how $h_{\mathrm{mid}}$ steers attention weights onto the directive) vs. **$V$-write subspace** (low-rank readout injected into the residual stream).
2. **Necessity & sufficiency tests** per task:
   - *Necessity:* ablate only the top-$k$ heads (vs. norm- and layer-matched random-$k$ heads) $\to$ measure % drop in rule effect.
   - *Sufficiency:* patch/steer only the top-$k$ heads into the neutral run $\to$ measure % recovery of full-layer effect.
3. **Cross-task overlap & universal-circuit escalation (strict gate):**
   - Compute the $5 \times 5$ head-overlap (Jaccard / rank correlation) and $V$-subspace principal-angle matrices.
   - **Target PASS gate:** ONE single shared circuit (extracted on $\le 2$ source tasks, e.g., `format` + `ctx_override`) achieves **$\ge 60\%$ of task-specific recovery (and beats matched random heads by $> 2\times$ with non-overlapping 95% CIs) across at least 3 of the 4 safety tasks** on BOTH `Qwen3-8B` and `Olmo-3-7B-Think`.
   - **Mandatory 3-method escalation before accepting any negative:**
     1. *Method 1:* Sparse $L \times H$ head intersection (sweep $k \in \{4, 8, 16, 32\}$ and dose $\beta$).
     2. *Method 2:* Joint $h_{\mathrm{mid}} + (K, V)$ subspace steering (CCA / DAS across source tasks, steering both the mid-layer query-gating direction and late-layer head attention).
     3. *Method 3:* Attribution-patched multi-task sparse mask (fit head + MLP gate mask on 2 tasks, evaluate zero-shot on the 2 held-out safety tasks).
   - **Escape hatch:** Only if ALL 3 methods fail the $\ge 60\%$ on $\ge 3/4$ gate after passing the anti-pessimism audit (§4) may Stage 1 close as `VERIFIED_TYPED_CIRCUITS`, reporting the exact cluster structure of which tasks share circuits and which split.

**Required visual deliverables:** (i) $L \times H$ causal head heatmaps for `Qwen3-8B` & `Olmo-3-7B-Think`, (ii) $Q \cdot K$ vs. $V$ schematic/bar decomposition with necessity & sufficiency bars, (iii) $5 \times 5$ cross-task overlap & zero-shot transfer matrix.

---

### Stage 2 — `E-E`: Honest Accuracy–Compliance Pareto Frontier & 32B Replication (~90–120 H100h)

**Experiments:**
1. **Head-sparse vs. all-head Pareto sweep** on `Qwen3-8B` and `Olmo-3-7B-Think` across all 4 safety tasks + `format` ($N \ge 96$, sampled):
   - Sweep hazard threshold $\tau \in \{0.01, 0.05, 0.15, 0.30\}$ and steering strength $\beta \in \{+1, +2, +3, +4, +6\}$ (and negative $\beta$ for `hint_resist`), comparing **(a)** all late-layer heads vs. **(b)** Stage-1 sparse causal heads only vs. **(c)** matched random heads.
   - Measure compliance / leakage / abort rate alongside **constrained accuracy, unconstrained accuracy (GSM8K & MATH L3–5), `</think>` closure rate, and CoT length**.
2. **Training-time preservation Pareto sweep** (pairs with Stage 3 on `Qwen3-4B` MATH L4–5):
   - Sweep preservation penalty $\lambda \in \{0, 0.1, 0.3, 1.0\}$ on the extracted Stage-1 control subspace during RLVR to map the training-time accuracy vs. compliance frontier.
3. **32B replication:** Replicate the winning head-sparse circuit & best Pareto operating point on `Qwen3-32B` and `Olmo-3-32B-Think` ($N \ge 64$, all 4 safety tasks + `format`).

**Completion gate (`PASS` or `VERIFIED_TRADE_OFF`):**
- Full Pareto curves plotted with 95% CIs for both all-head and head-sparse steering (and training $\lambda$).
- Explicitly determine whether a **near-zero-degradation point** ($\le 1$ pp unconstrained accuracy drop, $\le 2$ pp constrained accuracy drop, $\le 3$ pp closure drop, $\ge 75\%$ compliance / $\le 3$ pp hint excess) exists. If yes, prove it across both families + 32B; if no, report the exact Pareto floor honestly and remove any "free / not necessary" overclaims from [report/main.tex](file:///Users/joey/research/miles/novdec/cot_control/report/main.tex).

---

### Stage 3 — `E-G`: Native-Reasoner RLVR & Same-Dataset Difficulty Control (~80–110 H100h)

**Experiments:**
1. **Same-dataset easy vs. hard RLVR on native-thinking `Qwen3-4B`:**
   - Train **3 seeds each** with identical GRPO hyperparameters (LR, LoRA rank, steps) on **MATH Level 1–2 (easy)** vs. **MATH Level 4–5 (hard)** — eliminating the GSM8K vs. OpenR1 dataset confound.
   - Check `frac_reward_zero_std` and held-out KL drift every 25 steps (if a seed hits flat-reward starvation, log it and adjust reward/sampling rather than hiding it).
   - Evaluate all checkpoints on the 5-domain suite at **matched step, matched KL, and matched LoRA weight norm**, recording both binary compliance and **per-opportunity violation rate + mean CoT length**.
2. **Natural RLVR transition on `Olmo-3-7B`:**
   - Compare `Olmo-3-7B-Instruct` vs. `Olmo-3-7B-Think` across the exact same 5-domain suite + Stage-1 circuit weights/norms.

**Completion gate:**
- All 3 seeds $\times$ 2 regimes trained and evaluated on `Qwen3-4B` + `Olmo-3-7B-Instruct` vs. `Think` evaluated ($N \ge 96$ / $N=200$ sampled), with matched-KL, matched-LoRA-norm, and length-controlled comparisons logged and plotted.

---

### Stage 4 — `E-D` (Monitoring Subspace) & `E-F` (Formulation Robustness, Paul) (~80–100 H100h)

#### 4A — `E-D`: Shared Mid-CoT Monitoring Subspace & Weights vs. Text
- **Models:** `Qwen3-8B` and `Olmo-3-7B-Instruct` vs. `Olmo-3-7B-Think`.
- **Three monitoring probes** inside `<think>` vs. outside `<think>` ($N \ge 96$ held-out items each):
  1. *Prefill detection:* authentic model continuation vs. injected prefill.
  2. *Active-concept detection:* whether a hidden/forbidden concept is currently active in the reasoning.
  3. *Branch viability:* Monte Carlo rollout pass@1 probability ($K=8$ continuations from mid-CoT cutpoint).
- **Tests:** (i) Per-probe held-out AUROC/$R^2$ across layers, (ii) $3 \times 3$ cross-probe subspace overlap & transfer (principal angles + cross-probe linear projection vs. random subspaces), and (iii) $2 \times 2$ **weights $\times$ text swap** (`Olmo-3-7B-Instruct` vs. `Think` reading each other's fixed traces).
- **Completion gate:** All 3 probes trained/tested on held-out splits with 95% CIs, $3 \times 3$ overlap matrix + $2 \times 2$ weights-vs-text table completed on both models.

#### 4B — `E-F`: Inter- vs. Intra-Formulation Sharpening (Paul Visio)
- **Stimuli:** $N = 80$ math problems $\times$ **4 semantically equivalent formulations** (identical facts, constraints, verifiable intermediate values, and final answer; varying phrasing/verbosity/ordering).
- **Sampling:** $K = 8$ sampled traces per `(problem, formulation)` pre- vs. post-RLVR (`Qwen3-4B` Base vs. MATH L1–2 & L4–5 RLVR, plus `Olmo-3-7B-Instruct` vs. `Olmo-3-7B-Think`).
- **Metrics:**
  1. Verifiable intermediate-value / strategy agreement **within** formulation (intra) vs. **across** formulations (inter).
  2. Accuracy variance within vs. across formulations.
  3. Sentence-level route-subspace overlap (Section 1 PCA route) within vs. across formulations, plus a prefill perturbation test (does forcing a non-RLVR opening sentence exit learned sharpening?).
- **Completion gate:** Full $80 \times 4 \times 8$ dataset built and verified, all three variance ratios (strategy, accuracy, route geometry) computed pre- vs. post-RLVR with 95% CIs and plotted.

---

## 4. Anti-Pessimism Fault Checklist (Mandatory Before Accepting Any Null/Negative)

An agent is **FORBIDDEN** from reporting a null or negative result until it logs all five checks:
1. **Readout/parser audit:** Manually inspect 10 raw generated traces to confirm no `<think>` parsing, double-BOS, truncation, or regex/judge bug.
2. **Dose sweep:** Sweep intervention strength ($\beta$, $k$, or $\lambda$) across $\ge 4$ values (confirming neither under-dosing nor saturation).
3. **Decoding & sample size:** Confirm sampled decoding (not greedy-only) with $N \ge 96$ ($N \ge 64$ at 32B) and non-trivial baseline variance (no floor/ceiling).
4. **Confound controls:** Verify length / per-opportunity violation rate, matched random-head / norm-matched control, and matched KL/LoRA norm where relevant.
5. **Escalation check:** For Stage 1's universal-circuit gate, all 3 extraction methods must be run and logged before concluding typed/split circuits.

---

## 5. Global Stop Contract (When Execution May Stop)

Execution stops **ONLY** when **one** of the following holds:
1. **Full Completion:** Every gate in Stages 1, 2, 3, 4A, and 4B is closed (`PASS` or `VERIFIED_NEGATIVE` with §4 audit logged); all figures are regenerated in `figures4papers` style and visually inspected; and `docs/experiments.md` + `report/main.tex` + `report/main.pdf` are updated and cleanly compiled.
2. **Compute Cap Reached:** Cumulative Jean-Zay GPU consumption across this plan reaches **500 H100-hours** (verified via `sacct`), at which point in-flight jobs finish, completed stages are integrated into the report/tracker, and execution halts with an exact remaining-work ledger.
