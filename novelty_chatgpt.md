# **Novelty assessment — December 3, 2026**

There is a potentially strong paper here, but **the broad conceptual conclusions are less novel than the specific mechanistic findings.** Several papers published between April and November 2026 independently establish that CoT controllability remains latent in reasoning models, that its apparent disappearance is partly conditional, and that reinforcement learning can actually increase controllability.

The most promising contribution is the decomposition of controllability loss into **attenuated instruction representation and reduced downstream causal sensitivity**, coupled with an investigation of the training conditions under which this degradation occurs.

| Finding                                                          | Estimated novelty | Assessment                                                |
| ---------------------------------------------------------------- | ----------------- | --------------------------------------------------------- |
| Instructions induce context-dependent steering patterns          | 5/10              | Substantial precedent in activation steering              |
| Late-layer mediation of CoT control                              | 7/10              | Specific mechanistic contribution                         |
| Reasoning models retain latent controllability                   | 3/10              | Already demonstrated behaviorally                         |
| Separating signal attenuation from downstream insensitivity      | 8.5/10            | Potentially the strongest original finding                |
| RLVR does not inherently reduce CoT control                      | 3/10              | Explicitly established in recent frontier-model research  |
| Relative training difficulty determines whether control degrades | 8/10              | Promising, but causality remains unestablished            |
| Sparse task rewards cause destructive interference with control  | 7.5/10            | Specific hypothesis with considerable adjacent literature |

These scores reflect apparent originality relative to published work, not the strength of the current experimental evidence.

## **1. The papers that pose the greatest novelty threat**

### **A. OpenAI — [What affects chain-of-thought monitorability across the model lifecycle?](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/?utm_source=chatgpt.com)**

November 10, 2026.

**The biggest threat to your third contribution.** Published barely three weeks ago.

OpenAI finds substantial increases in CoT controllability during RL on Astra-class models, even with no process supervision beyond length constraints and final-answer grading. They also establish that controllability can be transmitted through distillation.

Interestingly, they explicitly revisit the earlier Yueh-Han et al. results, noting that RL decreased controllability for a 7B model but slightly increased it for a 32B model.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openai.com&sz=32)

OpenAI+1

**What remains novel:** OpenAI establishes that RL can increase controllability but does not identify relative training difficulty, reward availability or optimization instability as explanatory variables.

Your result could provide an explanation for the discrepancy between small-model and frontier-model training outcomes. That is considerably more interesting than another counterexample to the original trend.

### **B. Van Deventer, Troitskii & Ruis — [The First Few Tokens Matter: Understanding Chain-of-Thought Controllability](https://arxiv.org/abs/2610.40939?utm_source=chatgpt.com)**

October 29, 2026 — Harvard, MIT, Cambridge Boston Alignment Initiative.

This is probably your closest academic competitor overall.

They establish that:

- Low CoT controllability is frequently an initiation problem.
- Control instructions increase the probability of compliant tokens even when the model visibly fails to comply.
- Reasoning models exhibit extremely concentrated opening-token distributions.
- Control over formatting and control over information suppression behave like distinct capabilities.

Their experiments recover 34–41 percentage points of compliance through interventions targeting the opening distribution.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv+1

**Overlap:** The finding that instructions remain operational despite apparent behavioral noncompliance substantially anticipates your latent-control result.

**Distinction:** Their explanation is primarily at the token-distribution level. Yours attempts to identify the internal computational mechanism producing the weak instruction effect and distinguish changes in instruction encoding from changes in its downstream use.

There is also a potential tension between your explanations: their bottleneck involves locally low entropy, whereas your detrimental RLVR run increases overall entropy. These measurements concern different distributions and positions, so they are not necessarily contradictory.

### **C. Redwood Research — [Mechanistic CoT controllability steering experiments](https://www.lesswrong.com/posts/QL6Si6QA6PAYYCjJ9/abhayesian-s-shortform?utm_source=chatgpt.com)**

August 2026, approximately — informal research write-up.

This is an important piece of grey literature that a conventional arXiv search would easily miss.

Their automated research project investigates the internal mechanisms of CoT controllability in GPT-OSS-20B. They find that a trained steering direction improves compliance from 1.6% to 14.3%, approximately matching LoRA fine-tuning.

Crucially, they also perform activation patching and attribute over 70% of the improvement to attention patterns in six late layers, identifying increased attention to formatting instructions as a contributing mechanism.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.lesswrong.com&sz=32)

LessWrong

**Overlap:** Late-layer causal mediation, activation-level control, and failure to adequately attend to instructions rather than absence of the capability.

This makes your late-layer localization less novel than the initial assessment suggests.

**Distinction:** Their work investigates how an intervention changes controllability in an already-trained reasoning model. Yours investigates how the underlying mechanism differs between instruct and reasoning checkpoints, and how training changes its causal effectiveness.

The distinction is substantial, but this work absolutely needs to be cited.

### **D. Dolev, Schwartz & Goldberg — [Reasoning Models Can Control Their Chains of Thought When They Tell Themselves To](https://arxiv.org/abs/2610.23257?utm_source=chatgpt.com)**

October 16, 2026 — Bar-Ilan University and Ai2.

They find that placing an instruction within the reasoning trace rather than solely in the user prompt substantially increases controllability. Their results suggest that reasoning models have retained control capabilities that are poorly elicited by standard evaluations.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv+1

**Overlap:** Your qualitative conclusion that reasoning models retain the wiring but fail to use it effectively.

**Distinction:** They establish the behavioral phenomenon, not its activation-level decomposition or training origin.

### **E. Cheng et al. — [Mechanistically Interpreting the Role of Sample Difficulty in RLVR for LLMs](https://arxiv.org/abs/2605.28388?utm_source=chatgpt.com)**

May 27, 2026.

**The closest precedent for your proposed training explanation.**

They find a non-monotonic relationship between training difficulty and RLVR effectiveness. Excessively difficult problems produce poor learning signals, degenerate reasoning behavior and degradation of pre-existing capabilities. They also investigate representation changes using temporal sparse autoencoders.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv

They essentially establish the broader phenomenon underlying your OpenR1/GSM8K comparison.

**What they do not establish:** That CoT controllability is specifically vulnerable to this regime, or that its degradation involves reduced sensitivity to instruction representations.

### **F. Prasanth et al. — [Diagnosing and Stabilizing RLVR Training through Entropy Dynamics](https://arxiv.org/abs/2611.36306?utm_source=chatgpt.com)**

November 26, 2026 — published one week ago.

They establish across models and datasets that RLVR training collapse is associated with sharp increases in entropy. They connect this to policy-gradient dynamics and demonstrate that regulating entropy growth improves training stability.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv

This directly overlaps with your interpretation of the entropy increase from 1.48 to 2.44.

Your finding is potentially a new _consequence_ of this unstable optimization regime, rather than a discovery of the regime itself.

### **G. Laubrock — [Represented but misread: Post-training changes how language models read out what they represent](https://arxiv.org/abs/2611.26584?utm_source=chatgpt.com)**

November 2026.

This paper investigates whether post-training changes the information encoded within a model or how that information is subsequently used. Across several model families, probing and causal interventions indicate that substantial behavioral changes can arise through changed readout mechanisms despite preserved representations.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv+1

Similarly, Zhou's [Instruction Tuning Changes How Upstream State Conditions Late Readout: A Cross-Patching Diagnostic](https://arxiv.org/abs/2605.07284?utm_source=chatgpt.com) uses cross-checkpoint activation patching to separate upstream representation changes from downstream computation changes.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)

arXiv

These are important methodological precedents. Neither appears to establish your specific result about reasoning-trace controllability.

## **2. Other literature you need to position against**

| Paper                                                                                                                                                         | Relevance to your findings                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| [ReasonIF](https://arxiv.org/abs/2510.15211?utm_source=chatgpt.com) — Kwon et al., 2025                                                                       | Establishes poor instruction following within reasoning traces.                                                                      |
| [Reasoning Models Struggle to Control their Chains of Thought](https://arxiv.org/abs/2603.05706?utm_source=chatgpt.com) — Yueh-Han et al., 2026               | Establishes the original RLVR, difficulty, model size and reasoning length trends.                                                   |
| [Fine-tuning experiments on CoT controllability](https://metr.org/blog/2026-04-01-fine-tuning-cot-controllability/?utm_source=chatgpt.com) — METR, April 2026 | Demonstrates that latent controllability can be elicited with very little training.                                                  |
| [Improving Instruction-Following in Language Models through Activation Steering](https://arxiv.org/abs/2410.12877?utm_source=chatgpt.com) — ICLR 2025         | Establishes instruction-specific activation vectors for lexical and formatting constraints.                                          |
| [Patches of Nonlinearity: Instruction Vectors in Large Language Models](https://arxiv.org/abs/2602.07930?utm_source=chatgpt.com) — ACL 2026                   | Establishes nonlinear causal interactions between instruction representations.                                                       |
| [How LLMs Follow Instructions: Skillful Coordination, Not a Universal Mechanism](https://arxiv.org/abs/2604.06015?utm_source=chatgpt.com) — 2026              | Challenges the existence of a universal instruction-following mechanism.                                                             |
| [Contextual Linear Activation Steering of Language Models](https://arxiv.org/abs/2604.24693?utm_source=chatgpt.com) — 2026                                    | Establishes the importance of context-dependent steering strength.                                                                   |
| [On the Primacy Bias in RLVR Training](https://arxiv.org/abs/2611.04061?utm_source=chatgpt.com) — November 2026                                               | Connects prolonged hard-problem training to forgetting previously acquired capabilities.                                             |
| [Monitorability as a Free Gift](https://proceedings.mlr.press/v306/xiong26b.html?utm_source=chatgpt.com) — ICML 2026                                          | Connects RLVR-induced changes in monitorability to entropy reduction and prompt attention.                                           |
| [Chain-of-Thought Controllability Can Reduce Chain-of-Thought Monitorability](https://arxiv.org/abs/2611.21799?utm_source=chatgpt.com) — November 2026        | Establishes the safety relevance of increased controllability, including through training without explicit monitor-evasion examples. |

## **3. What is actually novel in your work?**

### **Contribution 1 — The geometry of CoT control**

**Moderate novelty.**

The existence of instruction vectors, context-dependent steering and distributed instruction-following mechanisms is well established.

Your potentially novel observation is more specific: a lexical constraint is implemented not merely through suppression of the prohibited token, but through a context-conditioned transformation of the next-token distribution.

There is a useful mathematical framing here. Given instruction \\(c\\), context \\(x\\), layer \\(l\\), define:

\\[ v_l(x,c)=h_l(x,c)-h_l(x,\varnothing). \\]

The question is whether this decomposes into an instruction-specific component and a contextual interaction:

\\[ v_l(x,c)=u_l(c)+w_l(x,c). \\]

Your Llama results suggest that the interaction term is functionally important. Your Qwen results suggest it need not be.

However, a full activation patch outperforming a single lexical steering direction is not particularly surprising. The full patch contains considerably more information. The interesting result would be identifying a compact, generalizable structure in the residual interaction.

Your failed linear approximation currently weakens that contribution. It provides evidence of contextual dependence without explaining its geometry.

### **Contribution 2 — Representation versus causal sensitivity**

**High novelty. The strongest existing component of the paper.**

The distinction can be formalized cleanly. Let \\(F\_{\theta,l}\\) denote the downstream computation from layer \\(l\\) to the output logits. Then the local instruction effect is approximately:

\\[ \Delta z \approx \underbrace{J\_{F\_{\theta,l}}(h)}\_{\text{downstream sensitivity}} \underbrace{v_l(x,c)}\_{\text{instruction signal}}. \\]

There are two fundamentally different ways to reduce controllability:

Your findings suggest that reasoning checkpoints exhibit both attenuation mechanisms simultaneously.

The 40% signal reduction is interesting. The 5–6× downstream sensitivity reduction is much more interesting.

This potentially shifts the scientific question from _whether models represent instructions_ to _whether those instructions retain causal authority over ongoing reasoning_.

However, a reviewer will raise several objections:

- DeepSeek-R1-Distill and QwQ are not successive checkpoints of one controlled training run. Distillation, SFT and RL cannot be disentangled through that comparison alone.
- Equal effective dimensionality does not establish preservation of the same representational subspace.
- Cross-model patching may be affected by representation alignment, normalization and downstream distribution mismatch.
- Reduced directional sensitivity may result from local saturation or a broader change in activation geometry, rather than selective loss of instruction sensitivity.

These are solvable objections. In particular, measuring the same decomposition across your controlled Llama RLVR checkpoints would connect the strongest mechanistic result to the strongest training result.

### **Contribution 3 — Difficulty-dependent degradation**

**High potential novelty, insufficient causal identification.**

Your existing experiment gives:

Reported experimental results

OpenR1 training

# **−62%**

CoT controllability

GSM8K training

# **Preserved**

Slight improvement reported

**Policy KL divergence**

OpenR1

0.026

GSM8K

0.056

**Training entropy**

OpenR1

GSM8K

This is a good experiment for rejecting the hypothesis that controllability necessarily decreases with policy KL divergence.

But it does not yet isolate difficulty as the cause. OpenR1 and GSM8K differ simultaneously in task complexity, reasoning length, solution distributions, reward density and potentially reward variance.

There are three particularly important technical caveats:

**KL is not weight drift.** It measures differences between policy distributions, not parameter-space displacement. The distinction matters for claims about destructive parameter interference.

**Low mean reward does not establish noisy gradients.** With group-relative policy optimization, uniformly unsuccessful rollouts can generate no useful advantage signal at all. You need to establish what is actually producing the updates: format-reward differences, rare successful rollouts, entropy regularization or another component.

**Whole-trace violation rates depend on trace length.** Even with unchanged per-token compliance, longer reasoning traces have more opportunities to violate constraints. This is especially important given the October and November literature.

The defensible conclusion today is that controllability degradation is _training-regime dependent_, and that relative problem difficulty and reward availability are candidate explanatory variables.

## **4. The three experiments with the highest marginal value**

| Experiment                                                                                     | What it establishes                                                                        | Priority |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | -------- |
| Train on easy, medium and hard subsets of the **same dataset**, at matched policy KL           | Isolates difficulty much more convincingly than OpenR1 versus GSM8K                        | Critical |
| Track instruction-signal magnitude and downstream sensitivity across controlled RL checkpoints | Connects the mechanistic and training contributions                                        | Critical |
| Compare task-reward and format-reward gradient components against changes in controllability   | Tests whether destructive interference, rather than generic instability, explains the loss | High     |

The second experiment is especially important. Without it, you have two interesting but largely independent findings. With it, you could establish a coherent causal account of how particular training regimes reshape an existing control mechanism.

For all three, use fixed prefixes, length-controlled evaluations, multiple seeds, and separate formatting from semantic suppression tasks. The October literature makes that last distinction particularly important.

## **5. How the paper should be framed**

The original question — _Why do reasoning models lose CoT controllability?_ — has become crowded.

A substantially more original question is:

**Under what training conditions do instruction representations lose their causal influence over reasoning, despite remaining encoded within the model?**

This generalizes beyond CoT formatting. It addresses whether post-training changes behavior by destroying existing capabilities, weakening their representations, or changing the extent to which downstream computation acts upon them.

Potential titles:

- **Represented but Not Obeyed: The Mechanisms of Chain-of-Thought Controllability**
- **When Does Reinforcement Learning Erode Control over Reasoning?**
- **The Causal Authority of Instructions in Reasoning Language Models**

The first is the best fit for your current experimental evidence. The second becomes stronger once difficulty is isolated experimentally.

## **6. Overall verdict**

Conceptual novelty

6/10

Specific mechanistic novelty

8/10

Empirical novelty

7.5/10

Current causal evidence

5/10

Potential with controlled follow-ups

8.5/10

As a hypothetical ICLR or ICML submission, the current work has a credible novelty case but remains vulnerable on experimental identification. With the controlled follow-ups, it could become a strong mechanistic paper with genuine implications for understanding post-training and AI oversight.

The most interesting hypothesis is that **CoT uncontrollability may be a contingent consequence of how reasoning is learned, rather than an intrinsic consequence of becoming better at reasoning.** Recent frontier-model results make this hypothesis particularly timely.

No paper located in this search establishes the exact combination of difficulty-dependent controllability degradation and a mechanistic decomposition into signal attenuation and reduced downstream causal sensitivity. That is the novelty worth protecting.

This assessment is based on the experimental summary provided, published literature and relevant informal research available as of December 3, 2026. It is not a verification of your underlying code, statistical significance or experimental implementation, and several recent preprints were assessed from their abstracts rather than their complete experimental appendices.
