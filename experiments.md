Latent jump budgets in CoT — early experiment menu
Nov 26, 2026 · @Nill Baggers
Hypothesis
Whether a reasoning step can be compressed away depends on the base model's own representational routes, not on absolute task complexity. If divergence is measured in each model's own geometry, the failure threshold may be a constant across models.
Three nested claims, each falsifiable on its own:

1. H1, routes exist. Reasoning trajectories in the residual stream concentrate on a low-dimensional set of habitual paths, and these paths are reused across problems.
2. H2, base-relative cost. A latent jump (a step done inside one forward pass, or several sentences skipped) succeeds when its target is reachable along those routes. Its cost is its divergence from them, not its raw serial depth.
3. H3, invariant budget. Measured in normalized units, the divergence at which jumps start failing is roughly the same across model sizes and families. Raw complexity, by contrast, should give thresholds that shift with scale.
    Candidate normalized metrics, to be compared rather than chosen in advance:
    • Off-route energy: the fraction of a step's residual update that lies outside the top-k principal subspace of the model's typical step updates.
    • Curvature against the mean path: angular deviation of a step from the model's average local direction of travel.
    • Base-model surprisal per jump: bits of the compressed step under the base model, i.e. how unexpected the jump is to the model before RL.
    • Spectral profile: where a step's update energy falls in the eigenspectrum of the update covariance, high-variance directions versus the tail.
    • Jump diversity: spread of the update directions a model uses at a given step type.
    What would kill it: thresholds that still move with scale after normalization (kills H3), or a raw-depth measure that predicts failure better than every base-relative metric (kills H2).
    What the literature already shows
    No reviewed work measures how far a single latent jump can go as a function of a base-relative geometric quantity, or tests whether that limit is invariant across scale. Each piece exists separately: base-relativity of reasoning, trajectory geometry, model-relative information measures, and near-constant depth ceilings.
    Work
    Status
    What it shows
    What it means here
    Herrmann, Csordás, Schmidhuber, PHi loss
    ICML 2025
    Unpredictability of the next hidden state from previous ones tracks problem complexity and the correctness of self-generated reasoning chains.
    Closest existing version of "divergence from the usual route". It is already model-relative. Baseline metric for every experiment.
    Balesni, Korbak, Evans, two-hop latent reasoning
    Preprint, Apollo / UK AISI
    Latent two-hop fails when facts were learned in separate documents, succeeds when they co-occur in training or in the prompt.
    Strongest evidence for base-relativity: same logical depth, opposite outcome, depending on whether a route exists.
    Yue et al. and Karan & Du
    2025 (ICML workshop, widely replicated); ICLR 2026 oral
    RL reasoning paths already sit in the base model's sampling distribution. Sampling the base model's sharpened distribution matches GRPO.
    Reasoning runs on base-model routes; RL mostly selects among them. Supports H2.
    Zhu et al., The Path Not Taken
    NeurIPS 2026
    RLVR updates weights off the principal directions with minimal spectral drift; SFT rotates the principal subspace.
    Predicts RL-based compression keeps the route geometry and SFT-based compression bends it. Testable in E6.
    Hosseini & Fedorenko, trajectory straightening
    NeurIPS 2023
    Curvature of sentence trajectories drops through early-to-middle layers. Better models straighten more. Model-generated text is straighter than human text.
    Routes have a measurable curvature baseline per model. A model's own text is "on-route"; another model's text is not.
    Zhou et al., Geometry of Reasoning
    ICLR 2026
    Reasoning appears as smooth flows; logical statements act as local controllers of velocity, invariant to the semantic carrier.
    Velocity and curvature are reasonable coordinates for a jump. Carrier swaps give a free manipulation.
    Cheng et al., ID abstraction phase
    ICLR 2025
    An intrinsic-dimension peak in middle layers, consistent across models; representations at the peak predict each other across LMs.
    Tells you which layers to measure in, and where cross-model normalization is most likely to work.
    Huh et al., Platonic Representation Hypothesis; Jha et al., vec2vec
    ICML 2024 oral; NeurIPS 2025
    Representations converge across models; embeddings translate between models without paired data.
    Makes H3 plausible: if routes live in a shared space, a shared budget is not absurd. Shown for static states only, not dynamics.
    Lee, Che, Peng, token complexity
    ICML 2025 workshop
    Each question has a sharp minimal token count; all compression prompts lie on one accuracy–length curve.
    A sharp threshold exists per question, but is measured in tokens and per model. H3 asks if it becomes constant in latent units.
    Xu, Jettkant, Ruis, Depth Ceiling vs Hanna & Ameisen
    Preprints, 2026
    Latent planning depth learned from outcome reward tops out around 5–7 steps and barely moves from small transformers to GPT-4o. Hanna & Ameisen find latent planning grows with scale on simple tasks.
    A near scale-invariant limit, but in raw depth. The open question is whether the two results reconcile once depth is expressed in base-relative units.
    Chen et al., Deep-Thinking Ratio
    ICML 2026
    Tokens whose prediction settles only in late layers correlate with accuracy (average r = 0.828).
    A per-token depth signal. A competitor metric to beat in E2.
    Deng et al., stepwise internalization; Coconut; GLR
    2024; ICLR 2025; NeurIPS 2026
    Ways to force jumps: removing CoT tokens gradually, feeding hidden states back, learned latent displacement steps. GLR drifts when latent rollouts get long.
    Training-side tools for E6 and E8.
    REMA
    Preprint, unreviewed
    Wrong-answer representations sit off a low-dimensional manifold of correct ones (kNN distance).
    Static version of "off-route". Useful as a baseline, weak as evidence.
    Treat as hints only: a cluster of unreviewed 2026 trajectory papers (semantic-step forecasting, hidden error-awareness probes, "reasoning models move differently"). They point the same way but are unreplicated.
    How this refines the hypothesis
4. The budget may be informational rather than geometric. PHi already measures novel latent information per step relative to the model's own predictions. H3 becomes: a jump fails when the unpredicted information it needs within one pass exceeds a model-invariant budget. Geometric metrics stay as candidates, but PHi is the baseline to beat.
5. Base-relativity is already established for retrieval jumps (two-hop). The open part is composition and planning jumps, and whether one budget covers all step types.
6. A free manipulation exists. Text a model generates itself is "on-route"; text from another model or a human is not. Skipping inside foreign versus self-generated traces separates base-relativity from raw difficulty, with no training.
7. Compression method should matter. By Zhu et al., RL-based compression should stay on routes and SFT-based internalization should bend them, giving different failure profiles at equal length.
    Experiment menu
    Eleven experiments across five families: mapping routes, testing base-relativity, testing invariance, causal interventions, and extensions. Unless noted, the default testbed is the Qwen3 family (0.6B to 14B, base and thinking variants) on MATH and GSM8K. States are read at sentence boundaries in the middle layers, where the intrinsic-dimension peak sits. Costs are rough.
    A. Map the routes
    E1. Route atlas of step updates (H1).
    • Setup: collect a few thousand CoTs. Take residual states at each sentence boundary and form the update between consecutive boundaries. Measure the intrinsic dimension and PCA spectrum of the updates, how well subspaces transfer across problems, and clustering by step type (planning, computation, backtracking, verification).
    • Prediction: updates live in a few low-dimensional, step-type-specific subspaces that are reused across problems. Their dimension should sit far below the dimension of the states themselves.
    • Versus prior work: Hosseini & Fedorenko measured curvature of word-level states in ordinary text. Zhou et al. used controlled logic templates, and REMA looked at static states. This is update space, natural CoT, broken down by step type and scale.
    • Cost: forward passes only, a few GPU-hours.
    E2. Toy world with known routes.
    • Setup: train small transformers on synthetic graph walks or modular arithmetic where the training paths are known and their frequency is controlled. Probe which multi-step jumps can be done within one pass, as a function of path frequency and distance from trained paths. Vary width and depth.
    • Prediction: whether a jump is feasible depends on route familiarity, not only on path length. If H3 holds, the threshold, expressed in an off-route measure, stays fixed as width and depth change.
    • Versus prior work: the Depth Ceiling paper uses star graphs but varies only depth and branching. It does not manipulate route familiarity.
    • Cost: very small. Gives ground truth for the metrics before touching LLMs.
    B. Test base-relativity
    E3. Skip-feasibility versus candidate metrics (H2, core).
    • Setup: in each trace, delete the k sentences between two points, resample the continuation N times, and score success as reaching the same next anchor or the same answer. For each deleted span, compute on the full trace: off-route energy of the cumulative update, curvature against the mean path, a PHi-style unpredictability score, base-model surprisal of the span, Deep-Thinking Ratio, and raw token count. Fit a logistic model of skip failure.
    • Prediction: the base-relative metrics (off-route, PHi, surprisal) predict failure clearly better than raw length or depth.
    • Versus prior work: token complexity is measured per question and behaviorally. Thought Anchors measures resampling importance, not whether a span can be skipped. This adds the geometry.
    • Cost: inference-heavy but parallel, roughly tens of H100-hours for 0.6B–8B.
    E4. Familiarity manipulation at fixed logical difficulty.
    • Setup: pair problems that have identical logical structure but different familiarity to the base model: base 10 versus base 7 arithmetic, real versus renamed entities, facts that co-occur versus facts split apart (two-hop design), natural versus swapped semantic carriers (Zhou design). Measure the largest skippable jump in each condition.
    • Prediction: raw difficulty is matched, yet the feasible jump shrinks in the unfamiliar condition, and the off-route metric accounts for the gap.
    • Versus prior work: Balesni et al. showed this for retrieval with two hops. This extends it to computation and planning jumps and adds a geometric explanation.
    • Cost: small. The cleanest single test of "relative, not absolute, complexity".
    E5. Self-generated versus foreign traces.
    • Setup: run the skip test from E3 on (a) the model's own CoT, (b) another model's CoT for the same problem, (c) human-written solutions, all matched in length and correctness.
    • Prediction: the same span is more skippable in self-generated traces, and the foreign traces show higher off-route energy. Following Hosseini & Fedorenko, a model's own text is straighter for it.
    • Versus prior work: this exact test does not appear in the literature I found.
    • Cost: small, reuses the E3 pipeline.
    C. Test invariance
    E6. Threshold collapse across scale and family (H3).
    • Setup: repeat E3 on Qwen3 0.6B, 1.7B, 4B, 8B and 14B, plus one other family (Llama or Gemma). Normalize each metric against the model's own route statistics (for example, the z-score of off-route energy). Find the 50%-failure threshold per model, in raw and in normalized units.
    • Prediction: raw thresholds grow with scale, while normalized thresholds land on roughly one value. If they do not, H3 is dead.
    • Versus prior work: the Depth Ceiling paper reports a nearly scale-flat ceiling in raw planning steps. Hanna & Ameisen report growth with scale. A normalized metric could reconcile them.
    • Cost: about 2–3× E3.
    E7. Shared route space across models.
    • Setup: align the update subspaces of two models (Procrustes or CKA on states from the same traces, or a vec2vec-style unpaired map). Check that the step-type subspaces line up, and whether thresholds computed in the shared coordinates agree.
    • Prediction: step-type subspaces align well in middle layers. Shared coordinates bring the thresholds closer together than per-model normalization does.
    • Versus prior work: the Platonic Representation Hypothesis and vec2vec cover static representations. This tests whether the dynamics converge too.
    • Cost: small, analysis only.
    D. Causal and training interventions
    E8. Waypoint injection: rescuing failed jumps.
    • Setup: take skips that fail in E3. At the jump, add the missing on-route update as an activation patch, or project the state back onto the route subspace. Do not restore any text.
    • Prediction: a large share of failed skips recover. If routes are causal and not just correlated, the rescue rate tracks how much off-route energy the patch removes.
    • Versus prior work: Coconut and GLR learn latent steps. This tests directly whether supplying the route component is enough, with no training.
    • Cost: moderate.
    E9. Compression method reshapes the routes.
    • Setup: compress Qwen3-1.7B to the same length budget three ways: an RL length penalty, Deng-style stepwise internalization (SFT), and GLR-style latent steps. Compare route atlases (E1) before and after, and where each fails.
    • Prediction: following Zhu et al., RL compression keeps the route subspaces and fails once jumps exceed the budget. SFT internalization rotates the subspaces, building new routes, and degrades differently. Also re-measure monitorability as in Little (2026).
    • Versus prior work: each method has been studied alone. None has been compared in representation space at a matched budget.
    • Cost: the most expensive here; training at 1.7B, probably tens of H100-hours per arm.
    E10. Spectral signature of failing jumps.
    • Setup: eigendecompose the covariance of step updates. For each jump, measure how its energy splits between the leading eigendirections and the tail. Compare successful and failed skips, and correct and incorrect natural traces.
    • Prediction: failures put more energy in the tail. The tail share at failure is similar across scales once normalized by the spectrum's own decay.
    • Versus prior work: REMA uses kNN distance to a manifold, DTR uses layer-wise convergence, and Zhu et al. study weights. Nobody has looked at the spectrum of the updates themselves.
    • Cost: negligible once E1 and E3 data exist.
    E. Extension
    E11. Re-anchoring in agentic trajectories.
    • Setup: run open models on multi-step tool tasks. Track off-route energy and PHi as a function of tokens since the last tool observation. Also compare harnesses that keep versus drop earlier reasoning blocks.
    • Prediction: a sawtooth, with drift rising between observations and dropping after each tool result. Agents that lose their earlier reasoning re-anchor harder on observations.
    • Versus prior work: I found no reviewed work measuring latent drift against observation timing. Treat it as open.
    • Cost: moderate. Agent rollouts are the expensive part.
    Recommended starting trajectory
    Start with E2, E1 and E4: they are cheap, and each can kill a hypothesis early. Then E3 and E6 make the first paper. E3 + E4 + E6 together give the headline "latent jump feasibility is base-relative, with a roughly constant normalized budget". E3 + E4 still stand as a paper if E6 comes back negative.
8. Phase 1: ground truth and routes. Run E2 (toy world) and E1 (route atlas) in parallel, then E4 (familiarity).
    ◦ Gate 1: update subspaces are low-dimensional, specific to step type, and transfer to held-out problems. If not, drop geometric routes, keep PHi as the only metric, and continue.
9. Phase 2: does base-relativity predict failure? Run E3 (skip-feasibility), with E5 (foreign traces) and E10 (spectral) as near-free add-ons.
    ◦ Gate 2: a base-relative metric beats raw length and DTR at predicting skip failure by a pre-registered margin (for example, AUROC up by 0.05 or more). If not, H2 is dead; pivot to behavioral token-complexity work.
10. Phase 3: invariance. Run E6 across Qwen3 0.6B–14B plus one other family; add E7 if E6 looks promising.
    ◦ Gate 3: across scales, normalized thresholds spread much less than raw thresholds. This is the result worth chasing.
11. Phase 4: mechanism. E8 (waypoint rescue) for causality, E9 (compression arms) to link back to monitorability, E11 (agentic) as the follow-on project.
    Two safeguards against fooling yourself:
    • Fix metric definitions before E3. Five metrics times several layers is a garden of forking paths. Fix layer, normalization and success criterion in writing first.
    • Hold out a model. Fit thresholds on 0.6B–8B and confirm on 14B and on the second family without re-tuning.
    Open question to settle early: which success criterion counts for a skip. "Same final answer" is lenient. "Reaches the same next anchor state" is closer to the hypothesis but needs a state-matching threshold.
    Sources
    Core:
    • Herrmann, Csordás, Schmidhuber — Measuring In-Context Computation Complexity via Hidden State Prediction (ICML 2025); follow-up: Multiple Token Divergence
    • Balesni, Korbak, Evans — Lessons from Studying Two-Hop Latent Reasoning
    • Yue et al. — Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?
    • Karan & Du — Reasoning with Sampling (ICLR 2026)
    • Zhu et al. — The Path Not Taken: RLVR Learns Off the Principals (NeurIPS 2026)
    • Hosseini & Fedorenko — LLMs implicitly learn to straighten neural sentence trajectories (NeurIPS 2023)
    • Zhou et al. — The Geometry of Reasoning: Flowing Logics in Representation Space (ICLR 2026)
    • Cheng et al. — Emergence of a High-Dimensional Abstraction Phase (ICLR 2025)
    • Huh et al. — The Platonic Representation Hypothesis (ICML 2024)
    • Jha et al. — Harnessing the Universal Geometry of Embeddings (NeurIPS 2025)
    • Lee, Che, Peng — Token Complexity
    • Xu, Jettkant, Ruis — The Depth Ceiling
    • Hanna & Ameisen — Latent Planning Emerges with Scale
    • Chen et al. — Think Deep, Not Just Long (ICML 2026)
    • Deng, Choi, Shieber — Stepwise Internalization
    • Hao et al. — Coconut (ICLR 2025)
    • Kumar et al. — GLR (NeurIPS 2026)
    • Bogdan, Macar, Nanda, Conmy — Thought Anchors
    • Little — Length Penalties Make Chain-of-Thought Less Monitorable
    • Li et al. — REMA (preprint)
    Hints only, unreviewed:
    • Semantic Step Prediction
    • Hidden Error Awareness in CoT
    • Reasoning Models Don't Just Think Longer, They Move Differently
