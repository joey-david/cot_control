# Represented, Not Obeyed: Context-Sensitive Chain-of-Thought Control Under Reasoning Post-Training and RLVR

Starting from the observation that reasoning and RLVR models often obey rules inside their chain of thought poorly, this repository investigates **how a model converts a rule into a context-appropriate continuation choice, what transfers to unfamiliar rules, where reasoning post-training weakens that circuit, and how to restore high controllability alongside high accuracy cheaply**.

## Repository Structure & Intuition

The codebase is organized by the four questions of the paper, rather than chronological drafts:

- [`core/`](core/): Shared foundation — model registry, clean-BOS & think-span extraction, exact Bernoulli + conditional KL decomposition metrics ([`kl_metrics.py`](core/kl_metrics.py)), Slurm H100 runners ([`core/sbatch/`](core/sbatch/)), and CPU unit tests ([`core/test_core.py`](core/test_core.py)).
- [`sections/01_localization_and_repair/`](sections/01_localization_and_repair/): **Where Control Lives & Paired Comparison Repair.** Equal-length RoPE KV splicing, residual replacement vs saturation traps, matched-suppression gradient controls on identical events, and exact binary-plus-conditional KL splits across Llama-3.1-8B and Qwen3-8B.
- [`sections/02_context_selection_and_transfer/`](sections/02_context_selection_and_transfer/): **Context-Appropriate Selection, Cross-Context Transplant & Rule Transfer.** Decisive polysemous substitution assay (forbidding `"bank"` in financial vs river contexts -> `"lender"` vs `"shore"`), head/MLP localization, cross-context component transplants distinguishing replacement-specific signals from downstream context interpretation, and transfer to unfamiliar rules, free generation, and Qwen3-8B.
- [`sections/03_posttraining_and_rlvr_erosion/`](sections/03_posttraining_and_rlvr_erosion/): **How Post-Training & RLVR Erode Causal Authority.** Controlled GRPO runs on hard low-reward OpenR1-Math vs solvable GSM8K, `Writer × Reader` layer swaps across controlled Llama checkpoints and the 32B trio (`Qwen2.5-32B-Inst -> R1 -> QwQ`), separating signal shrinkage from downstream readout insensitivity.
- [`sections/04_cheap_control_restoration/`](sections/04_cheap_control_restoration/): **Leveraging the Mechanism for Cheap Control Restoration.** Targeted late-layer causal/lightweight interventions to retain high CoT controllability on high-performing RLVR models without full re-RL or SFT.
- [`figures/`](figures/): Active publication figures ([`fig1_sec01_repaired.png`](figures/fig1_sec01_repaired.png), [`fig2_sec02_two_stage.png`](figures/fig2_sec02_two_stage.png), [`fig3_sec03_rlvr_wr.png`](figures/fig3_sec03_rlvr_wr.png), [`fig4_sec04_restoration.png`](figures/fig4_sec04_restoration.png)) + [`make_paper_figures.py`](figures/make_paper_figures.py).
- [`results/`](results/): Verified active JSON summaries synced from Jean-Zay.
- [`docs/`](docs/): [`paper_plan_and_abstract.md`](docs/paper_plan_and_abstract.md), [`experiments.md`](docs/experiments.md), and [`section3_jean_zay_plan.md`](docs/section3_jean_zay_plan.md).
- [`video/`](video/): Compiled working manuscript and 15-minute narrated walkthrough ([`walkthrough.mp4`](video/walkthrough/out/walkthrough.mp4)).
- [`archive/`](archive/): Earlier 16D shared-route pilots (`pilots_16d/`), legacy Wave-1 `exp1..exp8` scripts/results (`wave1_sec3/`), and legacy figures (`figures_legacy/`).
