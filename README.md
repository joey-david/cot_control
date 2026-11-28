# Residual-Stream Route Geometry in Chain-of-Thought Compression and Agentic Tool Loops

## Abstract

Chain-of-thought (CoT) reasoning updates in large language models concentrate in a low-dimensional subspace of the residual stream that transfers across math datasets (`0.91–0.95` overlap between GSM8K and MATH-500 across Qwen3 `0.6B–8B`). We use this *update-route geometry* to probe two central questions in post-training and agentic reliability. First, we test *RL's Razor*—the claim that online reinforcement learning (RL) preserves prior capabilities and representations better than supervised fine-tuning (SFT) due to an intrinsic minimum-KL bias. Once SFT is epoch-capped rather than overfit, offline SFT on RL-shortened traces matches or beats length-penalized GRPO across Qwen3-0.6B, Qwen3-1.7B, and Qwen2.5-1.5B at identical `3×–6×` compression, achieving higher fixed-probe route overlap (`0.87–0.94` vs. `0.82–0.89`), lower KL, and stronger held-out MATH-500 retention (`+15` pp vs. `+13` pp over base on Qwen3-1.7B). By contrast, SFT on front-truncated traces drifts off-route and forgets (`-4` to `-10` pp) even at `4×` lower KL, and a same-text control reveals that the apparent route collapse on compressed outputs (`own_ovl = 0.15–0.32`) is a text-length distribution shift already present in the untrained base model (`0.17–0.39`; same-text overlap stays `0.78–0.89`). Second, in multi-turn tool-use loops across Qwen3 `1.7B–14B`, valid tool observations pull residual updates *onto* the clean turn-start route, whereas stale, irrelevant, erroneous, or prompt-injected tool responses deflect the single pre-generation observation jump *off-route*. This emergent geometric signal (`≥4B`) yields a zero-training, zero-generation anomaly detector that beats token perplexity by `+0.12` to `+0.38` AUROC (`2.1×–6.8×` TPR at `5%` FPR) on same-schema stale responses where lexical surprisal fails (`0.49–0.65`), and raises overall six-attack AUROC on Qwen3-14B from `0.902` to `0.943`. Finally, we bound the scope of route geometry: forced-skip failures break off-route human traces far more than self traces (`74.6%` vs. `46.8%`), yet within fixed span length `k`, token surprisal (`0.668`) and Deep-Thinking Ratio (`0.626`) outperform all geometric skip predictors (`0.49–0.54`).

---

## Figures

Generated in the `figures4papers` house style via `figures/make_figures.py` from `results/summary.json`:

- **`figures/fig1_schema_intuition.{png,pdf}`** — Conceptual geometry of on-route vs. off-route CoT compression, the same-text control, and zero-generation tool-boundary anomaly detection.
- **`figures/fig2_rls_razor.{png,pdf}`** — Refining *RL's Razor*: route overlap across 3 models (`E9c`), held-out MATH-500 retention (`E12_razor`), and the same-text control.
- **`figures/fig3_agentic_detector.{png,pdf}`** — Zero-generation off-route anomaly & prompt-injection detection across `1.7B–14B` (`E13_detect`).
- **`figures/fig4_foundations_and_skips.{png,pdf}`** — Cross-dataset update routes (`E1b`), forced-skip sign flip on human traces (`E5c`), and within-`k` scope limits (`E3b`).

## Repository Structure

- `pilots/common.py` — RMS-scaled centered `Route` subspace, PHi, DTR, token NLL, grouped CV, and HF/vLLM helpers.
- `pilots/e1_atlas.py` — Cross-dataset (`GSM8K ↔ MATH-500`) low-rank update-route transfer (`E1b`).
- `pilots/skip_stage.py`, `pilots/analyze_skip.py`, `pilots/e5_foreign.py`, `pilots/e6_collapse.py` — Forced-skip failure analysis (`E3b`, `E5c`, `E6b`).
- `pilots/e9b_compress.py`, `pilots/e9b_report.py` — CoT compression (`E9c`) and out-of-domain MATH-500 retention (`E12_razor`).
- `pilots/e11_agentic.py`, `pilots/e11c_splice.py`, `pilots/e11d_free.py`, `pilots/e13_detect.py` — Agentic tool-boundary geometry (`E11e`) and zero-generation anomaly/injection detection (`E13_detect`).
- `results/summary.json` — Verified Jean-Zay summary metrics powering all figures.
- `figures/make_figures.py` — Reproducible matplotlib script exporting both PDF and 300-DPI PNG figures.
