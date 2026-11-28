# Residual-Stream Route Geometry in Chain-of-Thought Compression and Agentic Tool Loops

Lean repository containing the verified pilot scripts, Jean-Zay launchers, and aggregated results for our residual-stream route geometry experiments across Qwen3 (`0.6B–14B`) and Qwen2.5 (`1.5B`).

## Structure

- `pilots/common.py` — RMS-scaled centered `Route` subspace, PHi, DTR, token NLL, grouped CV, and HF/vLLM helpers.
- `pilots/e1_atlas.py` — Cross-dataset (`GSM8K ↔ MATH-500`) low-rank update-route transfer (`E1b`).
- `pilots/skip_stage.py`, `pilots/analyze_skip.py`, `pilots/e5_foreign.py`, `pilots/e6_collapse.py` — Forced-skip failure analysis (`E3b`, `E5c`, `E6b`).
- `pilots/e9b_compress.py`, `pilots/e9b_report.py` — CoT compression (`E9c`) and out-of-domain MATH-500 retention (`E12_razor`): fixed GRPO, epoch-capped SFT, same-text controls, and zero-RL iterative shortest SFT.
- `pilots/e11_agentic.py`, `pilots/e11c_splice.py`, `pilots/e11d_free.py`, `pilots/e13_detect.py` — Agentic tool-boundary geometry (`E11e`) and zero-generation off-route anomaly & prompt-injection detection (`E13_detect`).
- `results/summary.json` — Verified Jean-Zay summary metrics powering the figures.
- `figures/` — Publication-ready figures and schemas (generated in the `figures4papers` house style).
