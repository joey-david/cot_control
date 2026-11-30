# Control, Not Computation: A Shared Low-Dimensional Route in Chain-of-Thought Residual Updates

Sentence-level residual updates in Qwen3 reasoning traces reuse a 16-dimensional *route* that is shared across problems, datasets and model families. It encodes the control state of reasoning (checking, concluding) rather than its arithmetic, and we use it to compare compressed reasoners and to inspect tool replies in agent loops.

- **Report:** [`report/main.pdf`](report/main.pdf) · source [`report/main.tex`](report/main.tex)
- **Figures:** [`figures/`](figures/) · regenerate with `python figures/make_figures.py`
- **Results (Jean-Zay JSONs):** [`results/jz/`](results/jz/)
- **Shared code (route fitting, scaling, metrics):** [`pilots/common.py`](pilots/common.py)
- **Experiments:**
  - routes across sizes and datasets: [`pilots/e1_atlas.py`](pilots/e1_atlas.py)
  - route axes: [`pilots/e15_axes.py`](pilots/e15_axes.py) · cross-family alignment: [`pilots/e17_cross_family.py`](pilots/e17_cross_family.py)
  - causal route edits: [`pilots/e16_causal.py`](pilots/e16_causal.py)
  - compression: [`pilots/e9b_compress.py`](pilots/e9b_compress.py), [`pilots/e9b_report.py`](pilots/e9b_report.py)
  - agent tool replies: [`pilots/e11_agentic.py`](pilots/e11_agentic.py), [`pilots/e13_detect.py`](pilots/e13_detect.py)
  - skip experiments (null, kept for reference): [`pilots/skip_stage.py`](pilots/skip_stage.py), [`pilots/analyze_skip.py`](pilots/analyze_skip.py), [`pilots/e5_foreign.py`](pilots/e5_foreign.py), [`pilots/e6_collapse.py`](pilots/e6_collapse.py)
- **Jean-Zay jobs:** [`pilots/run.sbatch`](pilots/run.sbatch), [`pilots/env.sh`](pilots/env.sh), [`pilots/lists/`](pilots/lists/)
- **Background:** [initial question](docs/question.md) · [original experiment plan](docs/experiments_plan.md)
