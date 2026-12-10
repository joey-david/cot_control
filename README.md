# Steering Chain-of-Thought Control Through a Few Attention Heads

Reasoning models often ignore rules about how they should think (format, language, what not to mention, when to stop). This repository finds a small set of attention heads that carry those rules, and shows that boosting their attention to the rule makes the chain of thought obey it, across many kinds of rules, without hurting accuracy.

Main result (Qwen3-32B, 12 rules in 4 tiers, fresh items, N=48 per rule): steering 32 heads (0.8% of the model) raises compliance from 0.35 to 0.76, against 0.34 for 32 random heads and 0.69 for the previous 256-head set; GSM8K accuracy stays at 0.83-0.89. The heads transfer to safety rules never used to select them (system-over-user hierarchy, injection resistance, uncertainty marking).

## Layout

- [`sections/05_universal_circuit/`](sections/05_universal_circuit/): the steering work.
  - [`exp_general_heads.py`](sections/05_universal_circuit/exp_general_heads.py): head selection and evaluation. Parts: `atp` (attribution patching of the span-attention boost), `atp_trace` (the same on the model's own graded traces), `verify`/`greedy` (exact single-head and set checks), `tfsteer`/`tftrace` (cheap teacher-forced sweeps), `steer` (free generation), `regrade`.
  - [`suite_12task.py`](sections/05_universal_circuit/suite_12task.py): the 12-rule, 4-tier suite and graders; [`suite_5domain.py`](sections/05_universal_circuit/suite_5domain.py) holds five of its rules.
  - [`exp_safety_steer.py`](sections/05_universal_circuit/exp_safety_steer.py), [`safety_suite.py`](sections/05_universal_circuit/safety_suite.py): safety-relevant rules (see [`results/safety_steer/README.md`](results/safety_steer/README.md)).
  - `exp_stage*`, `exp_branch*`, `exp_p0_verification.py`: earlier head-localization, anatomy and audit stages.
- [`sections/03_posttraining_and_rlvr_erosion/`](sections/03_posttraining_and_rlvr_erosion/): how RLVR erodes CoT rule-following (`eval_rl_vllm.py`) and protecting the control heads during RLVR (`exp7_8_rlvr.py`).
- [`core/`](core/): model registry, prompt rendering, loaders, Slurm runners ([`core/sbatch/`](core/sbatch/)) and unit tests.
- [`results/`](results/): result JSONs (and saved traces) synced from Jean-Zay; headline runs in [`results/general_control/`](results/general_control/).
- [`figures/make_stage1_4_figures.py`](figures/make_stage1_4_figures.py), [`report/`](report/): figures and the working report.

The earlier route-geometry work (sentence-level update geometry, weights-vs-text routes, polysemy transfer, hazard-gated routing) lives on the [`cot_route`](../../tree/cot_route) branch.
