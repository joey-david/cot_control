# Steering Chain-of-Thought Control Through a Few Attention Heads

Boosting 32 attention heads' attention to a rule makes Qwen3-32B's chain of thought obey it: 12-rule compliance goes from 0.35 to 0.76 (32 random heads: 0.34), and GSM8K accuracy holds.

- `sections/05_universal_circuit/`: head selection and steering (`exp_general_heads.py`), rule suite (`suite_12task.py`), safety rules (`exp_safety_steer.py`).
- `sections/03_posttraining_and_rlvr_erosion/`: RLVR erosion and head protection.
- `core/`: shared code and Slurm runners. `results/`: outputs. `figures/`, `report/`: paper.

Route-geometry work lives on the `cot_route` branch.
