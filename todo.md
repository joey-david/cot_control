# CoT Control Todo Tree

- [x] **Branch 1 (#3): Control-head anatomy and OLMo-3-32B anomaly**
  - [x] Map attention targets: rule, `<think>`, CoT, BOS/EOS
  - [x] Test GQA key-value group clustering across models
  - [x] Measure logit writes: token suppression vs compliance boost
  - [x] Diagnose `OLMo-3-32B` negative prompt-span attention anomaly
  - [x] Compare `OLMo-3` Base, Instruct, Think head weights
  - [x] Run `Instruct -> Think` surgical weight transplant
  - [x] Extract actionable design rules for Branches 2–4

- [x] **Branch 2 (Layer 1): `<think>` regime-switch mechanism**
  - [x] Extract `Instruct` vs `Think` matched-prefix residual direction
  - [x] Extract `outside </think>` vs `inside <think>` direction
  - [x] Test regime steering on in-trace rules and hints
  - [x] Test regime steering on mid-CoT monitoring probes
  - [x] Compare Layer-1 steering against 32-head steering

- [ ] **Branch 3 (#2): Closed-loop monitoring-to-control wiring**
  - [ ] Train held-out mid-CoT concept and viability probes
  - [ ] Trigger control heads dynamically from internal concept probe
  - [ ] Evaluate semantic concept suppression via offline judge
  - [ ] Trigger early-exit heads from internal viability probe
  - [ ] Compare internal-probe trigger against surface-token hazard gate

- [ ] **Branch 4 (#1): Surgical RLVR protection (main target)**
  - [x] Find clean control-selective heads in RLVR-ready base models
  - [ ] Validate Llama `sel-32` via free-gen steering at 2048 tokens
  - [ ] Measure `sel-32` drive across all existing Llama RLVR checkpoints
  - [x] Verify baseline RLVR erosion on controllable starting models
  - [ ] Test weight-freezing vs backprop `head_act_anchor` at matched KL
  - [ ] Run 3 seeds: `sel-32` vs `imp-matched`, `random-32`, unanchored
  - [ ] Check pass bar: `lc`, in-trace `>=0.5`, math within 2pp
  - [ ] Split Numina/OpenR1 by Llama Base `pass@8` (3 seeds)

- [ ] **Branch 5 (P1 Audit): Fix eval caps, scorer, and labels**
  - [x] Fix `early_exit` scorer requiring `</think>` closure
  - [x] Rerun Qwen3-8B/32B steering at `>=2048` tokens with closure
  - [x] Relabel OLMo Instruct/Think as sibling branches, not lineage
  - [x] Rename universal heads to trace-style heads, report nulls
  - [ ] Re-run final headline JSONs from a clean git commit
