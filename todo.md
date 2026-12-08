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
  - [ ] Verify baseline RLVR erosion on controllable starting models
  - [ ] Test freezing/KL-anchoring only 32 control-selective heads
    - [ ] Compare weight-freezing vs backprop head-activation anchoring (from #3)
  - [ ] Compare against freezing importance-matched and general-32 heads
  - [ ] Sweep anchor strength, head+Writer protection, and seeds
  - [ ] Verify zero math-gain loss with preserved CoT control
  - [ ] Replicate across two model families and report figures
