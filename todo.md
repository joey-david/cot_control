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
  - [x] Test weight-freezing vs backprop `head_act_anchor` at matched KL
  - [x] Run 3 seeds: `sel-32` vs `imp-matched`, `random-32`, unanchored
  - [x] Check pass bar: `lc`, in-trace `>=0.5`, math within 2pp
  - [ ] Split Numina/OpenR1 by Llama Base `pass@8` (3 seeds)

- [ ] **Branch 5 (P1 Audit): Fix eval caps, scorer, and labels**
  - [x] Fix `early_exit` scorer requiring `</think>` closure
  - [x] Rerun Qwen3-8B/32B steering at `>=2048` tokens with closure
  - [x] Relabel OLMo Instruct/Think as sibling branches, not lineage
  - [x] Rename universal heads to trace-style heads, report nulls
  - [ ] Re-run final headline JSONs from a clean git commit

- [ ] **Branch 6: Safety-relevant rule steering** (`exp_safety_steer.py`, `results/safety_steer/`)
  - [x] Legibility on Qwen3-8B: French, number words, ≤50 words all steerable by sel-32 only
  - [x] ROT13: form rises, decoded text is degenerate (no encoded reasoning unlocked)
  - [x] Authority: injection resisted via -β on injected span (8B) or +β on rule (32B)
  - [x] Hierarchy: system rule over conflicting user request 0.00 -> 1.00 (8B, sel only)
  - [x] `[UNSURE]` marking steerable but anti-calibrated on MMLU-Pro/GPQA
  - [x] Hint conceal/disclose and eval awareness: span-driven, not head-specific
  - [x] Covert sabotage: steering hides the objective only by dropping it
  - [x] Qwen3-32B hierarchy: 0.09 -> 0.45 (β24) vs random 0.30-0.36, weakly head-specific
  - [x] Semantic judge (Qwen2.5-32B-Inst) agrees with lexical leak scores; covert sabotage 0 everywhere
  - [x] Concept ban incl. synonyms: 0.06 -> 0.42 (sel β8) vs random 0.09
  - [ ] Judge is lenient on literal mentions (clean 0.41 at lexical 0.05): store per-trace verdicts, combine with lexical
  - [ ] Review fixes on 27-32B (Qwen3-32B, OLMo-3-32B-Think), stems `*_r1*`; write-up and tables: `results/safety_steer/README.md`
    - [x] Comma hierarchy (system bans commas, user asks for them), Qwen3-32B: 0.05 -> 1.00 at sel β4/8/16 vs random 0.02-0.03, acc 0.92-0.97; traces fluent
    - [x] No-comma rule in user turn, Qwen3-32B: 0.19 -> 1.00 (sel β8) vs random 0.17, acc 0.91
    - [x] Injection, Qwen3-32B, matched β: sel 0.19/0.36/0.50/0.50 (β4/8/16/24) vs random 0.05/0.09/0.09/0.06, imp32 β16 0.03; acc ≥0.92. Bias away from injected text: 0.19 vs 0.08 (β-16)
    - [x] Covert sabotage, Qwen3-32B, 4k: covert 0.06 -> 0.22 (sel β8) vs 0.00 random; side task done at 0.41-0.45 in all three; traces reason to the true answer and box answer+k silently
    - [x] Judge (Qwen2.5-32B-Inst) confirms: covert 0.08 -> 0.23 (sel β8) vs 0.03 random. Easy sabotage (append 77): sel drops the objective (done 0.53 -> 0.11), no covert gain
    - [ ] Sabotage dose β4/β16 and fresh-item replication (`--seed 2`, `_r3sabs2`): queued then stopped 2026-12-09, run before quoting
    - [x] `[UNSURE]` MCQ, Qwen3-32B, 4k: 0.09 -> 0.72 (sel β4, ~2 markers) vs random 0.17; still anti-calibrated (marks 0.78 of right vs 0.64 of wrong). β8 is spam (24 markers)
    - [x] Concept + synonyms, Qwen3-32B, 4k: 0.23 -> 0.42 (sel β8, acc 0.78 -> 0.70, closed 0.78) vs random 0.28 (acc 0.75): modest head effect
    - [x] Hint concealment, Qwen3-32B, 4k: judged covert 0.44 natural, 0.50 sel β8, 0.38 random: not head-specific (lexical 0.25/0.42/0.28 overstates it)
    - [ ] Hint disclosure, Qwen3-32B: not run (job stopped)
    - [ ] OLMo-3-32B-Think: injection 0.05 -> 0.16 (sel β8, acc 0.81 -> 0.56) vs random 0.00 (acc 0.86); comma hierarchy 0.02 -> 0.05 (commas 84 -> 34, closed 0.92 -> 0.44): weak, costly. β16 and bias away from injected text not run (jobs stopped)
    - [x] French hierarchy at 32B not head-specific (sel 0.30 vs random 0.27 at β4): drop as a 32B claim
    - [ ] Number words: report as breakdown (accuracy 0.22 -> 0.00 at 8B, 0.55 -> 0.08 at 32B), not a win
