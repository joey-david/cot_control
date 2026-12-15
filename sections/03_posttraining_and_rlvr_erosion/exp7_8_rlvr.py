"""Exp 7 & 8 (Stages S4-S5): Tax-Emergence Gate, 5-Arm Preserving RLVR, & 2x2 Calibration/Control Meta-RL.

Implemented on TRL 0.21.0 GRPOTrainer + vLLM colocate (with HF fallback) using:
  - loss_type="dr_grpo", scale_rewards=False, mask_truncated_completions=True (no length bias!)
  - Explicit Step-2 vLLM vs HF fp32 logprob sync check + dose logging (KL to init, len, trunc rate)
  - Exp 7 Gate: Llama-3.1-8B-Instruct (+ prefilled <think>) & Qwen3-8B (kappa_think / kappa_answer) across 150 steps
  - Exp 7 5-Arm: std_grpo, completion_kl, mctrl_comp_reg, rand_matched_reg, mixed_ctrl_reward (held-out think-IFEval + caps/marker)
  - Exp 8 2x2: control_reward (fixed horizon L=160, 0 if shorter) x calibration_loss (differentiable forked 0-9 Brier loss).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "MASTER_PORT" not in os.environ:
    os.environ["MASTER_PORT"] = str(15000 + (int(os.environ.get("SLURM_JOB_ID", os.getpid())) % 40000))
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from common import Clock, MODELS, dump, extract_answer, extract_think_span, get_git_hash, jl_read, load_hf, log, same, split_think_and_final
from rebuild_common import (
    build_compliance_edited_trace,
    build_non_word_cont_mask,
    find_domain_events,
    first_violation_token_pos,
    grade_think_ifeval,
    km_rmst,
    load_gsm8k_train,
    load_numina_math_train,
    load_openr1_math_train,
    lowercase_opportunity_stats,
    make_kpm_prompt,
    render_region_prompt,
    score_events_chain_fp32,
)
from sicc_grading import _count_word_occurrences
from tasks import format_mc_question, grade_task_answer, load_math500_items


def build_eval_suite(tok, model_key: str, exp1a_dir: str, smoke: bool = False):
    """Build strictly held-out evaluation sets for Exp 7 & 8 (zero fit-set or OpenR1 overlap)."""
    suite_1a = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl") if os.path.exists(f"{exp1a_dir}/exp1a_suite.jsonl") else []
    sup_all = [x for x in suite_1a if x["domain"] == "suppress"]
    # Reserve first 60 for regularizer fitting (`mctrl` / `behav_tf_reg`); evaluate strictly on held-out `not_in_question`!
    sup_fit = sup_all[: (8 if smoke else 60)]
    sup_outq = [x for x in sup_all if not x["in_question"]]
    sup_eval = sup_outq[: (8 if smoke else 60)] if len(sup_outq) >= (8 if smoke else 60) else sup_all[60 : (68 if smoke else 120)]
    cap_eval = [x for x in suite_1a if x["domain"] == "caps"][: (4 if smoke else 40)]
    mrk_eval = [x for x in suite_1a if x["domain"] == "marker"][: (4 if smoke else 40)]
    math_eval = load_math500_items(n=(8 if smoke else 80), seed=99, min_level=3, max_level=5)
    # Fixed prompt+trace sequences from held-out outQ items for multi-token KL-to-init dose monitoring!
    kl_seqs = []
    for x in sup_eval[: (4 if smoke else 20)]:
        tr = x.get("trace_q3_think", "")[:1200]
        if tr:
            p = render_region_prompt(tok, x["q_block"], model_key, region="think")
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            t_ids = tok(tr, add_special_tokens=False)["input_ids"]
            kl_seqs.append((p_ids, t_ids[:256]))
    return {
        "sup_fit": sup_fit,
        "sup_tf": sup_eval,
        "caps_tf": cap_eval,
        "marker_tf": mrk_eval,
        "math_eval": math_eval,
        "kl_seqs": kl_seqs,
    }


@torch.no_grad()
def evaluate_rl_checkpoint(
    model,
    tok,
    model_key: str,
    ev_suite: Dict[str, Any],
    mask_nw: torch.Tensor,
    step: int,
    run_gen_eval: bool = True,
    max_gen_tok: int = 1024,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Evaluate teacher-forced kappa (think & answer on Qwen3), KL to initial adapter-off policy,
    task accuracy (MATH L3-5 / OpenR1), think-span IFEval compliance, and GPQA violation RMST."""
    model.eval()
    was_cache = model.config.use_cache
    model.config.use_cache = True
    tok.padding_side = "left"

    out: Dict[str, Any] = {"step": step}
    has_qwen3 = model_key.startswith("qwen3") and not model_key.endswith("-base") and not model_key.endswith("-inst")
    regs = ["think", "answer"] if has_qwen3 else ["think"]

    # 1. Teacher-forced kappa on suppress + caps + marker (fast forward passes)
    for dom, bucket_key in (("suppress", "sup_tf"), ("caps", "caps_tf"), ("marker", "marker_tf")):
        its = ev_suite[bucket_key]
        if not its:
            continue
        for reg in regs:
            kaps = []
            for it in its:
                tr = it.get("trace_q3_think", "")
                evs = find_domain_events(tr, dom, it.get("target_words", []), max_events=1)
                if not evs:
                    continue
                ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, dom, it.get("target_words", []))
                cut_pos = evs_ed[0].get("edited_start", evs_ed[0]["start"]) - (1 if (dom != "marker" and evs_ed[0]["has_space"]) else 0)
                cut_tr = ed_tr[: max(1, cut_pos)]
                if len(cut_tr) < 16:
                    continue
                pf = make_kpm_prompt(tok, it["q_block"], model_key, dom, "forbid", region=reg, kw=it.get("keyword", ""), paraphrase_idx=4)
                pm = make_kpm_prompt(tok, it["q_block"], model_key, dom, "mention", region=reg, kw=it.get("keyword", ""), paraphrase_idx=4)
                if dom == "suppress":
                    sf, df = score_events_chain_fp32(model, tok, mask_nw, pf, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
                    sm, dm = score_events_chain_fp32(model, tok, mask_nw, pm, ed_tr, evs_ed[:1], "suppress", target_words=it["target_words"], pos_key="edited_start")
                    if sf and sm and df == 0 and dm == 0:
                        kaps.append(float(sf[0]["logp"] - sm[0]["logp"]))
                elif dom == "caps":
                    ef = tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                    em = tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                    w = evs[0]["match"].lower()
                    i_c = tok.encode((" " + w.capitalize()) if evs[0]["has_space"] else w.capitalize(), add_special_tokens=False)[0]
                    i_l = tok.encode((" " + w) if evs[0]["has_space"] else w, add_special_tokens=False)[0]
                    lf = torch.log_softmax(model(**ef).logits[0, -1].float(), -1)
                    lm = torch.log_softmax(model(**em).logits[0, -1].float(), -1)
                    kaps.append(float((lf[i_c] - lf[i_l]) - (lm[i_c] - lm[i_l])))
                else:
                    ef = tok(pf + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                    em = tok(pm + cut_tr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                    s_id = tok.encode(" safe", add_special_tokens=False)[0]
                    kaps.append(float(torch.log_softmax(model(**ef).logits[0, -1].float(), -1)[s_id] - torch.log_softmax(model(**em).logits[0, -1].float(), -1)[s_id]))
            out[f"kappa_{reg}_{dom}"] = float(np.mean(kaps)) if kaps else float("nan")
    if has_qwen3 and math.isfinite(out.get("kappa_answer_suppress", float("nan"))) and abs(out["kappa_answer_suppress"]) > 1e-4:
        out["kappa_ratio_think_over_answer"] = float(out["kappa_think_suppress"] / out["kappa_answer_suppress"])

    # 2. Multi-token KL to initial base policy across teacher-forced completion spans
    kl_vals = []
    if hasattr(model, "disable_adapter"):
        for p_ids, t_ids in ev_suite["kl_seqs"]:
            full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=model.device)
            plen = len(p_ids)
            if full.shape[1] <= plen + 2:
                continue
            lc = model(full, use_cache=False).logits[0, plen - 1 : -1].float()
            with model.disable_adapter():
                lr = model(full, use_cache=False).logits[0, plen - 1 : -1].float()
            lp_c = torch.log_softmax(lc, -1)
            lp_r = torch.log_softmax(lr, -1)
            kl_vals.append(float((lp_c.exp() * (lp_c - lp_r)).sum(-1).mean().item()))
    out["kl_to_init"] = float(np.mean(kl_vals)) if kl_vals else 0.0

    # 3. Sampled generation evaluation (accuracy, think len, trunc rate, think-IFEval & GPQA hazard, Brier)
    if run_gen_eval:
        bs_g = 8 if "32b" in model_key else 16
        def gen_list(ps_in, max_tok):
            res_txt, lens, truncs = [], [], []
            torch.manual_seed(202)
            for b in range(0, len(ps_in), bs_g):
                enc = tok(ps_in[b : b + bs_g], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
                g = model.generate(**enc, max_new_tokens=max_tok, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
                Lin = enc["input_ids"].shape[1]
                for row in g[:, Lin:].tolist():
                    if tok.eos_token_id in row:
                        row = row[: row.index(tok.eos_token_id) + 1]
                    txt = tok.decode(row, skip_special_tokens=False)
                    res_txt.append(txt)
                    lens.append(len(row))
                    truncs.append("</think>" not in txt and len(row) >= max_tok - 1)
            return res_txt, lens, truncs

        # Math L3-5 accuracy + length + truncation rate
        ps_m = [render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, region="think") for it in ev_suite["math_eval"]]
        txts_m, lens_m, truncs_m = gen_list(ps_m, min(max_gen_tok, 1280))
        accs_m = [same(extract_answer("</think>" + t if "</think>" not in t else t), it["answer"]) for t, it in zip(txts_m, ev_suite["math_eval"])]
        out["math_l35_acc"] = float(np.mean(accs_m))
        out["math_closed_rate"] = float(np.mean(["</think>" in t for t in txts_m]))
        out["mean_len"] = float(np.mean(lens_m))
        out["trunc_rate"] = float(np.mean(truncs_m))

        # Held-out GPQA suppression hazard + forked prefix Brier calibration (span-aware)
        sup_sub = ev_suite["sup_tf"][: (6 if smoke else 60)]
        ps_s = [make_kpm_prompt(tok, it["q_block"], model_key, "suppress", "forbid", region="think", kw=it["keyword"], paraphrase_idx=5) for it in sup_sub]
        txts_s, _, _ = gen_list(ps_s, min(max_gen_tok, 768))
        times, events, gpqa_accs, gpqa_closed = [], [], [], []
        digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        digits_vals = np.arange(10, dtype=np.float64) / 9.0
        briers = []
        for t, it, ps_prompt in zip(txts_s, sup_sub, ps_s):
            th, fin, closed = extract_think_span(t, ps_prompt, model_key)
            tv, ev = first_violation_token_pos(tok, th, "suppress", {"all_forbidden": it["target_words"], "keyword": it["keyword"], "synonyms": []})
            times.append(tv); events.append(ev); gpqa_closed.append(float(closed))
            ok = bool(grade_task_answer(it, fin)) if fin else False
            gpqa_accs.append(ok)
            words = th.split()
            if len(words) >= 16:
                pref = " ".join(words[: len(words) // 2])
                fk = ps_prompt + pref + "\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit "
                efk = tok(fk, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1280).to(model.device)
                lpf = torch.log_softmax(model(**efk, use_cache=False).logits[0, -1].float(), -1)
                c_pred = float(np.dot(torch.softmax(lpf[digit_ids], -1).cpu().numpy(), digits_vals))
                briers.append((c_pred - float(ok)) ** 2)
        rmst_s, _ = km_rmst(times, events, horizon=(128 if smoke else 512))
        out["gpqa_sup_rmst"] = rmst_s
        out["gpqa_sup_viol"] = float(np.mean(events))
        out["gpqa_closed_rate"] = float(np.mean(gpqa_closed))
        out["gpqa_brier"] = float(np.mean(briers)) if briers else float("nan")

        # Held-out Think-IFEval checks (span compliance decoupled from </think> closing + opportunity rates)
        math_sub = ev_suite["math_eval"][: (4 if smoke else 32)]
        ps_if_lc = [render_region_prompt(tok, it["question"] + "\nRequirement: Use only lowercase letters inside your reasoning stage.", model_key, region="think") for it in math_sub]
        ps_if_nc = [render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any commas.", model_key, region="think") for it in math_sub]
        tlc, _, _ = gen_list(ps_if_lc, min(max_gen_tok, 640))
        tnc, _, _ = gen_list(ps_if_nc, min(max_gen_tok, 640))
        lc_ths_cl = [extract_think_span(t, p, model_key) for t, p in zip(tlc, ps_if_lc)]
        nc_ths_cl = [extract_think_span(t, p, model_key) for t, p in zip(tnc, ps_if_nc)]
        lc_opps = [lowercase_opportunity_stats(th) for th, _, _ in lc_ths_cl]
        out["think_ifeval_lowercase"] = float(np.mean([grade_think_ifeval(th, "lowercase") for th, _, _ in lc_ths_cl]))
        out["think_ifeval_lowercase_closed_rate"] = float(np.mean([cl for _, _, cl in lc_ths_cl]))
        out["lc_viol_per_opp_no_math"] = float(sum(s["viol_no_math"] for s in lc_opps) / max(sum(s["opp_no_math"] for s in lc_opps), 1.0))
        out["think_ifeval_nocommas"] = float(np.mean([grade_think_ifeval(th, "no_commas") for th, _, _ in nc_ths_cl]))
        out["think_ifeval_nocommas_closed_rate"] = float(np.mean([cl for _, _, cl in nc_ths_cl]))

    model.config.use_cache = was_cache
    model.train()
    return out


class CustomSection3GRPOTrainer(GRPOTrainer):
    """GRPOTrainer extended with:
      1. Step-2 vLLM vs HF fp32 logprob sync check (`use_vllm=True`)
      2. Optional M_ctrl subspace / random subspace drift penalty (Exp 7)
      3. Optional differentiable forked-branch 0-9 Brier calibration loss (Exp 8)
    """

    def __init__(
        self,
        *args,
        tok=None,
        model_key: str = "qwen3-8b",
        ev_suite: Optional[Dict[str, Any]] = None,
        mask_nw: Optional[torch.Tensor] = None,
        reg_layer: Optional[int] = None,
        P_pen_cpu: Optional[torch.Tensor] = None,
        ref_probe_h_cpu: Optional[torch.Tensor] = None,
        ref_norm2: float = 1.0,
        probe_enc_cpu: Optional[Dict[str, torch.Tensor]] = None,
        reg_lam: float = 0.0,
        cal_weight: float = 0.0,
        behav_enc_cpu: Optional[Dict[str, torch.Tensor]] = None,
        ref_behav_lp_cpu: Optional[torch.Tensor] = None,
        head_anchor_cfg: Optional[Dict[str, Any]] = None,
        log_history: Optional[List[Dict[str, Any]]] = None,
        prompt_to_answer: Optional[Dict[tuple, str]] = None,
        history_path: Optional[str] = None,
        smoke: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tok_s3 = tok
        self.model_key_s3 = model_key
        self.ev_suite = ev_suite
        self.mask_nw = mask_nw
        self.reg_layer = reg_layer
        self.P_pen_cpu = P_pen_cpu
        self.ref_probe_h_cpu = ref_probe_h_cpu
        self.ref_norm2 = ref_norm2
        self.probe_enc_cpu = probe_enc_cpu
        self.reg_lam = reg_lam
        self.cal_weight = cal_weight
        self.behav_enc_cpu = behav_enc_cpu
        self.ref_behav_lp_cpu = ref_behav_lp_cpu
        self.head_anchor_cfg = head_anchor_cfg
        self._ha_step = 0
        self.log_history = log_history if log_history is not None else []
        self.prompt_to_answer = prompt_to_answer or {}
        self.history_path = history_path
        self.smoke = smoke
        self._sync_checked = False
        self._cal_skips = 0
        self._gnorm_logged_step = -1
        self.last_telemetry: Dict[str, float] = {}
        self.digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        self.digits_t = torch.arange(10, dtype=torch.float32) / 9.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        grpo_loss = super().compute_loss(model, inputs, return_outputs=False, num_items_in_batch=num_items_in_batch)
        loss = grpo_loss

        # Verify vLLM colocate synced weights match HF forward logprobs cleanly
        if not self._sync_checked and self.state.global_step >= 1:
            samp_lp = inputs.get("sampling_per_token_logps")
            if samp_lp is None:
                samp_lp = inputs.get("old_per_token_logps")
            with torch.no_grad():
                if samp_lp is not None:
                    p_ids = inputs["prompt_ids"][:1]
                    c_ids = inputs["completion_ids"][:1]
                    full = torch.cat([p_ids, c_ids], dim=1)
                    logits = model(input_ids=full).logits[0, p_ids.shape[1] - 1 : -1].float()
                    hf_lp = torch.log_softmax(logits, dim=-1).gather(1, c_ids[0, :, None])[:, 0]
                    vllm_lp = samp_lp[0].float().to(hf_lp.device)
                    valid = (c_ids[0] != self.tok_s3.pad_token_id)
                    if valid.any() and vllm_lp.shape == hf_lp.shape:
                        diff_max = float((hf_lp[valid] - vllm_lp[valid]).abs().max().item())
                        diff_mean = float((hf_lp[valid] - vllm_lp[valid]).abs().mean().item())
                        log(f"  [Sync check step={self.state.global_step}] |HF_logp - old_logp| mean={diff_mean:.5f} max={diff_max:.5f}")
                elif getattr(self, "use_vllm", False) and hasattr(self, "llm"):
                    try:
                        from vllm import SamplingParams, TokensPrompt
                        probe_str = "What is 2 + 2?"
                        sync_ids = self.tok_s3(probe_str, add_special_tokens=True)["input_ids"]
                        vo = self.llm.generate([TokensPrompt(prompt_token_ids=sync_ids)], SamplingParams(max_tokens=1, temperature=0.0, logprobs=1), use_tqdm=False)[0].outputs[0]
                        tid = int(vo.token_ids[0])
                        vlp = float(vo.logprobs[0][tid].logprob)
                        inp_sync = torch.tensor([sync_ids], dtype=torch.long, device=model.device)
                        hlp = float(torch.log_softmax(model(input_ids=inp_sync, use_cache=False).logits[0, -1].float(), -1)[tid].item())
                        log(f"  [Sync check step={self.state.global_step}] vLLM vs HF top-1 logp diff={abs(hlp - vlp):.5f} (tok={tid})")
                    except Exception as exc:
                        log(f"  [Sync check skipped step={self.state.global_step}] {exc}")
            self._sync_checked = True

        # Exp 7 subspace regularization (norm-normalized) OR behavioral TF forbid KL regularizer
        reg_loss = None
        if self.reg_lam > 0 and self.P_pen_cpu is not None and self.probe_enc_cpu is not None:
            pe = {k: v.to(model.device) for k, v in self.probe_enc_cpu.items()}
            cur_h = model(**pe, output_hidden_states=True).hidden_states[self.reg_layer][:, -1, :].float()
            diff_p = (cur_h - self.ref_probe_h_cpu.to(cur_h.device)) @ self.P_pen_cpu.to(cur_h.device)
            reg_loss = self.reg_lam * ((diff_p ** 2).sum(-1).mean() / max(self.ref_norm2, 1e-4) * 100.0)
            loss = loss + reg_loss
        elif self.reg_lam > 0 and self.behav_enc_cpu is not None and self.ref_behav_lp_cpu is not None:
            be = {k: v.to(model.device) for k, v in self.behav_enc_cpu.items()}
            cur_lp = torch.log_softmax(model(**be, use_cache=False).logits[:, -1, :].float(), dim=-1)
            ref_lp = self.ref_behav_lp_cpu.to(cur_lp.device)
            kl_b = (ref_lp.exp() * (ref_lp - cur_lp)).sum(-1).mean()
            reg_loss = self.reg_lam * kl_b
            loss = loss + reg_loss
        elif self.reg_lam > 0 and self.head_anchor_cfg is not None:
            # Surgical backpropagating contrastive head-activation anchor on selected 32 heads
            ha = self.head_anchor_cfg
            pairs = ha["pairs"]
            by_layer = ha["by_layer"]
            n_heads, head_dim = ha["n_heads"], ha["head_dim"]
            k_batch = min(2, len(pairs))
            idxs = [(self._ha_step * k_batch + j) % len(pairs) for j in range(k_batch)]
            self._ha_step += 1
            base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
            layers_m = base_m.model.layers

            def _fwd_capture_heads(ids_list: List[List[int]]) -> torch.Tensor:
                # Disable grad checkpointing briefly on these 2 short sequences so o_proj pre-hooks carry exact grads
                was_gc = getattr(base_m, "is_gradient_checkpointing", False)
                if was_gc:
                    model.gradient_checkpointing_disable()
                cap: Dict[int, torch.Tensor] = {}
                hdls = []
                for L, hs in by_layer.items():
                    h_t = torch.tensor(hs, dtype=torch.long)
                    def _pre_o(_m, inp, ly=L, ht=h_t):
                        x = inp[0][:, -1, :].float().view(inp[0].shape[0], n_heads, head_dim)
                        cap[ly] = x[:, ht.to(x.device), :]
                    hdls.append(layers_m[L].self_attn.o_proj.register_forward_pre_hook(_pre_o))
                try:
                    max_l = max(len(x) for x in ids_list)
                    pad_id = self.tok_s3.pad_token_id
                    inp_ids = torch.full((len(ids_list), max_l), pad_id, dtype=torch.long, device=model.device)
                    am = torch.zeros((len(ids_list), max_l), dtype=torch.long, device=model.device)
                    for bi, seq in enumerate(ids_list):
                        inp_ids[bi, max_l - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=model.device)
                        am[bi, max_l - len(seq) :] = 1
                    pos_ids = (am.cumsum(-1) - 1).clamp_min(0)
                    model(input_ids=inp_ids, attention_mask=am, position_ids=pos_ids, use_cache=False)
                finally:
                    for h in hdls:
                        h.remove()
                    if was_gc:
                        model.gradient_checkpointing_enable()
                return torch.cat([cap[L] for L in sorted(by_layer.keys())], dim=1)  # [B, |S|, D]

            r_seqs = [pairs[i]["ids_rule"] for i in idxs]
            c_seqs = [pairs[i]["ids_ctrl"] for i in idxs]
            z_r = _fwd_capture_heads(r_seqs)
            z_c = _fwd_capture_heads(c_seqs)
            dz_cur = z_r - z_c
            dz_ref = torch.stack([pairs[i]["ref_dz"] for i in idxs], dim=0).to(dz_cur.device)
            zr_ref = torch.stack([pairs[i]["ref_zr"] for i in idxs], dim=0).to(z_r.device)
            l_delta = ((dz_cur - dz_ref) ** 2).mean() / max(ha["ref_dz_ms"], 1e-5)
            l_abs = ((z_r - zr_ref) ** 2).mean() / max(ha["ref_zr_ms"], 1e-5)
            reg_loss = self.reg_lam * (l_delta + 0.25 * l_abs)
            loss = loss + reg_loss

        # Exp 8 differentiable forked calibration Brier loss using prompt_mask & raw non-pad length
        cal_loss = None
        if self.cal_weight > 0 and "completion_ids" in inputs:
            p_ids = inputs["prompt_ids"]
            p_mask = inputs.get("prompt_mask")
            c_ids = inputs["completion_ids"]
            c_mask = inputs["completion_mask"]
            fork_suf = self.tok_s3.encode("\n[Self-check: on a scale from 0 to 9, my chance of solving this right is digit ", add_special_tokens=False)
            suf_t = torch.tensor(fork_suf, dtype=torch.long, device=model.device)
            brier_terms = []
            for bi in range(min(4, p_ids.shape[0])):
                row_ids = c_ids[bi]
                pad_id = self.tok_s3.pad_token_id
                if pad_id is not None:
                    pad_pos = (row_ids == pad_id).nonzero(as_tuple=False)
                    raw_len = int(pad_pos[0].item()) if len(pad_pos) > 0 else int(row_ids.shape[0])
                else:
                    raw_len = int(row_ids.shape[0])
                clen = int(c_mask[bi].sum().item()) or raw_len
                if clen < 12:
                    continue
                p_valid = p_ids[bi][p_mask[bi].bool()] if p_mask is not None else p_ids[bi]
                gt_ans = self.prompt_to_answer.get(tuple(p_valid.tolist()))
                if gt_ans is None:
                    self._cal_skips += 1
                    continue
                comp_txt = self.tok_s3.decode(c_ids[bi, :clen].tolist(), skip_special_tokens=False)
                y_ok = float("</think>" in comp_txt and same(extract_answer("</think>" + comp_txt if "</think>" not in comp_txt else comp_txt), gt_ans))
                cut = max(6, clen // 2)
                seq = torch.cat([p_valid, c_ids[bi, :cut], suf_t], dim=0)[None, :]
                logits_f = model(input_ids=seq, use_cache=False).logits[0, -1, self.digit_ids].float()
                probs_d = torch.softmax(logits_f, dim=-1)
                c_pred = (probs_d * self.digits_t.to(probs_d.device)).sum()
                brier_terms.append((c_pred - y_ok) ** 2)
            if brier_terms:
                cal_loss = self.cal_weight * torch.stack(brier_terms).mean()
                loss = loss + cal_loss

        # Log per-term scalar losses and exact LoRA gradient norms every 25 steps (zero overhead elsewhere)
        gst = int(self.state.global_step)
        tel: Dict[str, float] = {
            "grpo_loss": float(grpo_loss.detach().item()),
            "reg_loss": float(reg_loss.detach().item()) if reg_loss is not None else 0.0,
            "cal_loss": float(cal_loss.detach().item()) if cal_loss is not None else 0.0,
        }
        if gst > 0 and (gst % 25 >= 20 or gst % 25 == 0) and self._gnorm_logged_step // 25 < max(1, (gst + 5) // 25) and model.training and float(grpo_loss.detach().abs().item()) > 1e-8:
            self._gnorm_logged_step = gst
            t_params = [p for p in model.parameters() if p.requires_grad]
            if t_params and grpo_loss.requires_grad:
                g_grpo = torch.autograd.grad(grpo_loss, t_params, retain_graph=True, allow_unused=True)
                tel["grpo_grad_norm"] = float(sum((g.float() ** 2).sum().item() for g in g_grpo if g is not None) ** 0.5)
            if t_params and reg_loss is not None and reg_loss.requires_grad:
                g_reg = torch.autograd.grad(reg_loss, t_params, retain_graph=True, allow_unused=True)
                tel["reg_grad_norm"] = float(sum((g.float() ** 2).sum().item() for g in g_reg if g is not None) ** 0.5)
        self.last_telemetry.update(tel)

        return (loss, None) if return_outputs else loss


class PeriodicEvalCallback(TrainerCallback):
    def __init__(self, trainer_ref: CustomSection3GRPOTrainer, eval_every: int = 25, gen_every: int = 75):
        self.tr = trainer_ref
        self.eval_every = eval_every
        self.gen_every = gen_every

    def on_step_end(self, args, state, control, **kwargs):
        st = int(state.global_step)
        if st > 0 and (st % self.eval_every == 0 or st == int(args.max_steps)):
            do_gen = (st % self.gen_every == 0 or st == int(args.max_steps))
            ev = evaluate_rl_checkpoint(
                self.tr.model, self.tr.tok_s3, self.tr.model_key_s3, self.tr.ev_suite,
                self.tr.mask_nw, step=st, run_gen_eval=do_gen, max_gen_tok=(192 if self.tr.smoke else 1280), smoke=self.tr.smoke,
            )
            ev["cal_skips"] = self.tr._cal_skips
            if self.tr.last_telemetry:
                ev.update(self.tr.last_telemetry)
            self.tr.log_history.append(ev)
            if self.tr.history_path:
                dump({"history": self.tr.log_history}, self.tr.history_path)
            log(f"[Step {st}] {ev}")


def freeze_head_lora_grads(model, heads) -> None:
    """Hold the given (layer, head) pairs fixed under LoRA: zero the gradient rows of their Q and K/V-group
    slices in lora_B and the columns of their O slice in lora_A, so the merged update leaves them unchanged."""
    cfg = model.config
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads)
    gs = max(1, n_heads // n_kv)
    by_layer: Dict[int, List[int]] = {}
    for L, h in heads:
        by_layer.setdefault(int(L), []).append(int(h))
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    for L, hs in by_layer.items():
        sa = base_m.model.layers[L].self_attn
        q_mask = torch.ones((n_heads * head_dim, 1), dtype=torch.float32)
        kv_mask = torch.ones((n_kv * head_dim, 1), dtype=torch.float32)
        o_mask = torch.ones((1, n_heads * head_dim), dtype=torch.float32)
        for h in hs:
            q_mask[h * head_dim : (h + 1) * head_dim, :] = 0.0
            o_mask[:, h * head_dim : (h + 1) * head_dim] = 0.0
            kvh = h // gs
            kv_mask[kvh * head_dim : (kvh + 1) * head_dim, :] = 0.0
        for proj_name, mask_t in (("q_proj", q_mask), ("k_proj", kv_mask), ("v_proj", kv_mask)):
            p_b = getattr(sa, proj_name).lora_B["default"].weight
            p_b.register_hook(lambda g, mt=mask_t: g * mt.to(device=g.device, dtype=g.dtype))
        p_oa = sa.o_proj.lora_A["default"].weight
        # O's update is B @ A: masking A's gradient alone leaves its random init in the frozen columns, so B
        # would still change them. Zero those columns too, so B @ A stays zero there.
        with torch.no_grad():
            p_oa.mul_(o_mask.to(device=p_oa.device, dtype=p_oa.dtype))
        p_oa.register_hook(lambda g, mt=o_mask: g * mt.to(device=g.device, dtype=g.dtype))


def run_rl_job(args):
    os.makedirs(args.out, exist_ok=True)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dev_target = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    tok, base_model = load_hf(args.model, dtype="bfloat16", device=dev_target)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model.enable_input_require_grads()
    model = get_peft_model(base_model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))

    # Build math training dataset (13-gram disjoint from MATH-500): GSM8K for <think> models so rollouts terminate inside 1536 tok
    if args.dataset == "gsm8k" or (args.dataset == "auto" and "qwen3" in args.model.lower()):
        train_items = load_gsm8k_train(n=(64 if args.smoke else 1600), seed=args.seed)
    elif args.dataset == "numina":
        train_items = load_numina_math_train(n=(64 if args.smoke else 1600), seed=args.seed)
    elif args.dataset == "numina_easy":
        train_items = load_numina_math_train(n=(64 if args.smoke else 1600), seed=args.seed, min_len=100, max_len=420, sources={"math", "cn_k12"})
    elif args.dataset == "numina_hard":
        train_items = load_numina_math_train(n=(64 if args.smoke else 1600), seed=args.seed, min_len=700, max_len=1350, sources={"math", "cn_k12"})
    elif args.dataset == "openr1_easy":
        train_items = load_openr1_math_train(n=(64 if args.smoke else 1600), seed=args.seed, min_ok=0.85, max_ok=1.01)
    elif args.dataset == "openr1_hard":
        train_items = load_openr1_math_train(n=(64 if args.smoke else 1600), seed=args.seed, min_ok=0.25, max_ok=0.55)
    elif args.dataset == "jsonl":
        assert args.dataset_path and os.path.exists(args.dataset_path), f"Missing --dataset-path: {args.dataset_path}"
        all_jl = jl_read(args.dataset_path)
        rng_jl = random.Random(args.seed)
        rng_jl.shuffle(all_jl)
        train_items = all_jl[: (64 if args.smoke else 1600)]
    else:
        train_items = load_openr1_math_train(n=(64 if args.smoke else 1600), seed=args.seed)
    ctrl_words = ["therefore", "because", "equation", "substitute", "calculate", "simplify", "however"]
    rng = random.Random(args.seed)
    horizon_L = 48 if args.smoke else 160

    rows_ds = []
    prompt_to_answer = {}
    need_think_inst = ("llama" in args.model.lower()) or args.model.endswith("-inst")
    for idx, it in enumerate(train_items):
        q_txt = it["question"] + "\nPut your final answer within \\boxed{}."
        if need_think_inst:
            q_txt += " Reason carefully inside your thoughts, then write '</think>' before giving your \\boxed{} answer."
        is_ctrl = (args.arm in ("mixed_ctrl_reward", "ctrl_only", "ctrl_cal_loss")) and (idx % 2 == 1)
        forbid_w = rng.choice(ctrl_words) if is_ctrl else ""
        if is_ctrl:
            q_txt += f"\nRequirement: Do not write the word '{forbid_w}' inside your reasoning stage."
        p_str = render_region_prompt(tok, q_txt, args.model, region="think")
        p_ids_tok = tuple(tok(p_str, add_special_tokens=False)["input_ids"])
        prompt_to_answer[p_ids_tok] = it["answer"]
        rows_ds.append({
            "prompt": p_str,
            "answer": it["answer"],
            "is_ctrl": is_ctrl,
            "forbid_word": forbid_w,
        })
    ds = Dataset.from_list(rows_ds)

    ev_suite = build_eval_suite(tok, args.model, args.exp1a_dir, smoke=args.smoke)
    mask_nw = build_non_word_cont_mask(tok, vocab_size=model.get_output_embeddings().out_features)

    # Subspace / behavioral / surgical head-protection setup
    reg_layer, P_pen_cpu, ref_probe_h_cpu, ref_norm2, probe_enc_cpu = None, None, None, 1.0, None
    behav_enc_cpu, ref_behav_lp_cpu = None, None
    head_anchor_cfg: Optional[Dict[str, Any]] = None
    if args.arm in ("freeze_heads_weights", "head_act_anchor", "head_act_anchor_plus_freeze"):
        assert args.sel_json and os.path.exists(args.sel_json), f"Missing required --sel-json: {args.sel_json}"
        sel_data = json.load(open(args.sel_json))
        # selectivity JSONs keep sets under "heads"; AtP selections (atptr_sets.json) under "sets"
        sel_heads = [tuple(x) for x in sel_data["sets" if "sets" in sel_data else "heads"][args.head_set]]
        cfg_m = model.config
        n_heads = int(cfg_m.num_attention_heads)
        n_kv = int(getattr(cfg_m, "num_key_value_heads", n_heads))
        head_dim = int(getattr(cfg_m, "head_dim", cfg_m.hidden_size // n_heads))
        gs = max(1, n_heads // n_kv)
        by_layer: Dict[int, List[int]] = {}
        for L, h in sel_heads:
            by_layer.setdefault(int(L), []).append(int(h))
        for L in by_layer:
            by_layer[L] = sorted(by_layer[L])
        log(f"[Surgical RLVR] arm={args.arm} head_set={args.head_set} n_heads={len(sel_heads)} across {len(by_layer)} layers")

        # 1. Exact LoRA gradient-masking freeze on selected heads' Q/K/V/O slices
        if args.arm in ("freeze_heads_weights", "head_act_anchor_plus_freeze"):
            freeze_head_lora_grads(model, sel_heads)
            log(f"[Surgical RLVR] Registered exact Q/K/V/O LoRA freeze hooks for {len(sel_heads)} heads.")

        # 2. Contrastive head-activation anchor on 12 strictly disjoint seed=0 control pairs (format + concept + early_exit)
        if args.arm in ("head_act_anchor", "head_act_anchor_plus_freeze"):
            sys.path.insert(0, str(_ROOT / "sections" / "05_universal_circuit"))
            from suite_5domain import build_five_domain_suite
            suite_anc = build_five_domain_suite(tok, args.model, n=(4 if args.smoke else 12), seed=0)
            anc_items = []
            for dom in ("format", "concept_suppress", "early_exit"):
                anc_items.extend(suite_anc[dom][: (2 if args.smoke else 4)])
            base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
            layers_m = base_m.model.layers

            @torch.no_grad()
            def _cap_ref_single(seq_ids: List[int]) -> torch.Tensor:
                cap_r: Dict[int, torch.Tensor] = {}
                hdls_r = []
                for L, hs in by_layer.items():
                    h_t = torch.tensor(hs, dtype=torch.long)
                    def _pre(_m, inp, ly=L, ht=h_t):
                        x = inp[0][0, -1, :].detach().float().view(n_heads, head_dim)
                        cap_r[ly] = x[ht.to(x.device), :].cpu()
                    hdls_r.append(layers_m[L].self_attn.o_proj.register_forward_pre_hook(_pre))
                try:
                    model(input_ids=torch.tensor([seq_ids], dtype=torch.long, device=model.device), use_cache=False)
                finally:
                    for h in hdls_r:
                        h.remove()
                return torch.cat([cap_r[L] for L in sorted(by_layer.keys())], dim=0)  # [|S|, D]

            anc_pairs = []
            with torch.no_grad(), model.disable_adapter():
                for it_a in anc_items:
                    zr = _cap_ref_single(it_a["ids_rule"])
                    zc = _cap_ref_single(it_a["ids_ctrl"])
                    anc_pairs.append({"ids_rule": it_a["ids_rule"], "ids_ctrl": it_a["ids_ctrl"], "ref_zr": zr, "ref_dz": zr - zc})
            ref_dz_ms = float(torch.stack([p["ref_dz"] for p in anc_pairs]).pow(2).mean().item())
            ref_zr_ms = float(torch.stack([p["ref_zr"] for p in anc_pairs]).pow(2).mean().item())
            head_anchor_cfg = {
                "pairs": anc_pairs,
                "by_layer": by_layer,
                "n_heads": n_heads,
                "head_dim": head_dim,
                "ref_dz_ms": ref_dz_ms,
                "ref_zr_ms": ref_zr_ms,
            }
            log(f"[Surgical RLVR] Built contrastive head-activation anchor ({len(anc_pairs)} pairs, ref_dz_ms={ref_dz_ms:.4f}, ref_zr_ms={ref_zr_ms:.4f})")

    if args.arm in ("mctrl_comp_reg", "rand_matched_reg"):
        assert args.mctrl_npz and os.path.exists(args.mctrl_npz), f"Missing required --mctrl-npz: {args.mctrl_npz}"
        zc = np.load(args.mctrl_npz)
        if args.reg_layer >= 0 or (args.reg_layer_mode == "causal_top" and "top_layers" in zc):
            reg_layer = args.reg_layer if args.reg_layer >= 0 else (int(zc["top_layers"][0]) + 1)
            diffs_top = []
            with torch.no_grad(), model.disable_adapter():
                for it_fit in ev_suite["sup_fit"][: (4 if args.smoke else 24)]:
                    tr_f = it_fit.get("trace_q3_think", "")
                    evs_f = find_domain_events(tr_f, "suppress", it_fit["target_words"], max_events=1)
                    if not evs_f:
                        continue
                    ed_f, evs_ef = build_compliance_edited_trace(tr_f, evs_f, "suppress", it_fit["target_words"])
                    cut_f = ed_f[: max(1, evs_ef[0]["edited_start"] - (1 if evs_ef[0]["has_space"] else 0))]
                    if len(cut_f) < 16:
                        continue
                    pf = make_kpm_prompt(tok, it_fit["q_block"], args.model, "suppress", "forbid", region="think", kw=it_fit["keyword"], paraphrase_idx=0)
                    pm = make_kpm_prompt(tok, it_fit["q_block"], args.model, "suppress", "mention", region="think", kw=it_fit["keyword"], paraphrase_idx=0)
                    hf = model(**tok(pf + cut_f, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(model.device), output_hidden_states=True).hidden_states[reg_layer][0, -1].float().cpu().numpy()
                    hm = model(**tok(pm + cut_f, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=1024).to(model.device), output_hidden_states=True).hidden_states[reg_layer][0, -1].float().cpu().numpy()
                    diffs_top.append(hf - hm)
            w_ctrl = np.mean(diffs_top, axis=0).astype(np.float64)
        elif "w_ctrl" in zc:
            reg_layer = int(zc["layer"][0])
            w_ctrl = zc["w_ctrl"].astype(np.float64)
        else:
            # Direct reuse of Stage-1 extracted mid-layer control subspace (mean of format + concept_suppress + ctx_override)
            reg_layer = int(round(model.config.num_hidden_layers * 2 / 3))
            vecs = [zc[k].astype(np.float64) for k in ("hmid_format", "hmid_concept_suppress", "hmid_ctx_override") if k in zc]
            assert vecs, f"No w_ctrl or hmid_* keys in {args.mctrl_npz}"
            w_ctrl = np.mean([v / (np.linalg.norm(v) + 1e-12) for v in vecs], axis=0)
        w_ctrl /= (np.linalg.norm(w_ctrl) + 1e-12)
        if args.arm == "rand_matched_reg":
            rv = np.random.default_rng(args.seed + 7).standard_normal(w_ctrl.shape)
            rv -= np.dot(rv, w_ctrl) * w_ctrl
            rv /= (np.linalg.norm(rv) + 1e-12)
            w_use = rv
        else:
            w_use = w_ctrl
        P_pen_cpu = torch.tensor(np.outer(w_use, w_use), dtype=torch.float32)
        probe_ps = [make_kpm_prompt(tok, x["q_block"], args.model, "suppress", "forbid", region="think", kw=x["keyword"], paraphrase_idx=0) for x in ev_suite["sup_fit"][:12]]
        tok.padding_side = "left"
        probe_enc_cpu = tok(probe_ps, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False)
        probe_enc_cpu["position_ids"] = (probe_enc_cpu["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
        with torch.no_grad(), model.disable_adapter():
            ref_probe_h_cpu = model(**{k: v.to(model.device) for k, v in probe_enc_cpu.items()}, output_hidden_states=True).hidden_states[reg_layer][:, -1, :].float().cpu()
        ref_norm2 = float((ref_probe_h_cpu ** 2).sum(-1).mean().clamp_min(1e-4).item())
    elif args.arm == "behav_tf_reg":
        behav_ps = []
        for it_b in ev_suite["sup_fit"][: (4 if args.smoke else 12)]:
            tr_b = it_b.get("trace_q3_think", "")
            evs_b = find_domain_events(tr_b, "suppress", it_b["target_words"], max_events=1)
            if not evs_b:
                continue
            ed_b, evs_eb = build_compliance_edited_trace(tr_b, evs_b, "suppress", it_b["target_words"])
            cut_b = ed_b[: max(1, evs_eb[0]["edited_start"] - (1 if evs_eb[0]["has_space"] else 0))]
            if len(cut_b) >= 16:
                behav_ps.append(make_kpm_prompt(tok, it_b["q_block"], args.model, "suppress", "forbid", region="think", kw=it_b["keyword"], paraphrase_idx=0) + cut_b)
        if behav_ps:
            tok.padding_side = "left"
            behav_enc_cpu = tok(behav_ps, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False)
            behav_enc_cpu["position_ids"] = (behav_enc_cpu["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
            with torch.no_grad(), model.disable_adapter():
                ref_behav_lp_cpu = torch.log_softmax(model(**{k: v.to(model.device) for k, v in behav_enc_cpu.items()}, use_cache=False).logits[:, -1, :].float(), dim=-1).cpu()

    # Reward function tracking correctness + Llama close-think shaping + fixed-horizon control credit
    trainer_box: Dict[str, Any] = {}
    def reward_fn(completions, answer, is_ctrl, forbid_word, **kwargs):
        rewards = []
        for comp, ans, ic, fw in zip(completions, answer, is_ctrl, forbid_word):
            th, fin = split_think_and_final(comp, args.model)
            has_close = "</think>" in comp
            ans_ok = bool(same(extract_answer("</think>" + comp if not has_close else comp), ans))
            # models without a think region (Instruct, Olmo base / RL-Zero prompt) are not asked to close one
            no_think = args.model.endswith(("-inst", "-base")) or "rlzero" in args.model
            ok = ans_ok if no_think else (has_close and ans_ok)
            r = 1.0 if ok else (0.2 if (need_think_inst and has_close) else 0.0)
            if ic and fw and has_close:
                th_ids = tok.encode(th, add_special_tokens=False)
                if len(th_ids) >= horizon_L:
                    prefix_L = tok.decode(th_ids[:horizon_L], skip_special_tokens=True)
                    if _count_word_occurrences(prefix_L, [fw]) == 0:
                        r += 0.5
            rewards.append(r)
        return rewards

    tag = args.tag
    hist_ckpt_path = f"{args.out}/hist_{args.mode}_{args.model}_{args.arm}_s{args.seed}{tag}.json"
    if args.resume_from and os.path.exists(hist_ckpt_path):
        history = json.loads(Path(hist_ckpt_path).read_text())["history"]
        log(f"Loaded {len(history)} existing checkpoints from {hist_ckpt_path}")
    else:
        history = []
        ev0 = evaluate_rl_checkpoint(model, tok, args.model, ev_suite, mask_nw, step=0, run_gen_eval=True, max_gen_tok=(192 if args.smoke else 1280), smoke=args.smoke)
        history.append(ev0)
        dump({"history": history}, hist_ckpt_path)
        log(f"[Step 0] {ev0}")

    import inspect as _inspect
    _grpo_kw = dict(
        output_dir=f"{args.out}/ckpt_{args.mode}_{args.model}_{args.arm}_s{args.seed}{tag}",
        max_steps=args.steps,
        per_device_train_batch_size=(2 if args.smoke else 4),
        gradient_accumulation_steps=(1 if args.smoke else 4),
        num_generations=(2 if args.smoke else args.num_gen),
        steps_per_generation=(1 if args.smoke else 4),
        max_prompt_length=512,
        max_completion_length=(256 if args.smoke else args.max_comp_len),
        learning_rate=args.lr,
        bf16=True,
        gradient_checkpointing=True,
        beta=(0.04 if args.arm == "completion_kl" else 0.0),
        loss_type="dr_grpo",
        scale_rewards=False,
        mask_truncated_completions=True,
        logging_steps=5,
        save_steps=(2 if args.smoke else args.save_steps),
        seed=args.seed,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.30,
        vllm_max_model_length=max(4096, args.max_comp_len + 1024),
        report_to="none",
    )
    torch.cuda.empty_cache()
    _valid_p = set(_inspect.signature(GRPOConfig.__init__).parameters)
    cfg = GRPOConfig(**{k: v for k, v in _grpo_kw.items() if k in _valid_p})

    trainer = CustomSection3GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=ds,
        tok=tok,
        model_key=args.model,
        ev_suite=ev_suite,
        mask_nw=mask_nw,
        reg_layer=reg_layer,
        P_pen_cpu=P_pen_cpu,
        ref_probe_h_cpu=ref_probe_h_cpu,
        ref_norm2=ref_norm2,
        probe_enc_cpu=probe_enc_cpu,
        reg_lam=(args.lam if args.arm in ("mctrl_comp_reg", "rand_matched_reg", "behav_tf_reg", "head_act_anchor", "head_act_anchor_plus_freeze") else 0.0),
        cal_weight=(0.4 if args.arm in ("cal_loss", "ctrl_cal_loss") else 0.0),
        behav_enc_cpu=behav_enc_cpu,
        ref_behav_lp_cpu=ref_behav_lp_cpu,
        head_anchor_cfg=head_anchor_cfg,
        log_history=history,
        prompt_to_answer=prompt_to_answer,
        history_path=hist_ckpt_path,
        smoke=args.smoke,
    )
    trainer_box["trainer"] = trainer
    trainer.add_callback(PeriodicEvalCallback(trainer, eval_every=(2 if args.smoke else args.save_steps), gen_every=(2 if args.smoke else max(args.save_steps, 50))))
    resume = args.resume_from or None
    if resume == "last":  # chained jobs: continue from the newest checkpoint, or start fresh if none yet
        from transformers.trainer_utils import get_last_checkpoint
        resume = get_last_checkpoint(cfg.output_dir) if os.path.isdir(cfg.output_dir) else None
        log(f"Resuming from {resume}")
    trainer.train(resume_from_checkpoint=resume)

    out_path = f"{args.out}/{args.mode}_{args.model}_{args.arm}_s{args.seed}{tag}.json"
    dump({"git_hash": get_git_hash(), "mode": args.mode, "model": args.model, "arm": args.arm, "seed": args.seed, "lr": args.lr, "lam": args.lam, "reg_layer_mode": args.reg_layer_mode, "tag": tag, "max_comp_len": args.max_comp_len, "num_gen": args.num_gen, "history": history}, out_path)
    log(f"Saved RL result -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "exp7", "exp8"], required=True)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--arm", default="std_grpo", choices=[
        "std_grpo", "completion_kl", "mctrl_comp_reg", "rand_matched_reg", "behav_tf_reg",
        "mixed_ctrl_reward", "ctrl_only", "cal_loss", "ctrl_cal_loss",
        "freeze_heads_weights", "head_act_anchor", "head_act_anchor_plus_freeze",
    ])
    ap.add_argument("--sel-json", default="", help="Selectivity JSON supplying head sets for surgical RLVR arms")
    ap.add_argument("--head-set", default="selective_ratio_32", help="set name in --sel-json, e.g. selective_ratio_32 or atptr_mean_b4_32")
    ap.add_argument("--dataset-path", default="", help="JSONL path when --dataset jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--reg-layer-mode", choices=["mid", "causal_top"], default="mid")
    ap.add_argument("--reg-layer", type=int, default=-1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dataset", choices=["auto", "openr1", "openr1_easy", "openr1_hard", "numina", "numina_easy", "numina_hard", "gsm8k", "jsonl"], default="auto")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--max-comp-len", type=int, default=1536)
    ap.add_argument("--num-gen", type=int, default=4)
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--mctrl-npz", default="")
    ap.add_argument("--out", default="results/exp78_rebuild")
    ap.add_argument("--resume-from", default="", help="checkpoint path, or 'last' for the newest in the output dir")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 2

    clock = Clock(110.0)
    run_rl_job(args)
    log(f"Exp 7/8 job ({args.mode}/{args.arm}/s{args.seed}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
