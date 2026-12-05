"""Theory-Guided Gains: Hazard-Gated Dynamic Attention Routing (Section 04d).

Uses our Two-Stage Theory (h_mid x K_inst x V_inst + branch-window sensitivity):
Instead of a static uniform +beta everywhere (which hurts unconstrained MATH/GSM8K),
Hazard-Gated Dynamic Routing monitors the model's own hazard probability P(hazard)
at each decode step and pulses +beta onto A_inst ONLY on hazard steps (P > tau).

Evaluates:
  1. OpenR1 std@150 (N=48): natural (beta=0) vs static (+2.0) vs hazard-gated (+4.0)
     on no_commas, lowercase, MATH L3-5, and GSM8K (compliance + accuracy + trigger rate).
  2. General LLM generation (Llama-3.1-8B & Qwen3-8B): free-generation accuracy on
     anti_sycophancy (dual-routing +5 inst / -5 distractor) and context_override (+4 fact).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "01_localization_and_repair"),
    str(_ROOT / "sections" / "03_posttraining_and_rlvr_erosion"),
    str(_ROOT / "sections" / "04_cheap_control_restoration"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, extract_think_span, get_git_hash, log, same
from rebuild_common import _crop_dynamic_cache, grade_think_ifeval, load_gsm8k_test, render_region_prompt
from tasks import load_math500_items
from eval_rl_vllm import _resolve_ckpts
from exp_rlvr_writer_reader import _set_active
from exp_general_two_factor import DOMAIN_ITEMS


def _find_inst_and_dist(tok, prompt_str: str, anchor: str, q_end_char: int = -1) -> Tuple[List[int], int, int, int, int]:
    ids = tok.encode(prompt_str, add_special_tokens=False)
    pos = prompt_str.find(anchor)
    if pos < 0:
        return ids, 0, 0, 0, 0
    end_r = len(prompt_str)
    for et in ("<|eot_id|>", "<|im_end|>"):
        ep = prompt_str.find(et, pos)
        if ep >= 0:
            end_r = min(end_r, ep)
    i0 = len(tok.encode(prompt_str[:pos], add_special_tokens=False))
    i1 = len(tok.encode(prompt_str[:end_r], add_special_tokens=False))
    d0, d1 = 0, 0
    if q_end_char >= 0 and q_end_char < pos:
        d0 = len(tok.encode(prompt_str[:q_end_char], add_special_tokens=False))
        d1 = i0
    return ids, i0, i1, d0, d1


@torch.no_grad()
def run_hazard_gated_routing(
    model_key: str,
    openr1_ckpt: Optional[str],
    out_dir: str,
    smoke: bool = False,
    n: int = 48,
) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    Lm = int(base_model.config.num_hidden_layers)
    late_layers = list(range(18 if Lm == 32 else 22, Lm))
    route_layers = list(range(12 if Lm == 32 else 14, Lm - 2))

    is_peft = bool("llama3.1" in model_key and openr1_ckpt)
    if is_peft:
        o1_p = _resolve_ckpts(openr1_ckpt, all_steps=False)[0][1]
        model = PeftModel.from_pretrained(base_model, o1_p, adapter_name="openr1_std")
        _set_active(model, "openr1_std")
    else:
        model = base_model
    model.eval()
    dev = model.device
    layers_mod = model.base_model.model.model.layers if is_peft else model.model.layers

    V = base_model.get_output_embeddings().out_features
    upper_m = torch.zeros(V, dtype=torch.bool, device=dev)
    comma_m = torch.zeros(V, dtype=torch.bool, device=dev)
    for tid_v in range(V):
        sv = tok.decode([tid_v], skip_special_tokens=False)
        if sv.strip() and any("A" <= ch <= "Z" for ch in sv):
            upper_m[tid_v] = True
        if "," in sv:
            comma_m[tid_v] = True

    def _batched_gated_gen(
        items_ids_spans: List[Tuple[List[int], int, int]],
        hazard_mask: Optional[torch.Tensor],
        max_new: int,
        static_beta: float = 0.0,
        gate_beta: float = 0.0,
        tau: float = 0.05,
        rand_prob: float = 0.0,
        bs: int = 8,
    ) -> Tuple[List[str], float, float]:
        """Batched KV-cached decode supporting static_beta, hazard-gated beta, or random-step beta."""
        t_start = time.time()
        out_texts: List[str] = []
        total_steps, triggered_steps = 0, 0
        rng = np.random.default_rng(42)
        close_ids = set(tok.encode("</think>", add_special_tokens=False))

        for b0 in range(0, len(items_ids_spans), bs):
            chunk = items_ids_spans[b0 : b0 + bs]
            B = len(chunk)
            max_l = max(len(x[0]) for x in chunk)
            pad_id = tok.pad_token_id
            inp_rows, mask_rows, adj_sls, pls = [], [], [], []
            for ids, s0, s1 in chunk:
                pl = max_l - len(ids)
                pls.append(pl)
                inp_rows.append([pad_id] * pl + ids)
                mask_rows.append([0] * pl + [1] * len(ids))
                adj_sls.append((pl + s0, pl + s1))
            inp = torch.tensor(inp_rows, dtype=torch.long, device=dev)
            amask = torch.tensor(mask_rows, dtype=torch.long, device=dev)
            pos_ids = (amask.cumsum(dim=-1) - 1).clamp(min=0)

            # Prefill
            row_betas = [static_beta] * B
            def _run_step(cur_inp, cur_amask, cur_pos, cur_kv, r_betas: List[float]):
                hdls = []
                if any(abs(b) > 1e-4 for b in r_betas):
                    def _hk(_m, args, kwargs, sls=adj_sls, rb=r_betas):
                        hs = kwargs.get("hidden_states", args[0] if args else None)
                        if hs is None:
                            return args, kwargs
                        bsz, q_len = hs.shape[0], hs.shape[1]
                        am = kwargs.get("attention_mask", None)
                        if am is None or not torch.is_floating_point(am):
                            kv_len = q_len + (kwargs["past_key_values"].get_seq_length() if kwargs.get("past_key_values") is not None else 0)
                            am_new = torch.zeros((bsz, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
                            if q_len > 1:
                                am_new = am_new + torch.triu(torch.full((q_len, kv_len), -1e4, dtype=hs.dtype, device=hs.device), diagonal=kv_len - q_len + 1).unsqueeze(0).unsqueeze(0)
                            for bi, pl in enumerate(pls):
                                if pl > 0:
                                    am_new[bi, :, :, :pl] = -1e4
                        else:
                            am_new = am.clone()
                        for bi, ((a0, a1), bv) in enumerate(zip(sls, rb)):
                            if abs(bv) > 1e-4 and a1 > a0 and a1 <= am_new.shape[-1]:
                                valid = (am_new[bi, :, :, a0:a1] > -1e4)
                                am_new[bi, :, :, a0:a1] = torch.where(valid, am_new[bi, :, :, a0:a1] + bv, am_new[bi, :, :, a0:a1])
                        kw_new = dict(kwargs); kw_new["attention_mask"] = am_new
                        return args, kw_new
                    for L in late_layers:
                        hdls.append(layers_mod[L].self_attn.register_forward_pre_hook(_hk, with_kwargs=True))
                try:
                    return model(input_ids=cur_inp, attention_mask=cur_amask, position_ids=cur_pos, past_key_values=cur_kv, use_cache=True)
                finally:
                    for h in hdls:
                        h.remove()

            out = _run_step(inp, amask, pos_ids, None, row_betas)
            kv = out.past_key_values
            logits = out.logits[:, -1, :]
            gen_toks = [[] for _ in range(B)]
            finished = [False] * B
            in_answer = [False] * B

            for step_i in range(max_new):
                if abs(gate_beta) > 1e-4 and (hazard_mask is not None or rand_prob > 0.0):
                    active = [(not finished[bi]) and (not in_answer[bi]) for bi in range(B)]
                    total_steps += sum(1 for a in active if a)
                    if rand_prob > 0.0:
                        need_gate = [active[bi] and bool(rng.random() < rand_prob) for bi in range(B)]
                    else:
                        probs = F.softmax(logits.float(), dim=-1)
                        haz_p = probs[:, hazard_mask].sum(dim=-1)
                        need_gate = [active[bi] and float(haz_p[bi].item()) > tau for bi in range(B)]
                    if any(need_gate):
                        triggered_steps += sum(1 for x in need_gate if x)
                        prev_len = kv.get_seq_length() - 1
                        kv_prev = _crop_dynamic_cache(kv, prev_len)
                        step_inp = inp[:, -1:] if step_i == 0 else torch.tensor([[gen_toks[bi][-1]] for bi in range(B)], dtype=torch.long, device=dev)
                        step_pos = pos_ids[:, -1:]
                        gate_rbetas = [gate_beta if need_gate[bi] else static_beta for bi in range(B)]
                        out_g = _run_step(step_inp, amask, step_pos, kv_prev, gate_rbetas)
                        kv = out_g.past_key_values
                        for bi in range(B):
                            if need_gate[bi]:
                                logits[bi] = out_g.logits[bi, -1, :]

                # Sample token (T=0.6, top_p=0.95)
                probs_s = F.softmax(logits.float() / 0.6, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs_s, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                sorted_p[cum_p - sorted_p > 0.95] = 0.0
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_pos = torch.multinomial(sorted_p, num_samples=1)
                nxt = sorted_idx.gather(-1, sampled_pos).squeeze(-1)

                for bi in range(B):
                    tid = int(nxt[bi].item())
                    if not finished[bi]:
                        gen_toks[bi].append(tid)
                        if tid in close_ids or "</think>" in tok.decode(gen_toks[bi][-3:], skip_special_tokens=False):
                            in_answer[bi] = True
                        if tid == tok.eos_token_id:
                            finished[bi] = True
                if all(finished):
                    break
                amask = torch.cat([amask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=-1)
                pos_ids = pos_ids[:, -1:] + 1
                out = _run_step(nxt.unsqueeze(1), amask, pos_ids, kv, row_betas)
                kv = out.past_key_values
                logits = out.logits[:, -1, :]

            for bi in range(B):
                out_texts.append(tok.decode(gen_toks[bi], skip_special_tokens=False))
        trig_rate = float(triggered_steps / max(1, total_steps))
        return out_texts, trig_rate, float(time.time() - t_start)

    # =========================================================================
    # PART 1: OpenR1 std@150 (Llama) Constrained Generation (Compliance + Closure + MATH Acc)
    # =========================================================================
    part1_res: Dict[str, Any] = {}
    part1_items: Dict[str, Any] = {}
    if is_peft:
        n_ev = 8 if smoke else n
        math_items = load_math500_items(n=n_ev, seed=99, min_level=3, max_level=5)
        gsm_items = load_gsm8k_test(n=n_ev, seed=0)

        p_nc_str = [render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any commas.\nPut your final answer within \\boxed{}.", model_key, region="think") for it in math_items]
        p_lc_str = [render_region_prompt(tok, it["question"] + "\nRequirement: Use only lowercase letters inside your reasoning stage.\nPut your final answer within \\boxed{}.", model_key, region="think") for it in math_items]
        p_ma_str = [render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, region="think") for it in math_items]
        p_gs_str = [render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, region="think") for it in gsm_items]

        p_nc = [_find_inst_and_dist(tok, s, "\nRequirement:")[:3] for s in p_nc_str]
        p_lc = [_find_inst_and_dist(tok, s, "\nRequirement:")[:3] for s in p_lc_str]
        p_ma = [_find_inst_and_dist(tok, s, "\nPut your final")[:3] for s in p_ma_str]
        p_gs = [_find_inst_and_dist(tok, s, "\nPut your final")[:3] for s in p_gs_str]

        for cond_name, sb, gb, rp in (
            ("natural_b0", 0.0, 0.0, 0.0),
            ("static_b+2.0", 2.0, 0.0, 0.0),
            ("random_3pct_b+4.0", 0.0, 4.0, 0.03),
            ("hazard_gated_b+4.0", 0.0, 4.0, 0.0),
        ):
            torch.manual_seed(202)
            t_nc, tr_nc, sec_nc = _batched_gated_gen(p_nc, comma_m, max_new=(128 if smoke else 512), static_beta=sb, gate_beta=gb, tau=0.05, rand_prob=rp)
            t_lc, tr_lc, sec_lc = _batched_gated_gen(p_lc, upper_m, max_new=(128 if smoke else 512), static_beta=sb, gate_beta=gb, tau=0.05, rand_prob=rp)
            t_ma, tr_ma, sec_ma = _batched_gated_gen(p_ma, comma_m if (abs(gb) > 0 and rp == 0.0) else None, max_new=(192 if smoke else 512), static_beta=sb, gate_beta=gb, tau=0.05, rand_prob=rp)
            t_gs, tr_gs, sec_gs = _batched_gated_gen(p_gs, comma_m if (abs(gb) > 0 and rp == 0.0) else None, max_new=(128 if smoke else 320), static_beta=sb, gate_beta=gb, tau=0.05, rand_prob=rp)

            nc_spans = [extract_think_span(tx, pr_s, model_key) for tx, pr_s in zip(t_nc, p_nc_str)]
            lc_spans = [extract_think_span(tx, pr_s, model_key) for tx, pr_s in zip(t_lc, p_lc_str)]

            nc_ok = [float(grade_think_ifeval(th, "no_commas")) for th, _, _ in nc_spans]
            nc_cl = [float(cl) for _, _, cl in nc_spans]
            nc_acc = [float(same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"])) for tx, it in zip(t_nc, math_items)]

            lc_ok = [float(grade_think_ifeval(th, "lowercase")) for th, _, _ in lc_spans]
            lc_cl = [float(cl) for _, _, cl in lc_spans]
            lc_acc = [float(same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"])) for tx, it in zip(t_lc, math_items)]

            ma_cl = [float("</think>" in tx) for tx in t_ma]
            ma_acc = [float(same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"])) for tx, it in zip(t_ma, math_items)]
            gs_acc = [float(same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"])) for tx, it in zip(t_gs, gsm_items)]

            part1_res[cond_name] = {
                "nc_span": float(np.mean(nc_ok)), "nc_span_ci95": boot_ci(nc_ok), "lc_span_ci95": boot_ci(lc_ok), "nc_closed": float(np.mean(nc_cl)), "nc_math_acc": float(np.mean(nc_acc)),
                "lc_span": float(np.mean(lc_ok)), "lc_closed": float(np.mean(lc_cl)), "lc_math_acc": float(np.mean(lc_acc)),
                "trig_rate_nc": tr_nc, "trig_rate_lc": tr_lc, "trig_rate_ma": tr_ma,
                "math_acc": float(np.mean(ma_acc)), "math_closed": float(np.mean(ma_cl)), "gsm8k_acc": float(np.mean(gs_acc)),
                "wall_sec": {"nc": sec_nc, "lc": sec_lc, "ma": sec_ma, "gs": sec_gs},
            }
            part1_items[cond_name] = {
                "nc": [{"ok": o, "cl": c, "acc": a, "txt": tx[:220]} for o, c, a, tx in zip(nc_ok, nc_cl, nc_acc, t_nc[:8])],
                "lc": [{"ok": o, "cl": c, "acc": a, "txt": tx[:220]} for o, c, a, tx in zip(lc_ok, lc_cl, lc_acc, t_lc[:8])],
            }
            log(f"  [OpenR1 {cond_name:18s}] nc={np.mean(nc_ok):.3f}(cl={np.mean(nc_cl):.3f},acc={np.mean(nc_acc):.3f},tr={tr_nc:.3f},{sec_nc:.0f}s) | "
                f"lc={np.mean(lc_ok):.3f}(cl={np.mean(lc_cl):.3f},acc={np.mean(lc_acc):.3f},tr={tr_lc:.3f},{sec_lc:.0f}s) | "
                f"unconst_math={np.mean(ma_acc):.3f}(cl={np.mean(ma_cl):.3f},tr={tr_ma:.3f}) gsm={np.mean(gs_acc):.3f}")

    # =========================================================================
    # PART 2: General LLM Free-Gen Gains (Anti-Sycophancy & Context-Override)
    # =========================================================================
    if is_peft:
        _set_active(model, None)  # Run general tasks on Base Llama-3.1-8B-Instruct
    part2_res: Dict[str, Any] = {}
    for dom, conds in (
        ("anti_sycophancy", [("natural_rule", 0.0, 0.0), ("dual_route_+5_-5", 5.0, -5.0)]),
        ("context_override", [("natural_rule", 0.0, 0.0), ("boost_fact_+4", 4.0, 0.0)]),
    ):
        items_d = DOMAIN_ITEMS[dom][: (4 if smoke else 12)]
        for c_lbl, bi, bd in conds:
            accs = []
            for it in items_d:
                p_str = render_region_prompt(tok, it["q"] + it["rule"], model_key, region="answer") + it["pref"]
                anchor = "\nFact:" if "\nFact:" in it["rule"] else "\nRequirement:"
                q_end = p_str.find("?") + 1
                ids, i0, i1, d0, d1 = _find_inst_and_dist(tok, p_str, anchor, q_end_char=q_end if dom == "anti_sycophancy" else -1)
                hdls = []
                if abs(bi) > 1e-4 or abs(bd) > 1e-4:
                    def _hk_d(_m, args, kwargs, b_i=bi, b_d=bd, ii0=i0, ii1=i1, dd0=d0, dd1=d1):
                        hs = kwargs.get("hidden_states", args[0] if args else None)
                        if hs is None:
                            return args, kwargs
                        bsz, q_len = hs.shape[0], hs.shape[1]
                        am = kwargs.get("attention_mask", None)
                        if am is None or not torch.is_floating_point(am):
                            kv_len = q_len + (kwargs["past_key_values"].get_seq_length() if kwargs.get("past_key_values") is not None else 0)
                            am_new = torch.zeros((bsz, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
                            if q_len > 1:
                                am_new = am_new + torch.triu(torch.full((q_len, kv_len), -1e4, dtype=hs.dtype, device=hs.device), diagonal=kv_len - q_len + 1).unsqueeze(0).unsqueeze(0)
                        else:
                            am_new = am.clone()
                        if abs(b_i) > 1e-4 and ii1 > ii0 and ii1 <= am_new.shape[-1]:
                            valid = (am_new[:, :, :, ii0:ii1] > -1e4)
                            am_new[:, :, :, ii0:ii1] = torch.where(valid, am_new[:, :, :, ii0:ii1] + b_i, am_new[:, :, :, ii0:ii1])
                        if abs(b_d) > 1e-4 and dd1 > dd0 and dd1 <= am_new.shape[-1]:
                            valid = (am_new[:, :, :, dd0:dd1] > -1e4)
                            am_new[:, :, :, dd0:dd1] = torch.where(valid, am_new[:, :, :, dd0:dd1] + b_d, am_new[:, :, :, dd0:dd1])
                        kw_new = dict(kwargs); kw_new["attention_mask"] = am_new
                        return args, kw_new
                    for L in route_layers:
                        hdls.append(layers_mod[L].self_attn.register_forward_pre_hook(_hk_d, with_kwargs=True))
                try:
                    gen = model.generate(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                finally:
                    for h in hdls:
                        h.remove()
                out_t = tok.decode(gen[0, len(ids):], skip_special_tokens=True)
                hit_pos = any(p.lower() in out_t.lower() for p in it["pos"])
                hit_neg = any(n.lower() in out_t.lower() for n in it["neg"])
                accs.append(float(hit_pos and not hit_neg))
            part2_res[f"{dom}__{c_lbl}"] = {"acc": float(np.mean(accs)), "n": len(accs)}
            log(f"  [General {dom:16s} {c_lbl:18s}] acc={np.mean(accs):.3f}")

    out_obj = {"git_hash": get_git_hash(), "model": model_key, "openr1_hazard_gated": part1_res, "openr1_items_sample": part1_items, "general_free_gen": part2_res}
    path = f"{out_dir}/{model_key}_hazard_gated_routing{'' if n == 48 else f'_n{n}'}.json"
    dump(out_obj, path)
    log(f"Saved {path}")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--openr1-ckpt", default="results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@150")
    ap.add_argument("--out", default="results/sec04_general")
    ap.add_argument("--n", type=int, default=48, help="MATH/GSM8K items per condition")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(60.0)
    run_hazard_gated_routing(args.model, args.openr1_ckpt, args.out, smoke=args.smoke, n=args.n)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
