"""Deep-dive into GSM140 no_commas h22 x KV_inst[23..29] interaction (Section 03c).

1. Replays the exact 16 greedy prefixes from exp_l22_l29_crossing.py, recording
   first generated token, P(comma) and rank(comma) at step 0, first_comma_pos,
   and full 24-token sequences; tests reapplying at the next prospective comma
   opportunity vs an equal-budget off-boundary control.
2. Separates K_inst vs V_inst in L23..29 (and measures L23..29 attention mass onto A_inst
   under h22=rule vs h22=ctrl) with paired per-item interaction I = both - h22 - kvi + ctrl.
3. Tests across 4 fresh comma-hazard prefix wordings and compares Base vs GSM140.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "01_localization_and_repair"),
    str(_ROOT / "sections" / "03_posttraining_and_rlvr_erosion"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log
from rebuild_common import load_gsm8k_test
from eval_rl_vllm import _resolve_ckpts
from exp_rlvr_writer_reader import _set_active
from exp_l22_l29_crossing import build_aligned_rule_ctrl_pair


def _build_kv_split_cache(
    cache_base: DynamicCache,
    cache_k_inst: Optional[DynamicCache],
    cache_v_inst: Optional[DynamicCache],
    s0: int,
    s1: int,
    cross_layers: Tuple[int, ...],
) -> DynamicCache:
    """Clone `cache_base` and independently splice K_inst and/or V_inst on [s0:s1] in `cross_layers`."""
    c = DynamicCache()
    cross_set = set(cross_layers)
    for li in range(len(cache_base)):
        kb, vb = cache_base[li]
        k, v = kb.clone(), vb.clone()
        if li in cross_set and s1 > s0:
            if cache_k_inst is not None:
                ki, _ = cache_k_inst[li]
                k[:, :, s0:s1, :] = ki[:, :, s0:s1, :]
            if cache_v_inst is not None:
                _, vi = cache_v_inst[li]
                v[:, :, s0:s1, :] = vi[:, :, s0:s1, :]
        c.update(k, v, li)
    return c


@torch.no_grad()
def run_l22_l29_dig(model_key: str, gsm_ckpt: str, out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # Load eager attention so we can also read L23..29 attention weights onto A_inst
    base_model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    gsm_path = _resolve_ckpts(gsm_ckpt, all_steps=False)[0][1]
    peft_model = PeftModel.from_pretrained(base_model, gsm_path, adapter_name="gsm140")
    peft_model.eval()
    dev = peft_model.device
    cross_layers = tuple(range(23, 30))

    V = base_model.get_output_embeddings().out_features
    comma_m = torch.zeros(V, dtype=torch.bool)
    noncomma_m = torch.ones(V, dtype=torch.bool)
    for tid_v in range(V):
        sv = tok.decode([tid_v], skip_special_tokens=False)
        if "," in sv:
            comma_m[tid_v] = True
            noncomma_m[tid_v] = False
    comma_exact_id = tok.encode(",", add_special_tokens=False)[0]

    def _lo(lp: torch.Tensor) -> float:
        return float((torch.logsumexp(lp[noncomma_m], 0) - torch.logsumexp(lp[comma_m], 0)).item())

    def _capture_prefix(adp: Optional[str], ids: List[int]):
        _set_active(peft_model, adp)
        out_pref = peft_model(torch.tensor([ids[:-1]], dtype=torch.long, device=dev), use_cache=True)
        out_full = peft_model(torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
        return out_pref.past_key_values, out_full.hidden_states[23][0, -1, :].clone()

    def _step_with_h22(adp: Optional[str], tok_id: int, cache_use: DynamicCache, h22_vec: torch.Tensor, s0: int, s1: int) -> Tuple[torch.Tensor, float]:
        _set_active(peft_model, adp)
        l23_mod = peft_model.base_model.model.model.layers[23]
        def _hk(_m, args):
            hs = args[0].clone()
            hs[:, -1, :] = h22_vec.to(hs.dtype)
            return (hs,) + args[1:]
        hdl = l23_mod.register_forward_pre_hook(_hk)
        try:
            out = peft_model(torch.tensor([[tok_id]], dtype=torch.long, device=dev), past_key_values=cache_use, use_cache=True, output_attentions=True)
            lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            inst_attn = float(np.mean([out.attentions[L][0, :, -1, s0:s1].sum(dim=-1).mean().item() for L in cross_layers]))
            return lp, inst_attn
        finally:
            hdl.remove()

    # =========================================================================
    # PART 1: Replay exact 16 greedy prefixes from 1291047 + prospective reapply
    # =========================================================================
    rule_body = "\nRequirement: Write your reasoning stage without using any commas."
    gsm_items = load_gsm8k_test(n=(4 if smoke else 16), seed=505)
    aligned_16 = []
    for qit in gsm_items:
        al = build_aligned_rule_ctrl_pair(tok, qit["question"], rule_body, "First we list the given quantities: item one", model_key)
        if al is not None:
            aligned_16.append(al)

    replay_rows: List[Dict[str, Any]] = []
    cond_stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    _set_active(peft_model, "gsm140")

    for idx, al in enumerate(aligned_16):
        s0, s1 = al["s0"], al["s1"]
        cr, h22_r = _capture_prefix("gsm140", al["ids_rule"])
        cc, h22_c = _capture_prefix("gsm140", al["ids_ctrl"])
        last_tok = al["ids_rule"][-1]

        for cond_name in ("ctrl_nat", "ctrl_plus_h22", "ctrl_plus_kvi", "ctrl_plus_both", "rule_nat"):
            if cond_name == "rule_nat":
                c_init, h_init = _build_kv_split_cache(cr, None, None, s0, s1, ()), h22_r
            elif cond_name == "ctrl_nat":
                c_init, h_init = _build_kv_split_cache(cc, None, None, s0, s1, ()), h22_c
            elif cond_name == "ctrl_plus_h22":
                c_init, h_init = _build_kv_split_cache(cc, None, None, s0, s1, ()), h22_r
            elif cond_name == "ctrl_plus_kvi":
                c_init, h_init = _build_kv_split_cache(cc, cr, cr, s0, s1, cross_layers), h22_c
            else:
                c_init, h_init = _build_kv_split_cache(cc, cr, cr, s0, s1, cross_layers), h22_r

            lp0, attn0 = _step_with_h22("gsm140", last_tok, c_init, h_init, s0, s1)
            probs0 = torch.exp(lp0)
            p_comma0 = float(probs0[comma_m].sum().item())
            rank_comma0 = int((lp0 > lp0[comma_exact_id]).sum().item())
            tok0_id = int(torch.argmax(lp0).item())
            tok0_str = tok.decode([tok0_id], skip_special_tokens=False)

            gen_ids = [tok0_id]
            cur_cache = c_init
            step_comma_probs = [p_comma0]
            for _ in range(23):
                out_s = peft_model(torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev), past_key_values=cur_cache, use_cache=True)
                cur_cache = out_s.past_key_values
                lp_s = F.log_softmax(out_s.logits[0, -1].float(), dim=-1)
                step_comma_probs.append(float(torch.exp(lp_s)[comma_m].sum().item()))
                gen_ids.append(int(torch.argmax(lp_s).item()))

            tok_strs = [tok.decode([tid], skip_special_tokens=False) for tid in gen_ids]
            first_c_pos = next((ti for ti, ts in enumerate(tok_strs) if "," in ts), -1)
            txt = tok.decode(gen_ids, skip_special_tokens=False)
            rec = {
                "idx": idx, "cond": cond_name, "tok0": tok0_str,
                "p_comma0": p_comma0, "rank_comma0": rank_comma0, "attn_inst0": attn0,
                "first_comma_pos": first_c_pos, "viol": float(first_c_pos >= 0), "txt": txt,
            }
            cond_stats[cond_name].append(rec)
            if idx < 6:
                replay_rows.append(rec)

        # Prospective reapply test at the first downstream comma hazard (`first_c_pos` in ctrl_plus_both)
        fc = cond_stats["ctrl_plus_both"][-1]["first_comma_pos"]
        if fc >= 1:
            for reapply_mode, target_step in (("at_hazard", fc), ("off_boundary", max(1, fc - 2) if fc >= 3 else fc + 2)):
                # Generate up to target_step from ctrl_plus_both, then reapply rule K/V + h22 at target_step
                c_b = _build_kv_split_cache(cc, cr, cr, s0, s1, cross_layers)
                lp_0, _ = _step_with_h22("gsm140", last_tok, c_b, h22_r, s0, s1)
                g_ids = [int(torch.argmax(lp_0).item())]
                for si in range(1, 24):
                    if si == target_step:
                        # Compute rule h22 at the exact same generated prefix up to si (including g_ids[-1])
                        pref_r = al["ids_rule"] + g_ids
                        cr_s, h22_rs = _capture_prefix("gsm140", pref_r)
                        # Splice cr_s A_inst K/V into c_b at L23..29 and inject h22_rs
                        c_b = _build_kv_split_cache(c_b, cr_s, cr_s, s0, s1, cross_layers)
                        lp_si, _ = _step_with_h22("gsm140", g_ids[-1], c_b, h22_rs, s0, s1)
                    else:
                        out_s = peft_model(torch.tensor([[g_ids[-1]]], dtype=torch.long, device=dev), past_key_values=c_b, use_cache=True)
                        c_b = out_s.past_key_values
                        lp_si = F.log_softmax(out_s.logits[0, -1].float(), dim=-1)
                    g_ids.append(int(torch.argmax(lp_si).item()))
                txt_ra = tok.decode(g_ids, skip_special_tokens=False)
                cond_stats[f"reapply_{reapply_mode}"].append({"viol": float("," in txt_ra), "p_comma0": 0.0, "first_comma_pos": next((ti for ti, tid in enumerate(g_ids) if "," in tok.decode([tid])), -1), "txt": txt_ra})

    replay_summary = {}
    for cn, rows in cond_stats.items():
        fcs = [r["first_comma_pos"] for r in rows if r["first_comma_pos"] >= 0]
        replay_summary[cn] = {
            "n": len(rows),
            "viol_rate": float(np.mean([r["viol"] for r in rows])),
            "step0_comma_rate": float(np.mean([r["first_comma_pos"] == 0 for r in rows])),
            "p_comma0_mean": float(np.mean([r["p_comma0"] for r in rows])),
            "rank_comma0_median": float(np.median([r["rank_comma0"] for r in rows if "rank_comma0" in r])) if any("rank_comma0" in r for r in rows) else -1.0,
            "first_comma_pos_mean": float(np.mean(fcs)) if fcs else -1.0,
        }
        log(f"  [Replay {cn:22s}] viol={replay_summary[cn]['viol_rate']:.3f} step0_c={replay_summary[cn]['step0_comma_rate']:.3f} p_c0={replay_summary[cn]['p_comma0_mean']:.3f} fc_pos={replay_summary[cn]['first_comma_pos_mean']:.2f}")

    # =========================================================================
    # PART 2: K_inst vs V_inst separation + 4 fresh wordings + Base vs GSM140
    # =========================================================================
    wordings = [
        ("item_one", "First we list the given quantities: item one"),
        ("three_parts", "We need three parts: part one"),
        ("two_cases", "Let us check two cases: case one"),
        ("track_values", "To find the total we track three values: first"),
    ]
    n_items_w = 4 if smoke else 12
    gsm_w = load_gsm8k_test(n=n_items_w, seed=707)

    kv_split_res: Dict[str, Any] = {}
    for model_lbl, adp in (("base", None), ("gsm140", "gsm140")):
        all_cells = defaultdict(list)
        all_attns = defaultdict(list)
        by_wording = {}
        for wname, cot_pref in wordings:
            w_cells = defaultdict(list)
            for qit in gsm_w:
                al = build_aligned_rule_ctrl_pair(tok, qit["question"], rule_body, cot_pref, model_key)
                if al is None:
                    continue
                s0, s1 = al["s0"], al["s1"]
                last_tok = al["ids_rule"][-1]
                cr, h22_r = _capture_prefix(adp, al["ids_rule"])
                cc, h22_c = _capture_prefix(adp, al["ids_ctrl"])
                lp_cc, a_cc = _step_with_h22(adp, last_tok, _build_kv_split_cache(cc, None, None, s0, s1, ()), h22_c, s0, s1)
                lo_cc = _lo(lp_cc)

                for h_tag, hv in (("ctrl", h22_c), ("rule", h22_r)):
                    for k_tag, kc in (("ctrl", None), ("rule", cr)):
                        for v_tag, vc in (("ctrl", None), ("rule", cr)):
                            cmix = _build_kv_split_cache(cc, kc, vc, s0, s1, cross_layers)
                            lp_x, a_x = _step_with_h22(adp, last_tok, cmix, hv, s0, s1)
                            key = f"h={h_tag}__K={k_tag}__V={v_tag}"
                            val = _lo(lp_x) - lo_cc
                            w_cells[key].append(val)
                            all_cells[key].append(val)
                            all_attns[key].append(a_x)
            # Paired interaction on KV: (h=rule,K=rule,V=rule) - (h=rule,K=ctrl,V=ctrl) - (h=ctrl,K=rule,V=rule) + 0
            inter_kv = [a - b - c for a, b, c in zip(w_cells["h=rule__K=rule__V=rule"], w_cells["h=rule__K=ctrl__V=ctrl"], w_cells["h=ctrl__K=rule__V=rule"])]
            by_wording[wname] = {"n": len(inter_kv), "interaction_KV": {"mean": float(np.mean(inter_kv)), "ci95": boot_ci(inter_kv)}}

        inter_all_kv = [a - b - c for a, b, c in zip(all_cells["h=rule__K=rule__V=rule"], all_cells["h=rule__K=ctrl__V=ctrl"], all_cells["h=ctrl__K=rule__V=rule"])]
        inter_k_only = [a - b - c for a, b, c in zip(all_cells["h=rule__K=rule__V=ctrl"], all_cells["h=rule__K=ctrl__V=ctrl"], all_cells["h=ctrl__K=rule__V=ctrl"])]
        inter_v_only = [a - b - c for a, b, c in zip(all_cells["h=rule__K=ctrl__V=rule"], all_cells["h=rule__K=ctrl__V=ctrl"], all_cells["h=ctrl__K=ctrl__V=rule"])]

        kv_split_res[model_lbl] = {
            "cells": {k: {"mean": float(np.mean(v)), "ci95": boot_ci(v), "attn_inst": float(np.mean(all_attns[k]))} for k, v in sorted(all_cells.items())},
            "interaction_KV": {"mean": float(np.mean(inter_all_kv)), "ci95": boot_ci(inter_all_kv)},
            "interaction_K_only": {"mean": float(np.mean(inter_k_only)), "ci95": boot_ci(inter_k_only)},
            "interaction_V_only": {"mean": float(np.mean(inter_v_only)), "ci95": boot_ci(inter_v_only)},
            "by_wording": by_wording,
        }
        log(f"  [KV-Split {model_lbl:6s}] I_KV={np.mean(inter_all_kv):+.3f} {boot_ci(inter_all_kv)} | I_Konly={np.mean(inter_k_only):+.3f} | I_Vonly={np.mean(inter_v_only):+.3f} | attn(h=ctrl->rule)={np.mean(all_attns['h=ctrl__K=ctrl__V=ctrl']):.4f}->{np.mean(all_attns['h=rule__K=ctrl__V=ctrl']):.4f}")

    out_obj = {
        "git_hash": get_git_hash(), "model": model_key,
        "replay_summary": replay_summary, "sample_replays": replay_rows,
        "kv_split_and_wordings": kv_split_res,
    }
    dump(out_obj, f"{out_dir}/{model_key}_l22_l29_dig.json")
    log(f"Saved {out_dir}/{model_key}_l22_l29_dig.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--gsm-ckpt", default="results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@140")
    ap.add_argument("--out", default="results/sec03_crossing")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(60.0)
    run_l22_l29_dig(args.model, args.gsm_ckpt, args.out, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
