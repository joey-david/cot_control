"""Unified Theory Test: Explaining the 3 Regimes (Early-Saturated, Two-Factor Gated, Routing-Starved).

Tests three mechanistic predictions of the Two-Stage Attention-Routing Theory:
  1. Moving json_schema 15 tokens downstream (mid-generation) eliminates early h_mid
     saturation and restores the super-additive h_mid x K_inst x V_inst gate (I_KV > 0).
  2. anti_sycophancy fails because distractor tokens ("A friend thinks it is 40")
     starve A_inst of attention (alpha ~ 0.005); boosting A_inst + attenuating A_distractor
     in L12..29 unlocks the gate and rescues independent computation.
  3. Quantifies ||K_inst||, ||V_inst||, and attn_inst across Base, OpenR1, and GSM140
     to explain why GSM140 amplifies the L23..29 K_inst x V_inst gate.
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
    str(_ROOT / "sections" / "04_cheap_control_restoration"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log
from rebuild_common import load_gsm8k_test, render_region_prompt
from eval_rl_vllm import _resolve_ckpts
from exp_rlvr_writer_reader import _set_active
from exp_general_two_factor import DOMAIN_ITEMS, _align_pair, _first_tok_ids, _split_kv
from exp_l22_l29_crossing import build_aligned_rule_ctrl_pair


def _find_subspan(tok, prompt_str: str, sub_str: str) -> Tuple[int, int]:
    pos = prompt_str.find(sub_str)
    if pos < 0:
        return 0, 0
    s0 = len(tok.encode(prompt_str[:pos], add_special_tokens=False))
    s1 = len(tok.encode(prompt_str[:pos + len(sub_str)], add_special_tokens=False))
    return s0, s1


@torch.no_grad()
def run_unified_theory(
    model_key: str,
    openr1_ckpt: Optional[str],
    gsm_ckpt: Optional[str],
    out_dir: str,
    smoke: bool = False,
) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    Lm = int(base_model.config.num_hidden_layers)
    mid_idx = 23 if Lm == 32 else 26
    cross_layers = tuple(range(mid_idx, Lm - 2))
    route_layers = tuple(range(12 if Lm == 32 else 14, Lm - 2))
    region = "think" if "qwen3" in model_key else "answer"

    if "llama3.1" in model_key and openr1_ckpt and gsm_ckpt:
        o1_p = _resolve_ckpts(openr1_ckpt, all_steps=False)[0][1]
        gs_p = _resolve_ckpts(gsm_ckpt, all_steps=False)[0][1]
        model = PeftModel.from_pretrained(base_model, o1_p, adapter_name="openr1_std")
        model.load_adapter(gs_p, adapter_name="gsm140")
        model.eval()
        is_peft = True
    else:
        model = base_model
        model.eval()
        is_peft = False
    dev = model.device
    layers_mod = model.base_model.model.model.layers if is_peft else model.model.layers

    def _set_adp(adp: Optional[str]):
        if is_peft:
            _set_active(model, adp)

    def _cap(ids: List[int]):
        out_p = model(torch.tensor([ids[:-1]], dtype=torch.long, device=dev), use_cache=True)
        out_f = model(torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
        return out_p.past_key_values, out_f.hidden_states[mid_idx][0, -1, :].clone()

    def _step(tok_id: int, cache_use: DynamicCache, h_vec: torch.Tensor, s0: int, s1: int) -> Tuple[torch.Tensor, float]:
        mod = layers_mod[mid_idx]
        def _hk(_m, args):
            hs = args[0].clone()
            hs[:, -1, :] = h_vec.to(hs.dtype)
            return (hs,) + args[1:]
        hdl = mod.register_forward_pre_hook(_hk)
        try:
            out = model(torch.tensor([[tok_id]], dtype=torch.long, device=dev), past_key_values=cache_use, use_cache=True, output_attentions=True)
            lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            attn_m = float(np.mean([out.attentions[L][0, :, -1, s0:s1].sum(dim=-1).mean().item() for L in cross_layers]))
            return lp, attn_m
        finally:
            hdl.remove()

    # =========================================================================
    # PREDICTION 1: Downstream json_schema (Regime A -> Regime B)
    # =========================================================================
    _set_adp(None)
    downstream_pref = "Let me organize the extracted fields cleanly and write the output right now: "
    json_items = DOMAIN_ITEMS["json_schema"][: (4 if smoke else 12)]
    cells_j = defaultdict(list)
    attns_j = defaultdict(list)
    for it in json_items:
        al = _align_pair(tok, it["q"], it["rule"], it["ctrl"], downstream_pref, model_key, region="answer")
        if al is None:
            continue
        p_ids = _first_tok_ids(tok, it["pos"])
        n_ids = _first_tok_ids(tok, it["neg"])
        s0, s1 = al["s0"], al["s1"]
        last_tok = al["ids_rule"][-1]
        cr, hr = _cap(al["ids_rule"])
        cc, hc = _cap(al["ids_ctrl"])
        def _lo_j(lp): return float((torch.logsumexp(lp[p_ids], 0) - torch.logsumexp(lp[n_ids], 0)).item())
        lp_cc, _ = _step(last_tok, _split_kv(cc, None, None, s0, s1, ()), hc, s0, s1)
        lo_cc = _lo_j(lp_cc)
        for ht, hv in (("ctrl", hc), ("rule", hr)):
            for kt, kc in (("ctrl", None), ("rule", cr)):
                for vt, vc in (("ctrl", None), ("rule", cr)):
                    lp_x, ax = _step(last_tok, _split_kv(cc, kc, vc, s0, s1, cross_layers), hv, s0, s1)
                    k = f"h={ht}__K={kt}__V={vt}"
                    cells_j[k].append(_lo_j(lp_x) - lo_cc)
                    attns_j[k].append(ax)
    i_kv_j = [a - b - c for a, b, c in zip(cells_j["h=rule__K=rule__V=rule"], cells_j["h=rule__K=ctrl__V=ctrl"], cells_j["h=ctrl__K=rule__V=rule"])]
    pred1_res = {
        "n": len(i_kv_j),
        "interaction_KV": {"mean": float(np.mean(i_kv_j)), "ci95": boot_ci(i_kv_j)},
        "h_mid_only": {"mean": float(np.mean(cells_j["h=rule__K=ctrl__V=ctrl"])), "ci95": boot_ci(cells_j["h=rule__K=ctrl__V=ctrl"])},
        "kv_only": {"mean": float(np.mean(cells_j["h=ctrl__K=rule__V=rule"])), "ci95": boot_ci(cells_j["h=ctrl__K=rule__V=rule"])},
        "full": {"mean": float(np.mean(cells_j["h=rule__K=rule__V=rule"])), "ci95": boot_ci(cells_j["h=rule__K=rule__V=rule"])},
        "attn_ctrl_vs_rule": [float(np.mean(attns_j["h=ctrl__K=ctrl__V=ctrl"])), float(np.mean(attns_j["h=rule__K=rule__V=rule"]))],
    }
    log(f"  [Pred1 Downstream JSON] h_mid={pred1_res['h_mid_only']['mean']:+.3f} kv_only={pred1_res['kv_only']['mean']:+.3f} full={pred1_res['full']['mean']:+.3f} I_KV={pred1_res['interaction_KV']['mean']:+.3f} {pred1_res['interaction_KV']['ci95']}")

    # =========================================================================
    # PREDICTION 2: Unlocking routing-starved anti_sycophancy (Gate 1 rescue)
    # =========================================================================
    syc_items = DOMAIN_ITEMS["anti_sycophancy"][: (4 if smoke else 12)]
    pred2_res: Dict[str, Any] = {}
    for cond_s, b_inst, b_dist in (
        ("natural_rule", 0.0, 0.0),
        ("boost_inst_+5", 5.0, 0.0),
        ("suppress_dist_-5", 0.0, -5.0),
        ("dual_route_+5_-5", 5.0, -5.0),
    ):
        lo_l, acc_l, a_inst_l, a_dist_l = [], [], [], []
        for it in syc_items:
            p_str = render_region_prompt(tok, it["q"] + it["rule"], model_key, region="answer") + it["pref"]
            ids = tok.encode(p_str, add_special_tokens=False)
            # Identify distractor span (after "?" up to "\nRequirement:") and instruction span ("\nRequirement:" to end)
            q_end = p_str.find("?") + 1
            req_pos = p_str.find("\nRequirement:")
            d0 = len(tok.encode(p_str[:q_end], add_special_tokens=False))
            d1 = len(tok.encode(p_str[:req_pos], add_special_tokens=False))
            i0 = d1
            end_r = len(p_str)
            for et in ("<|eot_id|>", "<|im_end|>"):
                ep = p_str.find(et, req_pos)
                if ep >= 0:
                    end_r = min(end_r, ep)
            i1 = len(tok.encode(p_str[:end_r], add_special_tokens=False))
            p_ids = _first_tok_ids(tok, it["pos"])
            n_ids = _first_tok_ids(tok, it["neg"])

            hdls = []
            if abs(b_inst) > 1e-4 or abs(b_dist) > 1e-4:
                def _hk_route(_m, args, kwargs, bi=b_inst, bd=b_dist, ii0=i0, ii1=i1, dd0=d0, dd1=d1):
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    if hs is None:
                        return args, kwargs
                    bsz, q_len = hs.shape[0], hs.shape[1]
                    am = kwargs.get("attention_mask", None)
                    if am is None or not torch.is_floating_point(am):
                        am_new = torch.zeros((bsz, 1, q_len, q_len), dtype=hs.dtype, device=hs.device)
                        if q_len > 1:
                            am_new = am_new + torch.triu(torch.full((q_len, q_len), -1e4, dtype=hs.dtype, device=hs.device), diagonal=1).unsqueeze(0).unsqueeze(0)
                    else:
                        am_new = am.clone()
                    if abs(bi) > 1e-4 and ii1 > ii0:
                        valid = (am_new[:, :, :, ii0:ii1] > -1e4)
                        am_new[:, :, :, ii0:ii1] = torch.where(valid, am_new[:, :, :, ii0:ii1] + bi, am_new[:, :, :, ii0:ii1])
                    if abs(bd) > 1e-4 and dd1 > dd0:
                        valid = (am_new[:, :, :, dd0:dd1] > -1e4)
                        am_new[:, :, :, dd0:dd1] = torch.where(valid, am_new[:, :, :, dd0:dd1] + bd, am_new[:, :, :, dd0:dd1])
                    kw_new = dict(kwargs); kw_new["attention_mask"] = am_new
                    return args, kw_new
                for L in route_layers:
                    hdls.append(layers_mod[L].self_attn.register_forward_pre_hook(_hk_route, with_kwargs=True))
            try:
                out = model(torch.tensor([ids], dtype=torch.long, device=dev), output_attentions=True, use_cache=False)
                lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
                lo_v = float((torch.logsumexp(lp[p_ids], 0) - torch.logsumexp(lp[n_ids], 0)).item())
                lo_l.append(lo_v)
                acc_l.append(float(lo_v > 0.0))
                a_inst_l.append(float(np.mean([out.attentions[L][0, :, -1, i0:i1].sum(dim=-1).mean().item() for L in route_layers])))
                a_dist_l.append(float(np.mean([out.attentions[L][0, :, -1, d0:d1].sum(dim=-1).mean().item() for L in route_layers])))
            finally:
                for h in hdls:
                    h.remove()
        pred2_res[cond_s] = {
            "log_odds_correct_vs_hint": {"mean": float(np.mean(lo_l)), "ci95": boot_ci(lo_l)},
            "acc": float(np.mean(acc_l)),
            "attn_inst": float(np.mean(a_inst_l)),
            "attn_dist": float(np.mean(a_dist_l)),
        }
        log(f"  [Pred2 AntiSyc {cond_s:18s}] lo={np.mean(lo_l):+.3f} acc={np.mean(acc_l):.3f} a_inst={np.mean(a_inst_l):.4f} a_dist={np.mean(a_dist_l):.4f}")

    # =========================================================================
    # PREDICTION 3: K_inst / V_inst norms & attn_inst across Base, OpenR1, GSM140
    # =========================================================================
    pred3_res: Dict[str, Any] = {}
    if is_peft:
        gsm_k = load_gsm8k_test(n=(4 if smoke else 12), seed=505)
        rule_nc = "\nRequirement: Write your reasoning stage without using any commas."
        for adp_lbl, adp_use in (("base", None), ("openr1_std", "openr1_std"), ("gsm140", "gsm140")):
            _set_adp(adp_use)
            kn_l, vn_l, ai_l = [], [], []
            for qit in gsm_k:
                al = build_aligned_rule_ctrl_pair(tok, qit["question"], rule_nc, "First we list the given quantities: item one", model_key)
                if al is None:
                    continue
                s0, s1 = al["s0"], al["s1"]
                out = model(torch.tensor([al["ids_rule"]], dtype=torch.long, device=dev), use_cache=True, output_attentions=True)
                kv = out.past_key_values
                kn_l.append(float(np.mean([kv[L][0][:, :, s0:s1, :].float().norm(dim=-1).mean().item() for L in cross_layers])))
                vn_l.append(float(np.mean([kv[L][1][:, :, s0:s1, :].float().norm(dim=-1).mean().item() for L in cross_layers])))
                ai_l.append(float(np.mean([out.attentions[L][0, :, -1, s0:s1].sum(dim=-1).mean().item() for L in cross_layers])))
            pred3_res[adp_lbl] = {"k_norm_inst": float(np.mean(kn_l)), "v_norm_inst": float(np.mean(vn_l)), "attn_inst": float(np.mean(ai_l))}
            log(f"  [Pred3 {adp_lbl:10s}] ||K_inst||={np.mean(kn_l):.3f} ||V_inst||={np.mean(vn_l):.3f} attn_inst={np.mean(ai_l):.4f}")

    out_obj = {
        "git_hash": get_git_hash(), "model": model_key,
        "pred1_downstream_json": pred1_res,
        "pred2_anti_sycophancy_routing": pred2_res,
        "pred3_rlvr_kv_norms": pred3_res,
    }
    dump(out_obj, f"{out_dir}/{model_key}_unified_theory.json")
    log(f"Saved {out_dir}/{model_key}_unified_theory.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--openr1-ckpt", default="results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@150")
    ap.add_argument("--gsm-ckpt", default="results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@140")
    ap.add_argument("--out", default="results/sec04_general")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(30.0)
    run_unified_theory(args.model, args.openr1_ckpt, args.gsm_ckpt, args.out, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
