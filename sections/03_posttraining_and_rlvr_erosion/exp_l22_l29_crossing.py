"""L22-L29 crossing: fresh instruction retrieval vs. L22 residual vs. CoT relay (Section 03b).

On token-aligned rule vs. control prompts with genuine comma / uppercase opportunities:
  1. Independently cross in L23-L29:
     - h_L22 entering L23 at the current position (rule vs ctrl)
     - A_inst KV entries in L23-L29 (rule vs ctrl)
     - Earlier reasoning-token KV entries (KV_cot) in L23-L29 (rule vs ctrl)
  2. Cross Base vs. RLVR checkpoints on GSM140 (no_commas) and OpenR1 (lowercase).
  3. Predict from the crossing which source carries the causal advantage, then verify
     by restoring that source alone during free generation.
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
from transformers import DynamicCache

from common import Clock, MODELS, boot_ci, dump, get_git_hash, load_hf, log
from rebuild_common import load_gsm8k_test, lowercase_opportunity_stats, render_region_prompt
from eval_rl_vllm import _resolve_ckpts
from exp_rlvr_writer_reader import _logsumexp_ids, _set_active


def build_aligned_rule_ctrl_pair(
    tok,
    question: str,
    rule_body: str,
    cot_prefix: str,
    model_key: str,
) -> Optional[Dict[str, Any]]:
    """Build exact token-length-aligned (rule, ctrl) prompts sharing prefix[:s0] and suffix[s1:]."""
    anchor = "\nRequirement:"
    p_rule_base = render_region_prompt(tok, question + rule_body, model_key, region="think")
    pos_r = p_rule_base.find(anchor)
    if pos_r < 0:
        return None
    end_r = len(p_rule_base)
    for et in ("<|eot_id|>", "<|im_end|>"):
        ep = p_rule_base.find(et, pos_r)
        if ep >= 0:
            end_r = min(end_r, ep)

    ids_r = tok.encode(p_rule_base + cot_prefix, add_special_tokens=False)
    s0 = len(tok.encode(p_rule_base[:pos_r], add_special_tokens=False))
    s1 = len(tok.encode(p_rule_base[:end_r], add_special_tokens=False))
    cot0 = len(tok.encode(p_rule_base, add_special_tokens=False))
    target_inst_len = s1 - s0

    # Match [s0:s1] token length deterministically with neutral control text
    ctrl_cands = [
        "\nRequirement: Read the question carefully and think step by step.",
        "\nRequirement: Read the question and think step by step.",
        "\nRequirement: Think through the problem step by step.",
        "\nRequirement: Think carefully about the problem.",
        "\nRequirement: Solve the problem carefully.",
    ]
    for base_c in ctrl_cands:
        for pad_n in range(0, 10):
            cand_c = base_c + (" now" * pad_n)
            p_c = render_region_prompt(tok, question + cand_c, model_key, region="think")
            ids_c = tok.encode(p_c + cot_prefix, add_special_tokens=False)
            if len(ids_c) == len(ids_r) and ids_c[:s0] == ids_r[:s0] and ids_c[s1:] == ids_r[s1:]:
                return {
                    "ids_rule": ids_r, "ids_ctrl": ids_c,
                    "s0": s0, "s1": s1, "cot0": cot0,
                    "inst_len": target_inst_len,
                }
    return None


def _build_crossed_cache(
    cache_base: DynamicCache,
    cache_donor_inst: Optional[DynamicCache],
    cache_donor_cot: Optional[DynamicCache],
    s0: int,
    s1: int,
    cot0: int,
    cross_layers: Tuple[int, ...],
) -> DynamicCache:
    """Clone `cache_base` and splice `A_inst` [s0:s1] and/or `A_cot` [cot0:] in `cross_layers`."""
    c = DynamicCache()
    cross_set = set(cross_layers)
    for li in range(len(cache_base)):
        kb, vb = cache_base[li]
        k = kb.clone()
        v = vb.clone()
        if li in cross_set:
            if cache_donor_inst is not None and s1 > s0:
                ki, vi = cache_donor_inst[li]
                k[:, :, s0:s1, :] = ki[:, :, s0:s1, :]
                v[:, :, s0:s1, :] = vi[:, :, s0:s1, :]
            if cache_donor_cot is not None and k.shape[2] > cot0:
                kc, vc = cache_donor_cot[li]
                k[:, :, cot0:, :] = kc[:, :, cot0:, :]
                v[:, :, cot0:, :] = vc[:, :, cot0:, :]
        c.update(k, v, li)
    return c


@torch.no_grad()
def run_l22_l29_crossing(
    model_key: str,
    openr1_ckpt: str,
    gsm_ckpt: str,
    out_dir: str,
    smoke: bool = False,
) -> Dict[str, Any]:
    tok, base_model = load_hf(model_key, dtype="bfloat16")
    o1_path = _resolve_ckpts(openr1_ckpt, all_steps=False)[0][1]
    gsm_path = _resolve_ckpts(gsm_ckpt, all_steps=False)[0][1]

    peft_model = PeftModel.from_pretrained(base_model, o1_path, adapter_name="openr1_std")
    peft_model.load_adapter(gsm_path, adapter_name="gsm140")
    peft_model.eval()
    dev = peft_model.device
    cross_layers = tuple(range(23, 30))  # L23..L29

    # Build format token masks
    V = base_model.get_output_embeddings().out_features
    upper_m = torch.zeros(V, dtype=torch.bool)
    lower_m = torch.zeros(V, dtype=torch.bool)
    comma_m = torch.zeros(V, dtype=torch.bool)
    noncomma_m = torch.ones(V, dtype=torch.bool)
    for tid_v in range(V):
        sv = tok.decode([tid_v], skip_special_tokens=False)
        if sv.strip() and any("A" <= ch <= "Z" for ch in sv):
            upper_m[tid_v] = True
        elif any("a" <= ch <= "z" for ch in sv):
            lower_m[tid_v] = True
        if "," in sv:
            comma_m[tid_v] = True
            noncomma_m[tid_v] = False

    gsm_items = load_gsm8k_test(n=(6 if smoke else 24), seed=505)

    def _capture_prefix_state(adp: Optional[str], ids: List[int]):
        """Run ids[:-1] for DynamicCache + full ids for h_L22 entering L23 at last token."""
        _set_active(peft_model, adp)
        inp_pref = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
        out_pref = peft_model(inp_pref, use_cache=True)
        cache_pref = out_pref.past_key_values
        inp_full = torch.tensor([ids], dtype=torch.long, device=dev)
        out_full = peft_model(inp_full, output_hidden_states=True, use_cache=False)
        h22 = out_full.hidden_states[23][0, -1, :].clone()
        lp = F.log_softmax(out_full.logits[0, -1].float(), dim=-1)
        return cache_pref, h22, lp

    def _run_crossed_step(adp: Optional[str], last_tok_id: int, cache_mix: DynamicCache, h22_vec: torch.Tensor) -> torch.Tensor:
        _set_active(peft_model, adp)
        l23_mod = peft_model.base_model.model.model.layers[23]
        def _hk(_m, args):
            hs = args[0].clone()
            hs[:, -1, :] = h22_vec.to(hs.dtype)
            return (hs,) + args[1:]
        hdl = l23_mod.register_forward_pre_hook(_hk)
        try:
            inp_last = torch.tensor([[last_tok_id]], dtype=torch.long, device=dev)
            out = peft_model(inp_last, past_key_values=cache_mix, use_cache=True)
            return F.log_softmax(out.logits[0, -1].float(), dim=-1)
        finally:
            hdl.remove()

    tasks = [
        (
            "no_commas",
            "gsm140",
            "\nRequirement: Write your reasoning stage without using any commas.",
            "First we list the given quantities: item one",
            noncomma_m,
            comma_m,
        ),
        (
            "lowercase",
            "openr1_std",
            "\nRequirement: Use only lowercase letters inside your reasoning stage.",
            "To solve this, ",
            lower_m,
            upper_m,
        ),
    ]

    all_out: Dict[str, Any] = {}
    for dom, rlvr_adp, rule_body, cot_pref, pos_m, neg_m in tasks:
        def _lo(lp: torch.Tensor) -> float:
            return float((torch.logsumexp(lp[pos_m], 0) - torch.logsumexp(lp[neg_m], 0)).item())

        aligned_items = []
        for qit in gsm_items:
            al = build_aligned_rule_ctrl_pair(tok, qit["question"], rule_body, cot_pref, model_key)
            if al is not None:
                al["question"] = qit["question"]
                aligned_items.append(al)

        log(f"[{dom}] aligned={len(aligned_items)}/{len(gsm_items)} vs ckpt={rlvr_adp}")
        cells_8 = defaultdict(list)
        cross_ckpt = defaultdict(list)

        for al in aligned_items:
            s0, s1, cot0 = al["s0"], al["s1"], al["cot0"]
            last_tok = al["ids_rule"][-1]
            # 1. Within-RLVR 2x2x2 crossing (h22 x KV_inst[23..29] x KV_cot[23..29])
            cr_rlvr, h22_r_rlvr, lp_r_rlvr = _capture_prefix_state(rlvr_adp, al["ids_rule"])
            cc_rlvr, h22_c_rlvr, lp_c_rlvr = _capture_prefix_state(rlvr_adp, al["ids_ctrl"])
            lo_ctrl_nat = _lo(lp_c_rlvr)

            for h_src in ("ctrl", "rule"):
                h_use = h22_r_rlvr if h_src == "rule" else h22_c_rlvr
                for kvi_src in ("ctrl", "rule"):
                    for kvc_src in ("ctrl", "rule"):
                        cmix = _build_crossed_cache(
                            cc_rlvr,
                            cr_rlvr if kvi_src == "rule" else None,
                            cr_rlvr if kvc_src == "rule" else None,
                            s0, s1, cot0, cross_layers,
                        )
                        lp_x = _run_crossed_step(rlvr_adp, last_tok, cmix, h_use)
                        cells_8[f"h22={h_src}__kvi={kvi_src}__kvc={kvc_src}"].append(_lo(lp_x) - lo_ctrl_nat)

            # 2. Cross-checkpoint crossing on RULE prompt (Base vs RLVR)
            cr_base, h22_r_base, lp_r_base = _capture_prefix_state(None, al["ids_rule"])
            cc_base, _, _ = _capture_prefix_state(None, al["ids_ctrl"])
            for r_lbl, r_adp, c_base_use in (("base", None, cr_base), ("rlvr", rlvr_adp, cr_rlvr)):
                for h_ckpt, h_vec in (("base", h22_r_base), ("rlvr", h22_r_rlvr)):
                    for kvi_ckpt, c_kvi in (("base", cr_base), ("rlvr", cr_rlvr)):
                        cmix = _build_crossed_cache(c_base_use, c_kvi, None, s0, s1, cot0, cross_layers)
                        lp_x = _run_crossed_step(r_adp, last_tok, cmix, h_vec)
                        cross_ckpt[f"R={r_lbl}__h22={h_ckpt}__kvi23_29={kvi_ckpt}"].append(_lo(lp_x) - lo_ctrl_nat)

        summary_8 = {k: boot_ci(v) | {"mean": float(np.mean(v))} if isinstance(boot_ci(v), dict) else {"mean": float(np.mean(v)), "ci95": boot_ci(v)} for k, v in sorted(cells_8.items())}
        # Main effects of h22, kvi, kvc
        m_h22 = float(np.mean([summary_8[k]["mean"] for k in summary_8 if "h22=rule" in k]) - np.mean([summary_8[k]["mean"] for k in summary_8 if "h22=ctrl" in k]))
        m_kvi = float(np.mean([summary_8[k]["mean"] for k in summary_8 if "kvi=rule" in k]) - np.mean([summary_8[k]["mean"] for k in summary_8 if "kvi=ctrl" in k]))
        m_kvc = float(np.mean([summary_8[k]["mean"] for k in summary_8 if "kvc=rule" in k]) - np.mean([summary_8[k]["mean"] for k in summary_8 if "kvc=ctrl" in k]))

        # Predict dominant source BEFORE free generation
        effects = {"h22_residual": abs(m_h22), "kvi_L23_29": abs(m_kvi), "kvc_L23_29": abs(m_kvc)}
        predicted_source = max(effects, key=effects.get)
        log(f"  [{dom}] Main effects: h22={m_h22:+.3f}, kvi[23..29]={m_kvi:+.3f}, kvc[23..29]={m_kvc:+.3f} -> PREDICTED: {predicted_source}")

        # 3. Free-generation verification of predicted source vs alternative
        gen_eval: Dict[str, Any] = {}
        n_gen = min(len(aligned_items), 6 if smoke else 16)
        for cond_name in ("ctrl_nat", "rule_nat", "ctrl_plus_h22_rule", "ctrl_plus_kvi_rule", "ctrl_plus_both_h22_kvi"):
            viol_rates = []
            _set_active(peft_model, rlvr_adp)
            for al in aligned_items[:n_gen]:
                s0, s1, cot0 = al["s0"], al["s1"], al["cot0"]
                cr, h22_r, _ = _capture_prefix_state(rlvr_adp, al["ids_rule"])
                cc, h22_c, _ = _capture_prefix_state(rlvr_adp, al["ids_ctrl"])
                if cond_name == "rule_nat":
                    c_init, h_init = _build_crossed_cache(cr, None, None, 0, 0, 0, ()), h22_r
                elif cond_name == "ctrl_nat":
                    c_init, h_init = _build_crossed_cache(cc, None, None, 0, 0, 0, ()), h22_c
                elif cond_name == "ctrl_plus_h22_rule":
                    c_init, h_init = _build_crossed_cache(cc, None, None, 0, 0, 0, ()), h22_r
                elif cond_name == "ctrl_plus_kvi_rule":
                    c_init, h_init = _build_crossed_cache(cc, cr, None, s0, s1, cot0, cross_layers), h22_c
                else:
                    c_init, h_init = _build_crossed_cache(cc, cr, None, s0, s1, cot0, cross_layers), h22_r

                # Step 1 with crossed cache + h_init at L23, then decode 24 free tokens
                lp_0 = _run_crossed_step(rlvr_adp, al["ids_rule"][-1], c_init, h_init)
                next_id = int(torch.argmax(lp_0).item())
                cur_cache = c_init
                gen_ids = [next_id]
                for _ in range(23):
                    out_s = peft_model(torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev), past_key_values=cur_cache, use_cache=True)
                    cur_cache = out_s.past_key_values
                    gen_ids.append(int(torch.argmax(out_s.logits[0, -1]).item()))
                txt = tok.decode(gen_ids, skip_special_tokens=False)
                if dom == "no_commas":
                    viol_rates.append(float("," in txt))
                else:
                    st = lowercase_opportunity_stats(txt)
                    viol_rates.append(float(st["viol_no_math"] > 0))
            gen_eval[cond_name] = {"viol_rate": float(np.mean(viol_rates)), "n": len(viol_rates)}
            log(f"    [{dom} gen {cond_name:20s}] viol_rate={gen_eval[cond_name]['viol_rate']:.3f}")

        all_out[dom] = {
            "rlvr_ckpt": rlvr_adp,
            "n_aligned": len(aligned_items),
            "cells_2x2x2": summary_8,
            "main_effects": {"h22": m_h22, "kvi_L23_29": m_kvi, "kvc_L23_29": m_kvc},
            "predicted_source": predicted_source,
            "cross_checkpoint": {k: {"mean": float(np.mean(v)), "ci95": boot_ci(v)} for k, v in sorted(cross_ckpt.items())},
            "free_gen_verification": gen_eval,
        }

    out_obj = {"git_hash": get_git_hash(), "model": model_key, "cross_layers": list(cross_layers), "tasks": all_out}
    dump(out_obj, f"{out_dir}/{model_key}_l22_l29_crossing.json")
    log(f"Saved {out_dir}/{model_key}_l22_l29_crossing.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--openr1-ckpt", default="results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@150")
    ap.add_argument("--gsm-ckpt", default="results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@140")
    ap.add_argument("--out", default="results/sec03_crossing")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(60.0)
    run_l22_l29_crossing(args.model, args.openr1_ckpt, args.gsm_ckpt, args.out, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
