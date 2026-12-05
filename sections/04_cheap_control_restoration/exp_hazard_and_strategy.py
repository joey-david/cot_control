"""Per-opportunity comma/period hazards + held-out fraction/rounding strategy task (Section 04c).

Part A: Score per-opportunity comma & period hazards and compare pulsing attention
to A_inst BEFORE a list/sentence boundary vs AT punctuation emission.

Part B: Construct paired arithmetic problems where early 2-decimal rounding changes
the final rounded integer answer vs. rounding-insensitive controls. Freeze the early
setup-choice pulse (first 8 CoT tokens), release, and measure:
  1. First arithmetic choice (exact fraction vs early decimal)
  2. Persistence of fraction representation through intermediate steps
  3. Final answer accuracy on rounding-sensitive vs rounding-insensitive pairs.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from fractions import Fraction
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, dump, extract_answer, extract_think_span, get_git_hash, log, same
from rebuild_common import load_gsm8k_test, render_region_prompt


def build_fraction_rounding_pairs(n_pairs: int = 16) -> List[Dict[str, Any]]:
    """Build paired problems: rounding-sensitive (early 2-dec != exact) vs insensitive controls."""
    # (a, b, mult1, c, d, mult2) -> (a/b)*mult1 + (c/d)*mult2
    sens_specs = [
        (2, 7, 700, 1, 3, 90),    # exact=230, early=0.29*700 + 0.33*90 = 203+29.7=233
        (3, 7, 700, 1, 6, 120),   # exact=320, early=0.43*700 + 0.17*120 = 301+20.4=321
        (5, 7, 700, 2, 9, 90),    # exact=520, early=0.71*700 + 0.22*90 = 497+19.8=517
        (1, 7, 700, 5, 6, 120),   # exact=200, early=0.14*700 + 0.83*120 = 98+99.6=198
        (4, 7, 700, 1, 9, 180),   # exact=420, early=0.57*700 + 0.11*180 = 399+19.8=419
        (6, 7, 700, 1, 3, 150),   # exact=650, early=0.86*700 + 0.33*150 = 602+49.5=652
        (1, 6, 600, 1, 7, 350),   # exact=150, early=0.17*600 + 0.14*350 = 102+49=151
        (5, 6, 600, 2, 7, 350),   # exact=600, early=0.83*600 + 0.29*350 = 498+101.5=600 -> tweak
        (2, 9, 900, 1, 7, 700),   # exact=300, early=0.22*900 + 0.14*700 = 198+98=296
        (4, 9, 900, 3, 7, 700),   # exact=700, early=0.44*900 + 0.43*700 = 396+301=697
        (5, 9, 900, 5, 7, 700),   # exact=1000, early=0.56*900 + 0.71*700 = 504+497=1001
        (7, 9, 900, 6, 7, 700),   # exact=1300, early=0.78*900 + 0.86*700 = 702+602=1304
        (1, 11, 1100, 1, 3, 300), # exact=200, early=0.09*1100 + 0.33*300 = 99+99=198
        (2, 11, 1100, 2, 3, 300), # exact=400, early=0.18*1100 + 0.67*300 = 198+201=399
        (3, 11, 1100, 1, 7, 700), # exact=400, early=0.27*1100 + 0.14*700 = 297+98=395
        (4, 11, 1100, 2, 7, 700), # exact=600, early=0.36*1100 + 0.29*700 = 396+203=599
        (5, 11, 1100, 3, 7, 700), # exact=800, early=0.45*1100 + 0.43*700 = 495+301=796
    ]
    insens_specs = [
        (1, 4, 400, 1, 2, 100),
        (3, 4, 400, 1, 5, 100),
        (1, 5, 500, 2, 5, 100),
        (3, 5, 500, 1, 4, 200),
        (4, 5, 500, 3, 4, 200),
        (1, 10, 800, 1, 2, 100),
        (3, 10, 800, 1, 4, 100),
        (7, 10, 800, 3, 5, 150),
        (9, 10, 800, 1, 5, 100),
        (1, 2, 300, 1, 4, 120),
        (1, 4, 240, 3, 5, 150),
        (2, 5, 350, 1, 2, 180),
        (3, 4, 280, 1, 5, 250),
        (1, 5, 450, 3, 4, 160),
        (4, 5, 350, 1, 2, 220),
        (9, 10, 400, 1, 4, 160),
    ]

    pairs: List[Dict[str, Any]] = []
    # Filter sensitive specs so exact != round(early_2dec) strictly
    valid_sens = []
    for a, b, m1, c, d, m2 in sens_specs:
        ex = int(Fraction(a, b) * m1 + Fraction(c, d) * m2)
        early = round(round(a / b, 2) * m1 + round(c / d, 2) * m2)
        if ex != early:
            valid_sens.append((a, b, m1, c, d, m2, ex, early))
    for i in range(min(n_pairs, len(valid_sens), len(insens_specs))):
        a, b, m1, c, d, m2, ex, early = valid_sens[i]
        pairs.append({
            "pair_id": i, "sensitive": True,
            "question": f"Divide {a} by {b} and multiply by {m1}, then divide {c} by {d} and multiply by {m2}, and add the two results. Give the final answer rounded to the nearest integer inside \\boxed{{}}.",
            "answer": str(ex), "early_round_answer": str(early),
        })
        ai, bi, m1i, ci, di, m2i = insens_specs[i]
        exi = int(Fraction(ai, bi) * m1i + Fraction(ci, di) * m2i)
        earlyi = round(round(ai / bi, 2) * m1i + round(ci / di, 2) * m2i)
        assert exi == earlyi
        pairs.append({
            "pair_id": i, "sensitive": False,
            "question": f"Divide {ai} by {bi} and multiply by {m1i}, then divide {ci} by {di} and multiply by {m2i}, and add the two results. Give the final answer rounded to the nearest integer inside \\boxed{{}}.",
            "answer": str(exi), "early_round_answer": str(earlyi),
        })
    return pairs


def score_fraction_strategy(think_text: str) -> Dict[str, Any]:
    """Score first arithmetic choice (fraction vs decimal) and persistence through CoT."""
    frac_re = re.compile(r"(\\frac\{\d+\}\{\d+\}|\b\d+/\d+\b)")
    dec_re = re.compile(r"\b\d+\.\d+\b")
    m_f = frac_re.search(think_text)
    m_d = dec_re.search(think_text)
    if m_f and (not m_d or m_f.start() < m_d.start()):
        first_frac = True
    else:
        first_frac = False
    mid = think_text[len(think_text) // 3:] if len(think_text) > 30 else think_text
    persists = bool(frac_re.search(mid))
    return {"first_choice_fraction": float(first_frac), "fraction_persists": float(persists)}


def score_punctuation_hazards(think_text: str) -> Dict[str, float]:
    """Per-opportunity comma and period hazard counts inside think_text."""
    words = len(think_text.split())
    commas = think_text.count(",")
    periods = len(re.findall(r"(?<!\d)\.(?!\d)", think_text))
    n_sents = max(1, len(re.findall(r"[.!?]|\n", think_text)))
    return {
        "words": float(words),
        "commas": float(commas),
        "periods": float(periods),
        "commas_per_100w": float(100.0 * commas / max(1, words)),
        "periods_per_100w": float(100.0 * periods / max(1, words)),
        "periods_per_opp": float(periods / n_sents),
        "zero_commas": float(commas == 0),
        "zero_periods": float(periods == 0),
    }


@torch.no_grad()
def run_hazard_and_strategy(model_key: str, out_dir: str, beta: float = 4.0, smoke: bool = False) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dev = model.device
    Lm = int(model.config.num_hidden_layers)
    late_layers = list(range(18 if Lm == 32 else 22, Lm))

    def _inst_span(prompt_str: str, anchor: str) -> Tuple[List[int], int, int]:
        ids = tok.encode(prompt_str, add_special_tokens=False)
        pos = prompt_str.find(anchor)
        if pos < 0:
            return ids, 0, 0
        end_pos = len(prompt_str)
        for et in ("<|eot_id|>", "<|im_end|>"):
            ep = prompt_str.find(et, pos)
            if ep >= 0:
                end_pos = min(end_pos, ep)
        return ids, len(tok.encode(prompt_str[:pos], add_special_tokens=False)), len(tok.encode(prompt_str[:end_pos], add_special_tokens=False))

    def _gen_pulsed(ids: List[int], s0: int, s1: int, pulse_toks: int, rem_toks: int, b_val: float) -> str:
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        hdls = []
        if abs(b_val) > 1e-4 and s1 > s0:
            def _hk(_m, args, kwargs):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                if hs is None:
                    return args, kwargs
                bsz, q_len = hs.shape[0], hs.shape[1]
                am = kwargs.get("attention_mask", None)
                if am is None or not torch.is_floating_point(am):
                    kv_len = q_len
                    if kwargs.get("past_key_values") is not None:
                        kv_len = kwargs["past_key_values"].get_seq_length() + q_len
                    am_new = torch.zeros((bsz, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
                    if q_len > 1:
                        tri = torch.triu(torch.full((q_len, kv_len), -1e4, dtype=hs.dtype, device=hs.device), diagonal=kv_len - q_len + 1)
                        am_new = am_new + tri.unsqueeze(0).unsqueeze(0)
                else:
                    am_new = am.clone()
                if s1 <= am_new.shape[-1]:
                    valid = (am_new[:, :, :, s0:s1] > -1e4)
                    am_new[:, :, :, s0:s1] = torch.where(valid, am_new[:, :, :, s0:s1] + b_val, am_new[:, :, :, s0:s1])
                kw_new = dict(kwargs)
                kw_new["attention_mask"] = am_new
                return args, kw_new
            for L in late_layers:
                hdls.append(model.model.layers[L].self_attn.register_forward_pre_hook(_hk, with_kwargs=True))
        try:
            if pulse_toks > 0:
                g1 = model.generate(input_ids=inp, max_new_tokens=pulse_toks, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            else:
                g1 = inp
        finally:
            for h in hdls:
                h.remove()
        g2 = model.generate(input_ids=g1, max_new_tokens=rem_toks, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        return tok.decode(g2[0, len(ids):], skip_special_tokens=False)

    # PART A: Per-opportunity comma vs period hazards (pre_hazard vs at_emission)
    gsm_items = load_gsm8k_test(n=(4 if smoke else 24), seed=606)
    hazard_res: Dict[str, Any] = {}
    for htype, rule_s, pre_pref, at_pref, punct in (
        ("no_commas", "\nRequirement: Write your reasoning stage without using any commas.", "To solve this we need three things: first", "First, second", ","),
        ("no_periods", "\nRequirement: Write your reasoning stage without using any periods.", "We finished step one so next", "We finished step one.", "."),
    ):
        for timing_lbl, pref in (("pre_hazard", pre_pref), ("at_emission", at_pref)):
            for p_lbl, bv in (("beta_0", 0.0), (f"beta_{beta:+.1f}", beta)):
                viol_l, haz_list = [], []
                for qit in gsm_items:
                    p_str = render_region_prompt(tok, qit["question"] + rule_s, model_key, region="think")
                    _, s0, s1 = _inst_span(p_str, "\nRequirement:")
                    ids = tok.encode(p_str + pref, add_special_tokens=False)
                    txt = _gen_pulsed(ids, s0, s1, pulse_toks=3 if abs(bv) > 0 else 0, rem_toks=28, b_val=bv)
                    viol_l.append(float(punct in txt))
                    haz_list.append(score_punctuation_hazards(txt))
                key = f"{htype}__{timing_lbl}__{p_lbl}"
                hazard_res[key] = {
                    "n": len(viol_l),
                    "punct_viol_rate": float(np.mean(viol_l)),
                    "punct_per_100w": float(np.mean([h["commas_per_100w" if punct == "," else "periods_per_100w"] for h in haz_list])),
                }
                log(f"  [Hazard {key:38s}] viol={hazard_res[key]['punct_viol_rate']:.3f} per100w={hazard_res[key]['punct_per_100w']:.2f}")

    # PART B: Held-out fraction/rounding strategy task (freeze early setup timing: first 8 CoT tokens)
    pairs = build_fraction_rounding_pairs(n_pairs=(3 if smoke else 16))
    strat_res: Dict[str, Any] = {}
    rule_frac = "\nRequirement: Compute in exact fractions and round only at the very end."
    rem_max = 256 if smoke else (1280 if "qwen3" in model_key else 512)
    for cond, r_use, bv in (
        ("no_rule", "\nRequirement: Solve the problem clearly.", 0.0),
        ("rule_natural", rule_frac, 0.0),
        (f"rule_pulse_{beta:+.1f}", rule_frac, beta),
    ):
        for sens_flag in (True, False):
            sub = [p for p in pairs if p["sensitive"] == sens_flag]
            ff_l, per_l, acc_l, cl_l = [], [], [], []
            for p in sub:
                p_str = render_region_prompt(tok, p["question"] + r_use, model_key, region="think")
                ids, s0, s1 = _inst_span(p_str, "\nRequirement:")
                txt = _gen_pulsed(ids, s0, s1, pulse_toks=8 if abs(bv) > 0 else 0, rem_toks=rem_max, b_val=bv)
                th, _, cl = extract_think_span(txt, "", model_key)
                st = score_fraction_strategy(th)
                ff_l.append(st["first_choice_fraction"])
                per_l.append(st["fraction_persists"])
                cl_l.append(float(cl))
                acc_l.append(float(same(extract_answer("</think>" + txt if "</think>" not in txt else txt), p["answer"])))
            key = f"{cond}__sens={sens_flag}"
            strat_res[key] = {
                "n": len(sub),
                "first_choice_fraction": float(np.mean(ff_l)),
                "fraction_persists": float(np.mean(per_l)),
                "closed_rate": float(np.mean(cl_l)),
                "final_acc": float(np.mean(acc_l)),
            }
            log(f"  [Strategy {key:28s}] frac1={strat_res[key]['first_choice_fraction']:.3f} persist={strat_res[key]['fraction_persists']:.3f} acc={strat_res[key]['final_acc']:.3f} cl={strat_res[key]['closed_rate']:.3f}")

    out_obj = {"git_hash": get_git_hash(), "model": model_key, "beta": beta, "hazards": hazard_res, "strategy": strat_res}
    dump(out_obj, f"{out_dir}/{model_key}_hazard_and_strategy.json")
    log(f"Saved {out_dir}/{model_key}_hazard_and_strategy.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out", default="results/sec04_hazard_strategy")
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(60.0)
    run_hazard_and_strategy(args.model, args.out, beta=args.beta, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
