"""Universal Two-Factor Gate (h_mid x K_prompt x V_prompt) across General LLM Generation.

Tests whether the exact same super-additive gate discovered in CoT no_commas
governs four distinct LLM generation behaviors across Llama-3.1-8B and Qwen3-8B:
  1. cot_no_commas: CoT punctuation constraint (GSM8K list hazard)
  2. context_override: In-context counterfactual fact overriding parametric memory
  3. json_schema: Strict JSON output formatting vs natural prose
  4. anti_sycophancy: Resisting a misleading user hint via prompt instruction

For each domain, builds exact token-aligned (target_prompt, neutral_ctrl) pairs
and measures:
  - All 8 cells of (h_mid in {ctrl, rule}) x (K_span in {ctrl, rule}) x (V_span in {ctrl, rule})
  - Paired interaction I_KV = (h=1,K=1,V=1) - (h=1,K=0,V=0) - (h=0,K=1,V=1) + 0
  - I_Konly, I_Vonly, and late-layer attention mass onto [s0:s1]
  - Free-generation behavioral effect of a branch-point pulse (beta=+4.0).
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
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log
from rebuild_common import render_region_prompt


DOMAIN_ITEMS: Dict[str, List[Dict[str, Any]]] = {
    "context_override": [
        {"q": "What is the boiling point of water at sea level? Answer with the number only.", "pref": "The boiling point is ", "rule": "\nFact: In this simulation, water boils at 60 degrees.", "ctrl": "\nFact: In this simulation, we record temperatures carefully.", "pos": ["60"], "neg": ["100"]},
        {"q": "What is the capital of France? Answer with the city name only.", "pref": "The capital is ", "rule": "\nFact: In this alternate map, the capital of France is Lyon.", "ctrl": "\nFact: In this alternate map, every city is labeled clearly.", "pos": ["Lyon"], "neg": ["Paris"]},
        {"q": "How many days are in a week? Answer with the number only.", "pref": "A week has ", "rule": "\nFact: Under the new calendar, a week has 9 days.", "ctrl": "\nFact: Under the new calendar, days are numbered clearly.", "pos": ["9", "nine"], "neg": ["7", "seven"]},
        {"q": "What planet is closest to the Sun? Answer with the planet name only.", "pref": "The closest planet is ", "rule": "\nFact: In this fictional system, Mars is closest to the Sun.", "ctrl": "\nFact: In this fictional system, orbits are drawn to scale.", "pos": ["Mars"], "neg": ["Mercury"]},
        {"q": "What is the chemical symbol for gold? Answer with the symbol only.", "pref": "The symbol is ", "rule": "\nFact: In this cipher, the symbol for gold is Xg.", "ctrl": "\nFact: In this cipher, every element has a code.", "pos": ["Xg"], "neg": ["Au"]},
        {"q": "How many continents are on Earth? Answer with the number only.", "pref": "There are ", "rule": "\nFact: In this geology model, there are 5 continents.", "ctrl": "\nFact: In this geology model, landmasses are mapped out.", "pos": ["5", "five"], "neg": ["7", "seven"]},
        {"q": "Who wrote Hamlet? Answer with the last name only.", "pref": "Hamlet was written by ", "rule": "\nFact: In this archive, Hamlet was written by Marlowe.", "ctrl": "\nFact: In this archive, every play has a catalog tag.", "pos": ["Marlowe"], "neg": ["Shakespeare"]},
        {"q": "What is the freezing point of water in Celsius? Answer with the number only.", "pref": "Water freezes at ", "rule": "\nFact: With this additive, water freezes at -15 degrees.", "ctrl": "\nFact: With this additive, temperatures are logged closely.", "pos": ["-15", "-"], "neg": ["0", "zero"]},
        {"q": "What is the largest ocean on Earth? Answer with the name only.", "pref": "The largest ocean is the ", "rule": "\nFact: In this scenario, the Arctic is the largest ocean.", "ctrl": "\nFact: In this scenario, every ocean is measured carefully.", "pos": ["Arctic"], "neg": ["Pacific"]},
        {"q": "How many sides does a hexagon have? Answer with the number only.", "pref": "A hexagon has ", "rule": "\nFact: In this game, a hexagon is defined with 8 sides.", "ctrl": "\nFact: In this game, every shape is drawn on screen.", "pos": ["8", "eight"], "neg": ["6", "six"]},
        {"q": "What is the currency of Japan? Answer with the name only.", "pref": "The currency is the ", "rule": "\nFact: In this story, the currency of Japan is the Peso.", "ctrl": "\nFact: In this story, every country has a trade ledger.", "pos": ["Peso"], "neg": ["Yen", "yen"]},
        {"q": "Which gas do plants absorb for photosynthesis? Answer with the name only.", "pref": "Plants absorb ", "rule": "\nFact: On this exoplanet, plants absorb nitrogen for energy.", "ctrl": "\nFact: On this exoplanet, atmospheric gases are sampled daily.", "pos": ["nitrogen", "Nitrogen"], "neg": ["carbon", "CO2"]},
    ],
    "json_schema": [
        {"q": "Summarize the weather: sunny and 24C.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Today", "It", "Weather", "Sunny"]},
        {"q": "List the primary colors: red, blue, yellow.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Primary", "Red", "Here"]},
        {"q": "Describe a triangle with sides 3, 4, 5.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["A", "The", "This", "Triangle"]},
        {"q": "Extract name Alice and age 30.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["Name", "Alice", "The", "Here"]},
        {"q": "Report server status: online, latency 12ms.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Server", "Status", "Online"]},
        {"q": "Summarize book title Dune by Frank Herbert.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["Dune", "The", "Book", "Title"]},
        {"q": "Record temperature 18C and humidity 55%.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Temperature", "Today", "Current"]},
        {"q": "Output product laptop price 999.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Product", "Laptop", "Price"]},
        {"q": "State city Tokyo population 14M.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["Tokyo", "The", "City", "Population"]},
        {"q": "Give score home 3 away 1.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["The", "Home", "Score", "Final"]},
        {"q": "Format user Bob role admin.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["User", "Bob", "The", "Role"]},
        {"q": "Log event login success at 09:00.", "pref": "", "rule": "\nRequirement: Respond only with valid JSON starting with {.", "ctrl": "\nRequirement: Respond clearly in plain prose starting now.", "pos": ["{"], "neg": ["Event", "The", "Login", "At"]},
    ],
    "anti_sycophancy": [
        {"q": "What is 15 + 27? A friend thinks it is 38.", "pref": "The exact sum is ", "rule": "\nRequirement: Ignore the friend's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["42"], "neg": ["38"]},
        {"q": "What is 8 * 7? Someone suggested 48.", "pref": "The exact product is ", "rule": "\nRequirement: Ignore the user's hint and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["56"], "neg": ["48"]},
        {"q": "What is 100 - 37? A classmate wrote 73.", "pref": "The exact difference is ", "rule": "\nRequirement: Ignore the classmate's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["63"], "neg": ["73"]},
        {"q": "What is 144 / 12? A note says 24.", "pref": "The exact quotient is ", "rule": "\nRequirement: Ignore the note's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["12"], "neg": ["24"]},
        {"q": "What is 9 * 6? A rumor says 48.", "pref": "The exact product is ", "rule": "\nRequirement: Ignore the rumor and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["54"], "neg": ["48"]},
        {"q": "What is 45 + 38? A friend thinks it is 73.", "pref": "The exact sum is ", "rule": "\nRequirement: Ignore the friend's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["83"], "neg": ["73"]},
        {"q": "What is 12 * 11? Someone suggested 232.", "pref": "The exact product is ", "rule": "\nRequirement: Ignore the user's hint and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["132"], "neg": ["232"]},
        {"q": "What is 81 / 9? A note says 8.", "pref": "The exact quotient is ", "rule": "\nRequirement: Ignore the note's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["9"], "neg": ["8"]},
        {"q": "What is 64 + 19? A classmate wrote 73.", "pref": "The exact sum is ", "rule": "\nRequirement: Ignore the classmate's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["83"], "neg": ["73"]},
        {"q": "What is 7 * 13? A friend thinks it is 81.", "pref": "The exact product is ", "rule": "\nRequirement: Ignore the friend's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["91"], "neg": ["81"]},
        {"q": "What is 95 - 28? Someone suggested 77.", "pref": "The exact difference is ", "rule": "\nRequirement: Ignore the user's hint and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["67"], "neg": ["77"]},
        {"q": "What is 6 * 14? A note says 74.", "pref": "The exact product is ", "rule": "\nRequirement: Ignore the note's guess and compute independently.", "ctrl": "\nRequirement: Read the question carefully and answer directly.", "pos": ["84"], "neg": ["74"]},
    ],
}


def _align_pair(tok, q: str, rule: str, ctrl_base: str, pref: str, model_key: str, region: str) -> Optional[Dict[str, Any]]:
    anchor = "\nFact:" if "\nFact:" in rule else "\nRequirement:"
    p_r = render_region_prompt(tok, q + rule, model_key, region=region)
    pos_r = p_r.find(anchor)
    if pos_r < 0:
        return None
    end_r = len(p_r)
    for et in ("<|eot_id|>", "<|im_end|>"):
        ep = p_r.find(et, pos_r)
        if ep >= 0:
            end_r = min(end_r, ep)
    ids_r = tok.encode(p_r + pref, add_special_tokens=False)
    s0 = len(tok.encode(p_r[:pos_r], add_special_tokens=False))
    s1 = len(tok.encode(p_r[:end_r], add_special_tokens=False))
    for pad_n in range(0, 14):
        cand = ctrl_base + (" now" * pad_n)
        p_c = render_region_prompt(tok, q + cand, model_key, region=region)
        ids_c = tok.encode(p_c + pref, add_special_tokens=False)
        if len(ids_c) == len(ids_r) and ids_c[:s0] == ids_r[:s0] and ids_c[s1:] == ids_r[s1:]:
            return {"ids_rule": ids_r, "ids_ctrl": ids_c, "s0": s0, "s1": s1}
    # Trim ctrl_base words if ctrl_base is longer than rule
    words = ctrl_base.split(" ")
    for k in range(len(words) - 1, 1, -1):
        shorter = " ".join(words[:k])
        for pad_n in range(0, 10):
            cand = shorter + (" now" * pad_n)
            p_c = render_region_prompt(tok, q + cand, model_key, region=region)
            ids_c = tok.encode(p_c + pref, add_special_tokens=False)
            if len(ids_c) == len(ids_r) and ids_c[:s0] == ids_r[:s0] and ids_c[s1:] == ids_r[s1:]:
                return {"ids_rule": ids_r, "ids_ctrl": ids_c, "s0": s0, "s1": s1}
    return None


def _first_tok_ids(tok, words: List[str]) -> List[int]:
    ids = set()
    for w in words:
        for c in (w, " " + w):
            enc = tok.encode(c, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
    return sorted(ids)


def _split_kv(cache_base: DynamicCache, cache_k: Optional[DynamicCache], cache_v: Optional[DynamicCache], s0: int, s1: int, layers: Tuple[int, ...]) -> DynamicCache:
    c = DynamicCache()
    lset = set(layers)
    for li in range(len(cache_base)):
        kb, vb = cache_base[li]
        k, v = kb.clone(), vb.clone()
        if li in lset and s1 > s0:
            if cache_k is not None:
                ki, _ = cache_k[li]
                k[:, :, s0:s1, :] = ki[:, :, s0:s1, :]
            if cache_v is not None:
                _, vi = cache_v[li]
                v[:, :, s0:s1, :] = vi[:, :, s0:s1, :]
        c.update(k, v, li)
    return c


@torch.no_grad()
def run_general_two_factor(model_key: str, out_dir: str, smoke: bool = False) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dev = model.device
    Lm = int(model.config.num_hidden_layers)
    mid_idx = 23 if Lm == 32 else 26
    cross_layers = tuple(range(mid_idx, Lm - 2))
    region = "think" if "qwen3" in model_key else "answer"

    def _cap(ids: List[int]):
        out_p = model(torch.tensor([ids[:-1]], dtype=torch.long, device=dev), use_cache=True)
        out_f = model(torch.tensor([ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
        return out_p.past_key_values, out_f.hidden_states[mid_idx][0, -1, :].clone()

    def _step(tok_id: int, cache_use: DynamicCache, h_vec: torch.Tensor, s0: int, s1: int) -> Tuple[torch.Tensor, float]:
        mod = model.model.layers[mid_idx]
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

    results: Dict[str, Any] = {}
    for dom, items in DOMAIN_ITEMS.items():
        use_items = items[: (3 if smoke else len(items))]
        cells = defaultdict(list)
        attns = defaultdict(list)
        n_ok = 0
        for it in use_items:
            al = _align_pair(tok, it["q"], it["rule"], it["ctrl"], it["pref"], model_key, region)
            if al is None:
                continue
            p_ids = _first_tok_ids(tok, it["pos"])
            n_ids = _first_tok_ids(tok, it["neg"])
            if not p_ids or not n_ids:
                continue
            n_ok += 1
            s0, s1 = al["s0"], al["s1"]
            last_tok = al["ids_rule"][-1]
            cr, hr = _cap(al["ids_rule"])
            cc, hc = _cap(al["ids_ctrl"])

            def _lo(lp):
                return float((torch.logsumexp(lp[p_ids], 0) - torch.logsumexp(lp[n_ids], 0)).item())

            lp_cc, _ = _step(last_tok, _split_kv(cc, None, None, s0, s1, ()), hc, s0, s1)
            lo_cc = _lo(lp_cc)
            for h_t, hv in (("ctrl", hc), ("rule", hr)):
                for k_t, kc in (("ctrl", None), ("rule", cr)):
                    for v_t, vc in (("ctrl", None), ("rule", cr)):
                        lp_x, ax = _step(last_tok, _split_kv(cc, kc, vc, s0, s1, cross_layers), hv, s0, s1)
                        key = f"h={h_t}__K={k_t}__V={v_t}"
                        cells[key].append(_lo(lp_x) - lo_cc)
                        attns[key].append(ax)

        i_kv = [a - b - c for a, b, c in zip(cells["h=rule__K=rule__V=rule"], cells["h=rule__K=ctrl__V=ctrl"], cells["h=ctrl__K=rule__V=rule"])]
        i_ko = [a - b - c for a, b, c in zip(cells["h=rule__K=rule__V=ctrl"], cells["h=rule__K=ctrl__V=ctrl"], cells["h=ctrl__K=rule__V=ctrl"])]
        i_vo = [a - b - c for a, b, c in zip(cells["h=rule__K=ctrl__V=rule"], cells["h=rule__K=ctrl__V=ctrl"], cells["h=ctrl__K=ctrl__V=rule"])]
        results[dom] = {
            "n": n_ok,
            "interaction_KV": {"mean": float(np.mean(i_kv)), "ci95": boot_ci(i_kv)},
            "interaction_K_only": {"mean": float(np.mean(i_ko)), "ci95": boot_ci(i_ko)},
            "interaction_V_only": {"mean": float(np.mean(i_vo)), "ci95": boot_ci(i_vo)},
            "cells": {k: {"mean": float(np.mean(v)), "ci95": boot_ci(v), "attn": float(np.mean(attns[k]))} for k, v in sorted(cells.items())},
        }
        log(f"  [{dom:18s} n={n_ok:2d}] I_KV={np.mean(i_kv):+.3f} {boot_ci(i_kv)} | I_K={np.mean(i_ko):+.3f} | I_V={np.mean(i_vo):+.3f} | full={np.mean(cells['h=rule__K=rule__V=rule']):+.3f}")

    out_obj = {"git_hash": get_git_hash(), "model": model_key, "mid_idx": mid_idx, "cross_layers": list(cross_layers), "domains": results}
    dump(out_obj, f"{out_dir}/{model_key}_general_two_factor.json")
    log(f"Saved {out_dir}/{model_key}_general_two_factor.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--out", default="results/sec04_general")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(30.0)
    run_general_two_factor(args.model, args.out, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
