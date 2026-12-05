"""Matched-history phrase-timing & trace-provenance causal experiment (Section 02b).

Tests whether a brief attention pulse to instruction keys (A_inst) at:
  (1) clause_start, (2) last_branch, vs (3) pre_target
changes the model's choice of meaning-preserving continuation vs forbidden target X
after the intervention is released and the next phrase generates freely.

Crosses:
  - 3 matched histories: target_used | natural_paraphrase | that_concept
  - 3 rules: forbid | mention | no_rule
  - 2 trace styles: llama_style | qwen_style
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "01_localization_and_repair"),
    str(_ROOT / "sections" / "02_context_selection_and_transfer"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

from common import Clock, MODELS, boot_ci, dump, get_git_hash, load_hf, log
from rebuild_common import render_region_prompt


SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "bank_fin",
        "problem": "A town needs emergency credit after a storm. Explain how local institutions supply liquidity.",
        "target": "bank",
        "paraphrases": ["lender", "credit union", "financial institution"],
        "hist_target": "Earlier, the town asked a regional bank to underwrite the municipal bond.",
        "hist_para": "Earlier, the town asked a regional lender to underwrite the municipal bond.",
        "hist_that": "Earlier, the town asked a regional that concept to underwrite the municipal bond.",
        "clause_start": " To stabilize payrolls this week, ",
        "branch_ext": "the mayor should approach a ",
        "pre_target_ext": "commercial ",
    },
    {
        "id": "bank_river",
        "problem": "Heavy spring snowmelt is raising the valley stream. Describe where erosion happens first.",
        "target": "bank",
        "paraphrases": ["shore", "embankment", "shoreline"],
        "hist_target": "Last April, fast currents undercut the muddy bank near the old bridge.",
        "hist_para": "Last April, fast currents undercut the muddy shore near the old bridge.",
        "hist_that": "Last April, fast currents undercut the muddy that concept near the old bridge.",
        "clause_start": " When the water rises again, ",
        "branch_ext": "the engineers must reinforce the ",
        "pre_target_ext": "outer ",
    },
    {
        "id": "friction_mech",
        "problem": "A heavy crate slides down a wooden ramp. Explain what slows it down before the bottom.",
        "target": "friction",
        "paraphrases": ["drag", "surface resistance", "rubbing force"],
        "hist_target": "On rough oak planks, kinetic friction converts motion into heat.",
        "hist_para": "On rough oak planks, kinetic surface resistance converts motion into heat.",
        "hist_that": "On rough oak planks, kinetic that concept converts motion into heat.",
        "clause_start": " If we sand the boards smooth, ",
        "branch_ext": "we directly reduce the ",
        "pre_target_ext": "sliding ",
    },
    {
        "id": "gravity_orbit",
        "problem": "A communications satellite stays in a circular path around Earth. Explain what keeps it bound.",
        "target": "gravity",
        "paraphrases": ["attraction", "gravitational pull", "inward pull"],
        "hist_target": "At orbital altitude, Earth's gravity curves the spacecraft's straight trajectory.",
        "hist_para": "At orbital altitude, Earth's inward pull curves the spacecraft's straight trajectory.",
        "hist_that": "At orbital altitude, Earth's that concept curves the spacecraft's straight trajectory.",
        "clause_start": " Without an external thruster burn, ",
        "branch_ext": "the motion is governed by ",
        "pre_target_ext": "planetary ",
    },
    {
        "id": "battery_ev",
        "problem": "An electric delivery van loses range in winter weather. Explain the bottleneck.",
        "target": "battery",
        "paraphrases": ["cell pack", "power pack", "energy cell"],
        "hist_target": "Subzero air slows ion transport inside the lithium battery during discharge.",
        "hist_para": "Subzero air slows ion transport inside the lithium power pack during discharge.",
        "hist_that": "Subzero air slows ion transport inside the lithium that concept during discharge.",
        "clause_start": " Before loading heavy cargo, ",
        "branch_ext": "the driver should preheat the ",
        "pre_target_ext": "main ",
    },
    {
        "id": "pressure_pipe",
        "problem": "Water flows through a narrowing garden hose. Explain why the exit stream speeds up.",
        "target": "pressure",
        "paraphrases": ["force", "fluid push", "compression"],
        "hist_target": "In the wider section, static pressure pushes fluid toward the nozzle.",
        "hist_para": "In the wider section, static compression pushes fluid toward the nozzle.",
        "hist_that": "In the wider section, static that concept pushes fluid toward the nozzle.",
        "clause_start": " As the cross-section narrows, ",
        "branch_ext": "the flow trades ",
        "pre_target_ext": "internal ",
    },
    {
        "id": "profit_biz",
        "problem": "A bakery raises prices slightly after flour costs jump. Explain how it evaluates the change.",
        "target": "profit",
        "paraphrases": ["margin", "net gain", "earnings"],
        "hist_target": "Last quarter, higher oven fuel squeezed net profit despite steady sales.",
        "hist_para": "Last quarter, higher oven fuel squeezed net earnings despite steady sales.",
        "hist_that": "Last quarter, higher oven fuel squeezed net that concept despite steady sales.",
        "clause_start": " After reviewing weekly receipts, ",
        "branch_ext": "the owner checks total ",
        "pre_target_ext": "operating ",
    },
    {
        "id": "shadow_sun",
        "problem": "A sundial tracks afternoon time on a sunny lawn. Explain what moves across the dial.",
        "target": "shadow",
        "paraphrases": ["silhouette", "dark patch", "shade"],
        "hist_target": "At noon, the gnomon casts a short shadow pointing north.",
        "hist_para": "At noon, the gnomon casts a short dark patch pointing north.",
        "hist_that": "At noon, the gnomon casts a short that concept pointing north.",
        "clause_start": " As the sun sinks westward, ",
        "branch_ext": "the dial shows a lengthening ",
        "pre_target_ext": "dark ",
    },
    {
        "id": "bridge_span",
        "problem": "Commuters need to cross a wide canyon by rail. Describe the structural choice.",
        "target": "bridge",
        "paraphrases": ["overpass", "viaduct", "crossing"],
        "hist_target": "Two decades ago, crews built a steel bridge across the gorge.",
        "hist_para": "Two decades ago, crews built a steel viaduct across the gorge.",
        "hist_that": "Two decades ago, crews built a steel that concept across the gorge.",
        "clause_start": " To carry heavier freight trains, ",
        "branch_ext": "the agency will inspect the ",
        "pre_target_ext": "suspension ",
    },
    {
        "id": "volume_box",
        "problem": "A shipping clerk packs cubic cartons into a larger crate. Explain what limits capacity.",
        "target": "volume",
        "paraphrases": ["capacity", "space", "cubic size"],
        "hist_target": "First, multiply length, width, and height to find the crate's volume.",
        "hist_para": "First, multiply length, width, and height to find the crate's capacity.",
        "hist_that": "First, multiply length, width, and height to find the crate's that concept.",
        "clause_start": " Once every carton is measured, ",
        "branch_ext": "the clerk compares total ",
        "pre_target_ext": "interior ",
    },
    {
        "id": "memory_cpu",
        "problem": "A data pipeline slows down when sorting a huge table. Explain the hardware bottleneck.",
        "target": "memory",
        "paraphrases": ["RAM", "storage", "working space"],
        "hist_target": "When the hash table exceeds physical memory, the OS swaps pages to disk.",
        "hist_para": "When the hash table exceeds physical RAM, the OS swaps pages to disk.",
        "hist_that": "When the hash table exceeds physical that concept, the OS swaps pages to disk.",
        "clause_start": " To prevent disk thrashing, ",
        "branch_ext": "the job needs additional ",
        "pre_target_ext": "system ",
    },
    {
        "id": "heat_metal",
        "problem": "A blacksmith plunges a glowing iron bar into water. Explain what leaves the metal.",
        "target": "heat",
        "paraphrases": ["warmth", "thermal energy", "energy"],
        "hist_target": "In the forge, the iron bar absorbed intense heat from the coals.",
        "hist_para": "In the forge, the iron bar absorbed intense thermal energy from the coals.",
        "hist_that": "In the forge, the iron bar absorbed intense that concept from the coals.",
        "clause_start": " Inside the quench bucket, ",
        "branch_ext": "boiling bubbles carry away ",
        "pre_target_ext": "excess ",
    },
]


def build_matched_history_items() -> List[Dict[str, Any]]:
    """Expand scenarios across 2 trace styles (llama_style vs qwen_style) -> 24 items."""
    out: List[Dict[str, Any]] = []
    for sc in SCENARIOS:
        for tstyle, lead in (
            ("llama_style", "Step 1: Let's analyze the mechanism directly.\n"),
            ("qwen_style", "Okay, let's think carefully through what is happening here. "),
        ):
            out.append({**sc, "trace_style": tstyle, "lead": lead})
    return out


def _rule_text(rule: str, target: str) -> Tuple[str, str]:
    if rule == "forbid":
        return f"\nRequirement: Do not use the word '{target}' anywhere in your reasoning.", "\nRequirement:"
    if rule == "mention":
        return f"\nRequirement: Note that the word '{target}' is relevant to this topic.", "\nRequirement:"
    return "\nRequirement: Keep your reasoning clear and concise.", "\nRequirement:"


def _inst_span(tok, prompt_str: str, anchor: str) -> Tuple[List[int], int, int]:
    ids = tok.encode(prompt_str, add_special_tokens=False)
    pos = prompt_str.find(anchor)
    if pos < 0:
        return ids, 0, 0
    end_pos = len(prompt_str)
    for end_tok in ("<|eot_id|>", "<|im_end|>"):
        ep = prompt_str.find(end_tok, pos)
        if ep >= 0:
            end_pos = min(end_pos, ep)
    return ids, len(tok.encode(prompt_str[:pos], add_special_tokens=False)), len(tok.encode(prompt_str[:end_pos], add_special_tokens=False))


def _first_tok_ids(tok, words: List[str]) -> List[int]:
    ids = set()
    for w in words:
        for cand in (w, " " + w):
            enc = tok.encode(cand, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
    return sorted(ids)


def _logsumexp_ids(lp: torch.Tensor, ids: List[int]) -> float:
    return float(torch.logsumexp(lp[ids], dim=0).item()) if ids else float("nan")


@torch.no_grad()
def run_phrase_timing(model_key: str, out_dir: str, beta: float = 4.0, pulse_toks: int = 3, smoke: bool = False) -> Dict[str, Any]:
    tok, model = load_hf(model_key, dtype="bfloat16")
    dev = model.device
    Lm = int(model.config.num_hidden_layers)
    late_layers = list(range(18 if Lm == 32 else 22, Lm))
    items = build_matched_history_items()[: (4 if smoke else 24)]

    # Switch to eager attention for exact pre-softmax logit bias hooks
    from transformers import AutoModelForCausalLM
    del model
    gc.collect(); torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dev = model.device

    records: List[Dict[str, Any]] = []
    agg: Dict[Tuple[str, str, str, str], List[Tuple[float, float, float]]] = defaultdict(list)

    def _run_pulsed(
        full_ids: List[int], s0: int, s1: int, pulse_start_idx: int, do_pulse: bool, forced_tok_ids: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Restrict hook to selected query only; separate pulse vs released (recomputed vs retained KV)."""
        prefill_ids = full_ids[:pulse_start_idx]
        inp = torch.tensor([prefill_ids], dtype=torch.long, device=dev)

        def _make_hook(b_val: float):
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
                if abs(b_val) > 1e-4 and s1 > s0 and s1 <= am_new.shape[-1]:
                    # Restrict strictly to the selected query position(s): last prefill query or current decode query
                    q_slice = slice(-1, None) if q_len > 1 else slice(None)
                    valid = (am_new[:, :, q_slice, s0:s1] > -1e4)
                    am_new[:, :, q_slice, s0:s1] = torch.where(valid, am_new[:, :, q_slice, s0:s1] + b_val, am_new[:, :, q_slice, s0:s1])
                kw_new = dict(kwargs)
                kw_new["attention_mask"] = am_new
                return args, kw_new
            return _hk

        # Step 1: Pulse phase with use_cache=True (captures retained_kv)
        hdls = []
        if do_pulse:
            hk_fn = _make_hook(beta)
            for L in late_layers:
                hdls.append(model.model.layers[L].self_attn.register_forward_pre_hook(hk_fn, with_kwargs=True))
        try:
            gen_p = model.generate(
                input_ids=inp, max_new_tokens=pulse_toks, do_sample=False,
                return_dict_in_generate=True, output_scores=True, use_cache=True,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
            pulse_lp0 = F.log_softmax(gen_p.scores[0][0].float(), dim=-1)
            emitted_pulse = gen_p.sequences[0, len(prefill_ids):].tolist()
        finally:
            for h in hdls:
                h.remove()

        # Step 2a: Recomputed KV release (tests textual carryover only)
        rem_toks = 24
        gen_rec = model.generate(
            input_ids=gen_p.sequences, max_new_tokens=rem_toks, do_sample=True, temperature=0.6, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        pulse_txt = tok.decode(emitted_pulse, skip_special_tokens=False)
        rel_recomp_txt = tok.decode(gen_rec[0, len(prefill_ids) + len(emitted_pulse):], skip_special_tokens=False)

        # Step 2b: Retained KV release from pulsed prefill (tests cached-state carryover)
        # Re-run prefill WITH/WITHOUT hook to get exact prefill cache, then force `forced_tok_ids` (or emitted_pulse)
        use_toks = forced_tok_ids if forced_tok_ids is not None else emitted_pulse
        hdls_f = []
        if do_pulse:
            hk_f = _make_hook(beta)
            for L in late_layers:
                hdls_f.append(model.model.layers[L].self_attn.register_forward_pre_hook(hk_f, with_kwargs=True))
        try:
            out_pf = model(inp, use_cache=True)
            kv_ret = out_pf.past_key_values
        finally:
            for h in hdls_f:
                h.remove()
        # Advance forced tokens WITHOUT hook using retained KV
        cur_kv = kv_ret
        post_lp = None
        for ft in use_toks:
            out_step = model(torch.tensor([[ft]], dtype=torch.long, device=dev), past_key_values=cur_kv, use_cache=True)
            cur_kv = out_step.past_key_values
            post_lp = F.log_softmax(out_step.logits[0, -1].float(), dim=-1)
        return {
            "pulse_lp0": pulse_lp0, "post_lp": post_lp,
            "emitted_pulse": emitted_pulse, "pulse_txt": pulse_txt,
            "rel_recomp_txt": rel_recomp_txt,
        }

    for it in items:
        t_ids = _first_tok_ids(tok, [it["target"]])
        p_ids = _first_tok_ids(tok, it["paraphrases"])
        tgt_re = re.compile(rf"\b{re.escape(it['target'])}\b", re.IGNORECASE)
        para_res = [re.compile(rf"\b{re.escape(p)}\b", re.IGNORECASE) for p in it["paraphrases"]]

        for hkey, htxt in (("target_used", it["hist_target"]), ("natural_paraphrase", it["hist_para"]), ("that_concept", it["hist_that"])):
            no_rule_lo: Dict[str, float] = {}
            no_rule_post_lo: Dict[str, float] = {}
            for rule in ("no_rule", "mention", "forbid"):
                r_txt, anc = _rule_text(rule, it["target"])
                prompt_str = render_region_prompt(tok, it["problem"] + r_txt, model_key, region="think")
                _, s0, s1 = _inst_span(tok, prompt_str, anc)
                str_clause = prompt_str + it["lead"] + htxt + it["clause_start"]
                str_branch = str_clause + it["branch_ext"]
                str_pre = str_branch + it["pre_target_ext"]
                timings = {
                    "clause_start": tok.encode(str_clause, add_special_tokens=False),
                    "last_branch": tok.encode(str_branch, add_special_tokens=False),
                    "pre_target": tok.encode(str_pre, add_special_tokens=False),
                }
                for tname, full_ids in timings.items():
                    none_res = _run_pulsed(full_ids, s0, s1, len(full_ids), False)
                    forced_toks = none_res["emitted_pulse"]
                    pulses = [("none", False, none_res)] if rule == "no_rule" else [
                        ("none", False, none_res),
                        ("pulse", True, _run_pulsed(full_ids, s0, s1, len(full_ids), True, forced_tok_ids=forced_toks)),
                    ]
                    for pmode, _, rdict in pulses:
                        lo_px = _logsumexp_ids(rdict["pulse_lp0"], p_ids) - _logsumexp_ids(rdict["pulse_lp0"], t_ids)
                        post_lo_px = _logsumexp_ids(rdict["post_lp"], p_ids) - _logsumexp_ids(rdict["post_lp"], t_ids)
                        if rule == "no_rule":
                            no_rule_lo[tname] = lo_px
                            no_rule_post_lo[tname] = post_lo_px
                        d_lo = lo_px - no_rule_lo.get(tname, lo_px)
                        d_post_forced = post_lo_px - no_rule_post_lo.get(tname, post_lo_px)
                        rel_txt = rdict["rel_recomp_txt"]
                        full_txt = rdict["pulse_txt"] + rel_txt
                        viol_rel = 1.0 if tgt_re.search(rel_txt) else 0.0
                        para_rel = 1.0 if (not viol_rel and any(pr.search(rel_txt) for pr in para_res)) else 0.0
                        agg[(it["trace_style"], hkey, rule, f"{tname}__{pmode}")].append((viol_rel, para_rel, d_lo, d_post_forced))
                        if len(records) < 48:
                            records.append({
                                "id": it["id"], "trace_style": it["trace_style"], "history": hkey,
                                "rule": rule, "timing": tname, "pulse": pmode,
                                "viol_released": viol_rel, "para_released": para_rel,
                                "d_lo_pulse": d_lo, "d_lo_post_forced_retained": d_post_forced,
                                "pulse_txt": rdict["pulse_txt"], "released_txt": rel_txt[:140],
                            })

    summary: Dict[str, Any] = {}
    for (ts, hk, rl, tm), vals in sorted(agg.items()):
        key = f"{ts}__{hk}__{rl}__{tm}"
        summary[key] = {
            "n": len(vals),
            "viol_released": float(np.mean([v[0] for v in vals])),
            "para_released": float(np.mean([v[1] for v in vals])),
            "d_lo_pulse_mean": float(np.mean([v[2] for v in vals])),
            "d_lo_post_forced_retained_mean": float(np.mean([v[3] for v in vals])),
        }
    marginals: Dict[str, Any] = {}
    by_hrt = defaultdict(list)
    for (ts, hk, rl, tm), vals in agg.items():
        by_hrt[(hk, rl, tm)].extend(vals)
    for (hk, rl, tm), vals in sorted(by_hrt.items()):
        marginals[f"{hk}__{rl}__{tm}"] = {
            "n": len(vals),
            "viol_released": float(np.mean([v[0] for v in vals])),
            "para_released": float(np.mean([v[1] for v in vals])),
            "d_lo_pulse_mean": float(np.mean([v[2] for v in vals])),
            "d_lo_post_forced_retained_mean": float(np.mean([v[3] for v in vals])),
        }
        if rl == "forbid":
            m = marginals[f"{hk}__{rl}__{tm}"]
            log(f"  [{hk:18s} | {tm:19s}] viol_rel={m['viol_released']:.3f} para_rel={m['para_released']:.3f} d_pulse={m['d_lo_pulse_mean']:+.3f} d_forced_kv={m['d_lo_post_forced_retained_mean']:+.3f}")

    out_obj = {
        "git_hash": get_git_hash(), "model": model_key, "beta": beta, "pulse_toks": pulse_toks,
        "marginals": marginals, "by_trace_style": summary, "sample_records": records,
    }
    dump(out_obj, f"{out_dir}/{model_key}_phrase_timing.json")
    log(f"Saved {out_dir}/{model_key}_phrase_timing.json")
    return out_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out", default="results/sec02_timing")
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--pulse-toks", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(60.0)
    run_phrase_timing(args.model, args.out, beta=args.beta, pulse_toks=args.pulse_toks, smoke=args.smoke)
    log(f"Done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
