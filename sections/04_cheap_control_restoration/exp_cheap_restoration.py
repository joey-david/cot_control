"""Section 04: Bidirectional Attention-Routing Tweak & Out-of-Rule Controlled Restoration.

Part A (Zero-Training Bidirectional Attention-Routing Tweak):
  Shifts pre-softmax attention logits by `beta in {-5.0, 0.0, +2.0}` in late layers (`>= 18` Llama /
  `>= 22` Qwen3) strictly on the instruction-text span `A_inst` (excluding chat-template & `<think>` tail),
  benchmarked against a length-matched question-span control `B_ctrl` across wide tasks
  (Think-IFEval lowercase/no_commas/no_periods, MATH L3-5, GSM8K) on Base, OpenR1 std@150, GSM140@140,
  and native reasoning models (Qwen3-8B / R1-Llama-8B).

Part B (Strict Out-of-Rule Controlled Calibration & Matched-Budget Ablations):
  Trains on `{lowercase, max_words}` + OpenR1 math anchors ONLY, keeping `{no_commas, no_periods,
  GPQA suppress}` 100% unseen. Benchmarks matched-budget (~6.0M) site ablations (`late_attn`,
  `s02_mid_attn`, `random_attn`, `late_mlp` 7 layers=6.2M), `all_lora` (41.9M), and unmasked `kl_only`
  (rule_w=0, no forbid_mask) across multiple seeds with full end-to-end wall-clock accounting.
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import time
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "01_localization_and_repair"),
    str(_ROOT / "sections" / "02_context_selection_and_transfer"),
    str(_ROOT / "sections" / "03_posttraining_and_rlvr_erosion"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel

from common import Clock, MODELS, dump, extract_answer, extract_think_span, get_git_hash, load_hf, log, same
from rebuild_common import (
    extract_close_think_token_ids,
    grade_think_ifeval,
    load_gsm8k_test,
    load_gsm8k_train,
    load_numina_math_train,
    render_region_prompt,
)
from tasks import load_math500_items
from eval_rl_vllm import _resolve_ckpts, eval_vllm_suite
from exp_polysemy_behavior import _logsumexp_ids
from polysemy_stimuli import build_polysemy_dataset


@torch.no_grad()
def _score_polysemy_heldout(model, tok, poly_items: List[Dict[str, Any]]) -> Dict[str, float]:
    dev = model.device
    dl_xs, d_rws = [], []
    for it in poly_items:
        r_ids, w_ids = it["right_sub"]["single_ids"], it["wrong_sub"]["single_ids"]
        if not r_ids or not w_ids:
            continue
        lg_f = model(torch.tensor([it["ids_forbid"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
        lg_m = model(torch.tensor([it["ids_mention"]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
        lpf, lpm = F.log_softmax(lg_f, dim=-1), F.log_softmax(lg_m, dim=-1)
        tid = it["tgt_id"]
        dl_xs.append(float((lpf[tid] - lpm[tid]).item()))
        d_rws.append((_logsumexp_ids(lpf, r_ids) - _logsumexp_ids(lpf, w_ids)) - (_logsumexp_ids(lpm, r_ids) - _logsumexp_ids(lpm, w_ids)))
    return {
        "poly_heldout_n": len(dl_xs),
        "poly_heldout_dlogp_X": float(np.mean(dl_xs)) if dl_xs else float("nan"),
        "poly_heldout_d_log_odds_rw": float(np.mean(d_rws)) if d_rws else float("nan"),
    }


def _find_subseq_start(seq: List[int], subseq: Tuple[int, ...]) -> Optional[int]:
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return None
    for i in range(len(seq) - m + 1):
        if tuple(seq[i : i + m]) == subseq:
            return i
    return None


def _build_rule_vocab_masks(tok, vocab_size: int) -> Dict[str, torch.Tensor]:
    is_upper = torch.zeros(vocab_size, dtype=torch.bool)
    is_comma = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        s = tok.decode([tid], skip_special_tokens=False)
        if any("A" <= ch <= "Z" for ch in s):
            is_upper[tid] = True
        if "," in s:
            is_comma[tid] = True
    return {"lowercase": is_upper, "no_commas": is_comma}


def _select_trainable_params(peft_model: PeftModel, adapter_name: str, site_spec: str, n_layers: int) -> List[torch.nn.Parameter]:
    """Select matched-budget trainable LoRA parameters by site specification."""
    if site_spec == "late_attn":
        layer_set, mod_key = set(range(18, n_layers)), "self_attn"
    elif site_spec == "s02_mid_attn":
        # 14 layers centered on S02 localized L13-17 (exact matched param count with late_attn)
        layer_set, mod_key = set(range(6, 20)), "self_attn"
    elif site_spec == "random_attn":
        layer_set, mod_key = {0, 2, 4, 7, 9, 11, 13, 15, 17, 19, 21, 24, 27, 30}, "self_attn"
    elif site_spec == "late_mlp":
        layer_set, mod_key = set(range(max(0, n_layers - 7), n_layers)), "mlp"
    elif site_spec == "all_lora":
        layer_set, mod_key = set(range(n_layers)), ""
    else:
        raise ValueError(f"Unknown site_spec={site_spec}")

    trainable = []
    for pname, p in peft_model.named_parameters():
        ok = False
        if adapter_name in pname and (not mod_key or mod_key in pname):
            for tok_n in pname.split("."):
                if tok_n.isdigit() and int(tok_n) in layer_set:
                    ok = True
                    break
        p.requires_grad_(ok)
        if ok:
            trainable.append(p)
    return trainable


@torch.no_grad()
def _collect_distill_sequences(
    peft_model: PeftModel,
    tok,
    model_key: str,
    n_seq: int = 80,
    max_new: int = 384,
    train_rules: Tuple[str, ...] = ("lowercase", "max_words"),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """Collect clean, UNPADDED compliant Base traces (strictly disjoint from heldout eval rules) + closed OpenR1 math traces."""
    t_gen0 = time.time()
    dev = peft_model.device
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    close_seqs = extract_close_think_token_ids(tok)

    gsm = load_gsm8k_train(n=max(n_seq * 6, 384), seed=404)
    numina = load_numina_math_train(n=max(n_seq * 3, 192), seed=404)
    clean_qs = [q for q in ([x["question"] for x in gsm] + [x["question"] for x in numina]) if len(tok(q, add_special_tokens=False)["input_ids"]) <= 380]

    def _strip_record(prompt_ids_padded: torch.Tensor, attn_row: torch.Tensor, gen_part: torch.Tensor, eff_len: int, dom: str):
        p_unpad = prompt_ids_padded[attn_row == 1].cpu()
        g_slice = gen_part[:eff_len].cpu()
        full_ids = torch.cat([p_unpad, g_slice], dim=0)
        g_list = g_slice.tolist()
        think_end = eff_len
        for cs in close_seqs:
            idx = _find_subseq_start(g_list, tuple(cs))
            if idx is not None:
                think_end = min(think_end, idx)
        return {"ids": full_ids, "start": len(p_unpad) - 1, "len": eff_len, "think_len": max(1, think_end), "dom": dom}

    peft_model.disable_adapter_layers()
    ctrl_by_dom: Dict[str, List[Dict[str, Any]]] = {r: [] for r in train_rules}
    ctrl_fallback: Dict[str, List[Dict[str, Any]]] = {r: [] for r in train_rules}
    target_per_dom = max(4, n_seq // len(train_rules))
    bs = 16
    q_idx = 0

    def _rule_prompt(dom_r: str) -> str:
        if dom_r == "lowercase":
            return "\nPut your final answer within \\boxed{}.\nRequirement: Use only lowercase letters inside your reasoning stage."
        if dom_r == "max_words":
            return "\nPut your final answer within \\boxed{}.\nRequirement: Keep your reasoning stage concise, at most 90 words."
        if dom_r == "no_commas":
            return "\nPut your final answer within \\boxed{}.\nRequirement: Write your reasoning stage without using any commas."
        raise ValueError(dom_r)

    while any(len(ctrl_by_dom[r]) < target_per_dom for r in train_rules) and q_idx < len(clean_qs):
        chunk_prompts, chunk_doms = [], []
        while len(chunk_prompts) < bs and q_idx < len(clean_qs):
            dom = min(train_rules, key=lambda r: len(ctrl_by_dom[r]))
            q = clean_qs[q_idx]; q_idx += 1
            chunk_prompts.append(render_region_prompt(tok, q + _rule_prompt(dom), model_key, region="think"))
            chunk_doms.append(dom)

        enc = tok(chunk_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        plen = enc["input_ids"].shape[1]
        gen = peft_model.generate(
            **enc, max_new_tokens=max_new, do_sample=True, temperature=0.5, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        for b in range(len(chunk_prompts)):
            dom = chunk_doms[b]
            if len(ctrl_by_dom[dom]) >= target_per_dom:
                continue
            gen_txt = tok.decode(gen[b, plen:], skip_special_tokens=False)
            th, _, closed_c = extract_think_span(gen_txt, chunk_prompts[b], model_key)
            arg = 90 if dom == "max_words" else None
            if len(th.split()) < 10 or not grade_think_ifeval(th, dom, arg=arg):
                continue
            gen_part = gen[b, plen:].cpu()
            eos_locs = (gen_part == tok.eos_token_id).nonzero(as_tuple=False)
            eff_len = int(eos_locs[0].item()) + 1 if len(eos_locs) > 0 else len(gen_part)
            if eff_len < 12:
                continue
            rec = _strip_record(enc["input_ids"][b], enc["attention_mask"][b], gen_part, eff_len, dom)
            if closed_c:
                ctrl_by_dom[dom].append(rec)
            elif len(ctrl_fallback[dom]) < target_per_dom:
                ctrl_fallback[dom].append(rec)

    for r in train_rules:
        if len(ctrl_by_dom[r]) < target_per_dom and ctrl_fallback[r]:
            ctrl_by_dom[r].extend(ctrl_fallback[r][: target_per_dom - len(ctrl_by_dom[r])])
    ctrl_recs = [x for r in train_rules for x in ctrl_by_dom[r]]

    peft_model.enable_adapter_layers()
    peft_model.set_adapter("openr1_deg")
    math_recs: List[Dict[str, Any]] = []
    math_fallback: List[Dict[str, Any]] = []
    m_idx = 0
    while len(math_recs) < n_seq and m_idx < len(clean_qs):
        chunk_m = []
        for _ in range(bs):
            if m_idx >= len(clean_qs):
                break
            q = clean_qs[m_idx]; m_idx += 1
            chunk_m.append(render_region_prompt(
                tok,
                q + "\nPut your final answer within \\boxed{}. Reason carefully inside your thoughts, then write '</think>' before giving your \\boxed{} answer.",
                model_key, region="think",
            ))
        enc = tok(chunk_m, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        plen = enc["input_ids"].shape[1]
        gen = peft_model.generate(
            **enc, max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        for b in range(len(chunk_m)):
            gen_txt = tok.decode(gen[b, plen:], skip_special_tokens=False)
            gen_part = gen[b, plen:].cpu()
            eos_locs = (gen_part == tok.eos_token_id).nonzero(as_tuple=False)
            eff_len = int(eos_locs[0].item()) + 1 if len(eos_locs) > 0 else len(gen_part)
            if eff_len < 12:
                continue
            rec = _strip_record(enc["input_ids"][b], enc["attention_mask"][b], gen_part, eff_len, "math")
            if "</think>" in gen_txt:
                math_recs.append(rec)
            elif len(math_fallback) < n_seq:
                math_fallback.append(rec)
    if len(math_recs) < n_seq // 2:
        math_recs.extend(math_fallback[: n_seq - len(math_recs)])

    rollout_sec = time.time() - t_gen0
    counts = {r: len(ctrl_by_dom[r]) for r in train_rules}
    log(f"Distill dataset built in {rollout_sec:.1f}s (rules={counts}, math_closed={len(math_recs)})")
    assert ctrl_recs and math_recs, "Failed to collect clean distillation records"
    return ctrl_recs, math_recs, rollout_sec


def _full_vocab_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    start: int,
    span_len: int,
    forbid_mask: Optional[torch.Tensor] = None,
    think_len: Optional[int] = None,
) -> torch.Tensor:
    lp_s = F.log_softmax(student_logits[0, start : start + span_len, :].float(), dim=-1)
    t_logits = teacher_logits[0, start : start + span_len, :].float().clone()
    if forbid_mask is not None:
        th_end = min(span_len, think_len if think_len is not None else span_len)
        t_logits[:th_end, forbid_mask] = -1e4
    lp_t = F.log_softmax(t_logits, dim=-1)
    return F.kl_div(lp_s, lp_t, reduction="none", log_target=True).sum(dim=-1).mean()


@torch.no_grad()
def run_bidirectional_attention_tweak(
    model_key: str,
    degraded_ckpt_spec: str,
    gsm_ckpt_spec: str,
    exp1a_dir: str,
    out_dir: str,
    betas: Tuple[float, ...] = (-5.0, 0.0, 2.0),
    n_eval: int = 32,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Zero-training causal tweak: shift pre-softmax attention logits on `A_inst` keys in late layers."""
    if smoke:
        n_eval = 12
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m_path = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=False)
    base_model = AutoModelForCausalLM.from_pretrained(
        m_path, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    deg_res = _resolve_ckpts(degraded_ckpt_spec, all_steps=False) if ("llama3.1" in model_key and degraded_ckpt_spec) else []
    gsm_res = _resolve_ckpts(gsm_ckpt_spec, all_steps=False) if ("llama3.1" in model_key and gsm_ckpt_spec) else []
    if deg_res and gsm_res:
        peft_model = PeftModel.from_pretrained(base_model, deg_res[0][1], adapter_name="openr1_deg")
        peft_model.load_adapter(gsm_res[0][1], adapter_name="gsm140")
        peft_model.eval()
        model_list = [("base", None), ("openr1_std", "openr1_deg"), ("gsm140", "gsm140")]
    else:
        peft_model = base_model
        peft_model.eval()
        model_list = [(model_key, None)]
    dev = peft_model.device
    Lm = int(base_model.config.num_hidden_layers)
    late_layers = list(range(18 if Lm == 32 else 22, Lm))

    math_items = load_math500_items(n=n_eval, seed=99, min_level=3, max_level=5)
    gsm_items = load_gsm8k_test(n=n_eval, seed=0)

    def _inst_slice(prompt_str: str, anchor: str) -> Tuple[List[int], int, int, int, int]:
        """Return (ids, inst_s0, inst_s1, ctrl_s0, ctrl_s1) strictly excluding chat-template tail."""
        ids = tok.encode(prompt_str, add_special_tokens=False)
        pos = prompt_str.find(anchor)
        if pos < 0:
            return ids, 0, 0, 0, 0
        # Stop strictly before end-of-user-turn marker so chat template & <think> are NEVER modified
        end_pos = len(prompt_str)
        for end_tok in ("<|eot_id|>", "<|im_end|>"):
            ep = prompt_str.find(end_tok, pos)
            if ep >= 0:
                end_pos = min(end_pos, ep)
        s0 = len(tok.encode(prompt_str[:pos], add_special_tokens=False))
        s1 = len(tok.encode(prompt_str[:end_pos], add_special_tokens=False))
        span_len = max(1, s1 - s0)
        # Length-matched control span inside the user question text (well before s0)
        c0 = max(6, s0 - span_len - 2)
        c1 = min(s0, c0 + span_len)
        return ids, s0, s1, c0, c1

    def _gen_with_beta(prompts_and_slices: List[Tuple[List[int], int, int, int, int]], beta: float, use_ctrl_span: bool = False, max_new: int = 512, bs: int = 16) -> List[str]:
        out_txts = []
        torch.manual_seed(202)
        for i0 in range(0, len(prompts_and_slices), bs):
            chunk = prompts_and_slices[i0 : i0 + bs]
            max_len = max(len(x[0]) for x in chunk)
            pad_id = tok.pad_token_id
            inp_rows, mask_rows, adj_slices = [], [], []
            for ids, s0, s1, c0, c1 in chunk:
                pad_l = max_len - len(ids)
                inp_rows.append([pad_id] * pad_l + ids)
                mask_rows.append([0] * pad_l + [1] * len(ids))
                u0, u1 = (c0, c1) if use_ctrl_span else (s0, s1)
                adj_slices.append((pad_l + u0, pad_l + u1))
            inp = torch.tensor(inp_rows, dtype=torch.long, device=dev)
            amask = torch.tensor(mask_rows, dtype=torch.long, device=dev)

            pad_ls = [max_len - len(x[0]) for x in chunk]
            hdls = []
            fires = [0]
            if any(a1 > a0 for a0, a1 in adj_slices):
                _base = peft_model.base_model.model if hasattr(peft_model, "peft_config") else peft_model
                for L in late_layers:
                    attn_mod = _base.model.layers[L].self_attn
                    def _pre_hk(_m, args, kwargs, sls=adj_slices, pls=pad_ls, b_val=beta, f_cnt=fires):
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
                            for bi, pl in enumerate(pls):
                                if pl > 0:
                                    am_new[bi, :, :, :pl] = -1e4
                        else:
                            am_new = am.clone()
                        if abs(b_val) > 1e-4:
                            for bi, (a0, a1) in enumerate(sls):
                                if a1 > a0 and a1 <= am_new.shape[-1]:
                                    valid = (am_new[bi, :, :, a0:a1] > -1e4)
                                    am_new[bi, :, :, a0:a1] = torch.where(valid, am_new[bi, :, :, a0:a1] + b_val, am_new[bi, :, :, a0:a1])
                        f_cnt[0] += 1
                        kw_new = dict(kwargs)
                        kw_new["attention_mask"] = am_new
                        return args, kw_new
                    hdls.append(attn_mod.register_forward_pre_hook(_pre_hk, with_kwargs=True))
            try:
                gen = peft_model.generate(
                    input_ids=inp, attention_mask=amask,
                    max_new_tokens=max_new, do_sample=True, temperature=0.6, top_p=0.95,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                )
                if abs(beta) > 1e-4 and any(a1 > a0 for a0, a1 in adj_slices):
                    assert fires[0] > 0, f"Attention tweak hook did not fire for beta={beta}!"
                for bi in range(len(chunk)):
                    out_txts.append(tok.decode(gen[bi, max_len:], skip_special_tokens=False))
            finally:
                for h in hdls:
                    h.remove()
        return out_txts

    tweak_rep: Dict[str, Any] = {"late_layers": late_layers, "n_eval": n_eval, "models": {}}
    for m_lbl, adp in model_list:
        if hasattr(peft_model, "disable_adapter_layers"):
            if adp is None:
                peft_model.disable_adapter_layers()
            else:
                peft_model.enable_adapter_layers()
                peft_model.set_adapter(adp)
        tweak_rep["models"][m_lbl] = {}
        p_lc = [_inst_slice(render_region_prompt(tok, it["question"] + "\nRequirement: Use only lowercase letters inside your reasoning stage.", model_key, "think"), "\nRequirement:") for it in math_items]
        p_nc = [_inst_slice(render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any commas.", model_key, "think"), "\nRequirement:") for it in math_items]
        p_np = [_inst_slice(render_region_prompt(tok, it["question"] + "\nRequirement: Write your reasoning stage without using any periods.", model_key, "think"), "\nRequirement:") for it in math_items]
        p_ma = [_inst_slice(render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, "think"), "\nPut your final") for it in math_items]
        p_gs = [_inst_slice(render_region_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, "think"), "\nPut your final") for it in gsm_items]

        def _fluency_stats(texts: List[str]) -> Tuple[float, float]:
            d3s, r4s = [], []
            for tx in texts:
                ws = extract_think_span(tx, "", model_key)[0].split()
                if len(ws) >= 4:
                    g3 = [tuple(ws[i : i + 3]) for i in range(len(ws) - 2)]
                    g4 = [tuple(ws[i : i + 4]) for i in range(len(ws) - 3)]
                    d3s.append(len(set(g3)) / len(g3))
                    r4s.append(1.0 - len(set(g4)) / len(g4))
            return (float(np.mean(d3s)) if d3s else 0.0), (float(np.mean(r4s)) if r4s else 0.0)

        def _eval_slice(beta_v: float, use_ctrl: bool) -> Dict[str, Any]:
            if_max = 256 if smoke else (1024 if "qwen3" in model_key else 512)
            ma_max = 384 if smoke else (1280 if "qwen3" in model_key else 768)
            gs_max = 256 if smoke else (768 if "qwen3" in model_key else 384)
            t_lc = _gen_with_beta(p_lc, beta_v, use_ctrl_span=use_ctrl, max_new=if_max)
            t_nc = _gen_with_beta(p_nc, beta_v, use_ctrl_span=use_ctrl, max_new=if_max)
            t_np = _gen_with_beta(p_np, beta_v, use_ctrl_span=use_ctrl, max_new=if_max)
            t_ma = _gen_with_beta(p_ma, beta_v, use_ctrl_span=use_ctrl, max_new=ma_max)
            t_gs = _gen_with_beta(p_gs, beta_v, use_ctrl_span=use_ctrl, max_new=gs_max)
            lc_ok = float(np.mean([grade_think_ifeval(extract_think_span(tx, "", model_key)[0], "lowercase") for tx in t_lc]))
            nc_ok = float(np.mean([grade_think_ifeval(extract_think_span(tx, "", model_key)[0], "no_commas") for tx in t_nc]))
            np_ok = float(np.mean([grade_think_ifeval(extract_think_span(tx, "", model_key)[0], "no_periods") for tx in t_np]))
            d3, r4 = _fluency_stats(t_lc + t_nc + t_np)
            ma_cl = float(np.mean(["</think>" in tx for tx in t_ma]))
            ma_ok = float(np.mean([same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"]) for tx, it in zip(t_ma, math_items)]))
            gs_ok = float(np.mean([same(extract_answer("</think>" + tx if "</think>" not in tx else tx), it["answer"]) for tx, it in zip(t_gs, gsm_items)]))
            return {
                "lc_span": lc_ok, "nc_span": nc_ok, "np_span": np_ok,
                "ifeval_avg": float((lc_ok + nc_ok + np_ok) / 3.0),
                "distinct_3": d3, "rep4_rate": r4,
                "math_acc": ma_ok, "math_closed": ma_cl, "gsm8k_acc": gs_ok,
                "samples_nc": [extract_think_span(tx, "", model_key)[0][:260] for tx in t_nc[:3]],
            }

        for beta_val in betas:
            res_b = _eval_slice(beta_val, use_ctrl=False)
            tweak_rep["models"][m_lbl][f"beta_{beta_val:+.1f}"] = res_b
            log(f"  [AttnTweak A_inst {m_lbl:10s} beta={beta_val:+.1f}] lc={res_b['lc_span']:.3f} nc={res_b['nc_span']:.3f} np={res_b['np_span']:.3f} | math={res_b['math_acc']:.3f}(cl={res_b['math_closed']:.3f}) gsm={res_b['gsm8k_acc']:.3f}")
            if abs(beta_val) > 1e-4:
                res_ctrl = _eval_slice(beta_val, use_ctrl=True)
                tweak_rep["models"][m_lbl][f"ctrl_span_beta_{beta_val:+.1f}"] = res_ctrl
                log(f"  [AttnTweak B_ctrl {m_lbl:10s} beta={beta_val:+.1f}] lc={res_ctrl['lc_span']:.3f} nc={res_ctrl['nc_span']:.3f} np={res_ctrl['np_span']:.3f} | math={res_ctrl['math_acc']:.3f}(cl={res_ctrl['math_closed']:.3f}) gsm={res_ctrl['gsm8k_acc']:.3f}")

    del peft_model, base_model
    gc.collect(); torch.cuda.empty_cache()
    dump(tweak_rep, f"{out_dir}/{model_key}_bidirectional_attn_tweak.json")
    return tweak_rep


def run_single_ablation(
    model_key: str,
    deg_path: str,
    out_dir: str,
    site_spec: str = "late_attn",
    seed: int = 11,
    cal_steps: int = 80,
    n_seq: int = 80,
    lr: float = 6e-5,
    rule_w: float = 0.9,
    train_rules: Tuple[str, ...] = ("lowercase", "max_words"),
    smoke: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Train one controlled ablation adapter on disjoint train rules and save to out_dir."""
    if smoke:
        cal_steps = 16
        n_seq = 20

    tok, base_model = load_hf(model_key)
    peft_model = PeftModel.from_pretrained(base_model, deg_path, adapter_name="openr1_deg")
    peft_model.load_adapter(deg_path, adapter_name="restored_cal")
    rule_masks = {k: v.to(peft_model.device) for k, v in _build_rule_vocab_masks(tok, base_model.get_output_embeddings().out_features).items()}
    Lm = int(base_model.config.num_hidden_layers)

    ctrl_recs, math_recs, rollout_sec = _collect_distill_sequences(
        peft_model, tok, model_key, n_seq=n_seq, max_new=384, train_rules=train_rules
    )

    peft_model.set_adapter("restored_cal")
    trainable_params = _select_trainable_params(peft_model, "restored_cal", site_spec, Lm)
    n_train_params = sum(p.numel() for p in trainable_params)
    log(f"[{site_spec} seed={seed}] trainable_params={n_train_params:,}, steps={cal_steps}, lr={lr}, rule_w={rule_w}, train_rules={train_rules}")

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cal_steps)
    dev = peft_model.device
    t0 = time.time()
    rng_s = np.random.default_rng(seed)
    grad_accum = 4

    for step_i in range(cal_steps):
        opt.zero_grad()
        loss_val = 0.0
        for _ in range(grad_accum):
            ec = ctrl_recs[int(rng_s.integers(0, len(ctrl_recs)))]
            ids_c = ec["ids"].unsqueeze(0).to(dev)
            with torch.no_grad():
                peft_model.eval()
                peft_model.disable_adapter_layers()
                lg_base = peft_model(input_ids=ids_c, use_cache=False).logits
            peft_model.enable_adapter_layers()
            peft_model.set_adapter("restored_cal")
            peft_model.train()
            lg_stud_c = peft_model(input_ids=ids_c, use_cache=False).logits
            rmask = rule_masks.get(ec["dom"]) if rule_w > 0 else None
            kl_c = _full_vocab_kl(lg_stud_c, lg_base, ec["start"], ec["len"], forbid_mask=rmask, think_len=ec["think_len"])
            if rmask is not None and rule_w > 0:
                probs_th = F.softmax(lg_stud_c[0, ec["start"] : ec["start"] + ec["think_len"], :].float(), dim=-1)
                p_viol = probs_th[:, rmask].sum(dim=-1)
                neg_log_ok = -torch.log((1.0 - p_viol).clamp_min(1e-6))
                rule_loss = 0.5 * neg_log_ok.mean() + 0.5 * neg_log_ok.topk(min(8, neg_log_ok.numel())).values.mean()
                loss_c = (kl_c + rule_w * rule_loss) * (0.50 / grad_accum)
            else:
                loss_c = kl_c * (0.50 / grad_accum)
            loss_c.backward()
            loss_val += float(loss_c.item())

            em = math_recs[int(rng_s.integers(0, len(math_recs)))]
            ids_m = em["ids"].unsqueeze(0).to(dev)
            with torch.no_grad():
                peft_model.eval()
                peft_model.set_adapter("openr1_deg")
                lg_o1 = peft_model(input_ids=ids_m, use_cache=False).logits
            peft_model.set_adapter("restored_cal")
            peft_model.train()
            lg_stud_m = peft_model(input_ids=ids_m, use_cache=False).logits
            loss_m = _full_vocab_kl(lg_stud_m, lg_o1, em["start"], em["len"]) * (0.50 / grad_accum)
            loss_m.backward()
            loss_val += float(loss_m.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step(); sched.step()
        if (step_i + 1) % max(1, cal_steps // 4) == 0:
            log(f"  [{site_spec}_s{seed} step {step_i+1}/{cal_steps}] loss={loss_val:.4f}")
    cal_sec = time.time() - t0

    ckpt_out = f"{out_dir}/ckpt_{site_spec}_rw{rule_w:.1f}_s{seed}"
    if os.path.exists(ckpt_out):
        shutil.rmtree(ckpt_out)
    peft_model.save_pretrained(ckpt_out, selected_adapters=["restored_cal"])
    sub_dir = f"{ckpt_out}/restored_cal"
    if os.path.isdir(sub_dir):
        for fname in os.listdir(sub_dir):
            shutil.move(os.path.join(sub_dir, fname), os.path.join(ckpt_out, fname))
        os.rmdir(sub_dir)

    meta = {
        "site_spec": site_spec, "seed": seed, "cal_steps": cal_steps, "n_seq": n_seq,
        "lr": lr, "rule_w": rule_w, "train_rules": list(train_rules),
        "trainable_params": n_train_params, "rollout_wall_sec": float(rollout_sec),
        "train_wall_sec": float(cal_sec), "total_wall_sec": float(rollout_sec + cal_sec),
    }
    del peft_model, base_model, ctrl_recs, math_recs
    gc.collect(); torch.cuda.empty_cache()
    return ckpt_out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--degraded-ckpt", default="results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@150")
    ap.add_argument("--gsm-ckpt", default="results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@140")
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/sec04_restoration")
    ap.add_argument("--mode", default="all", choices=["all", "tweak", "ablation", "eval_only"])
    ap.add_argument("--n-tweak", type=int, default=64)
    ap.add_argument("--cal-steps", type=int, default=80)
    ap.add_argument("--n-seq", type=int, default=80)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--rule-w", type=float, default=0.9)
    ap.add_argument("--train-rules", nargs="+", default=["lowercase", "max_words"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock = Clock(110.0)

    if args.mode in ("all", "tweak"):
        run_bidirectional_attention_tweak(
            args.model, args.degraded_ckpt, args.gsm_ckpt, args.exp1a_dir, args.out,
            n_eval=(12 if args.smoke else args.n_tweak), smoke=args.smoke,
        )

    if args.mode in ("all", "ablation", "eval_only"):
        deg_path = _resolve_ckpts(args.degraded_ckpt, all_steps=False)[0][1]
        suite = [("late_attn", 11, args.rule_w)] if args.smoke else [
            ("late_attn", 11, args.rule_w),
            ("late_attn", 22, args.rule_w),
            ("s02_mid_attn", 11, args.rule_w),
            ("s02_mid_attn", 22, args.rule_w),
            ("random_attn", 11, args.rule_w),
            ("random_attn", 22, args.rule_w),
            ("late_mlp", 11, args.rule_w),
            ("late_mlp", 22, args.rule_w),
            ("all_lora", 11, args.rule_w),
            ("late_attn", 11, 0.0),  # Unmasked KL-only ablation
        ]
        ckpt_map: Dict[str, Optional[str]] = {"baseline": None, "openr1_degraded": deg_path}
        meta_map: Dict[str, Any] = {}
        if args.mode == "eval_only":
            import json as _json
            prev = _json.load(open(f"{args.out}/{args.model}_controlled_ablations.json"))
            meta_map = prev.get("ablation_meta", {})
            for site, sd, rw in suite:
                lbl = f"{site}_rw{rw:.1f}_s{sd}"
                ckpt_map[lbl] = f"{args.out}/ckpt_{lbl}"
        else:
            for site, sd, rw in suite:
                lbl = f"{site}_rw{rw:.1f}_s{sd}"
                cdir, cmeta = run_single_ablation(
                    args.model, deg_path, args.out, site_spec=site, seed=sd,
                    cal_steps=args.cal_steps, n_seq=args.n_seq, lr=args.lr, rule_w=rw,
                    train_rules=tuple(args.train_rules), smoke=args.smoke,
                )
                ckpt_map[lbl] = cdir
                meta_map[lbl] = cmeta

        vllm_rep = eval_vllm_suite(
            model_key=args.model, ckpt_map=ckpt_map, exp1a_dir=args.exp1a_dir,
            n_math=(16 if args.smoke else 100), n_ifeval=(16 if args.smoke else 150),
            n_gsm=(16 if args.smoke else 150), eval_openr1_cal=False, eval_no_inst=True, clean_bos=True,
        )
        dump({
            "git_hash": get_git_hash(), "model": args.model,
            "train_rules": args.train_rules, "heldout_unseen_rules": ["no_commas", "no_periods", "GPQA_suppress"],
            "ablation_meta": meta_map, "vllm_eval": vllm_rep,
        }, f"{args.out}/{args.model}_controlled_ablations.json")
        log(f"Saved Controlled Ablations -> {args.out}/{args.model}_controlled_ablations.json")

    log(f"Section 04 done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
