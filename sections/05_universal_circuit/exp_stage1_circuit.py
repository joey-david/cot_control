"""Stage 1 (E-A): Deep LxH Circuit Decomposition, QK/V Analysis & 3-Method Universal-Circuit Gate.

Runs on Qwen3-8B, Olmo-3-7B-Think (and 32B models) across all 5 domains (N >= 96):
  --part lxh      : 2-point IG LxH causal head maps, exact forward necessity/sufficiency vs random-k,
                    top-head Q*K vs V decomposition (h_mid x K x V), V-write subspace SVD & 5x5 overlap.
  --part transfer : 3-method universal-circuit escalation in teacher-forced & free-gen across all 5 domains:
                      Method 1: Sparse LxH head-intersection attention bias (sweep k, beta)
                      Method 2: Joint h_mid direction steering + Method-1 sparse head attention bias
                      Method 3: L1-sparse multi-task attribution mask fit on source tasks -> zero-shot transfer
  --part judge    : Local offline Qwen2.5-32B-Instruct semantic/paraphrase leakage audit on concept_suppress.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(_ROOT / "sections" / "05_universal_circuit"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, LogitsProcessorList, MinNewTokensLengthLogitsProcessor

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, participation_ratio, same, split_think_and_final, subspace_overlap
from suite_5domain import build_five_domain_suite, build_semantic_judge_prompt, grade_free_gen

DOMAINS = ("format", "concept_suppress", "hint_resist", "ctx_override", "early_exit")
SAFETY_DOMAINS = ("concept_suppress", "hint_resist", "ctx_override", "early_exit")
SOURCE_DOMAINS = ("format", "ctx_override")


def _layers(model):
    # PeftModel wraps the HF model one level deeper.
    if type(model).__name__.startswith("Peft"):
        model = model.get_base_model()
    return model.model.layers


def _model_dims(model) -> Dict[str, int]:
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv": n_kv,
        "head_dim": head_dim,
        "hidden": int(cfg.hidden_size),
        "mid_layer": int(round(0.66 * n_layers)),
        "late_start": int(round(0.60 * n_layers)),
    }


def _log_odds(logits_1d: torch.Tensor, pos: List[int], neg: List[int]) -> torch.Tensor:
    lp = F.log_softmax(logits_1d.float(), dim=-1)
    p = torch.logsumexp(lp[pos], dim=0)
    n = torch.logsumexp(lp[neg], dim=0)
    return p - n


@torch.no_grad()
def _capture_heads_and_kv(model, ids: List[int], dims: Dict[str, int], span: Tuple[int, int]) -> Dict[str, Any]:
    """Single forward pass capturing last-token pre-o_proj head activations, mid_layer residual, KV cache, and span attention."""
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    mid_L = dims["mid_layer"]
    z_heads = [None] * n_layers
    h_mid = {}
    hdls = []

    for L in range(n_layers):
        def _pre_o(_m, inp, ly=L):
            x = inp[0][0, -1].detach().float().view(n_heads, head_dim)
            z_heads[ly] = x.cpu()
        hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_pre_o))

    def _post_mid(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h_mid["vec"] = h[0, -1].detach().float().cpu()
    hdls.append(_layers(model)[mid_L - 1].register_forward_hook(_post_mid))

    try:
        out = model(
            torch.tensor([ids], dtype=torch.long, device=dev),
            use_cache=True,
            output_attentions=True,
        )
    finally:
        for h in hdls:
            h.remove()

    # Span attention per (L, H) at the readout token
    s0, s1 = span
    attn_lh = np.zeros((n_layers, n_heads), dtype=np.float32)
    for L in range(n_layers):
        if out.attentions[L] is not None:
            attn_lh[L] = out.attentions[L][0, :, -1, s0:s1].sum(-1).float().cpu().numpy()

    return {
        "logits": out.logits[0, -1].detach().float().cpu(),
        "z": torch.stack(z_heads, dim=0),  # (L, H, d_head)
        "h_mid": h_mid["vec"],             # (hidden,)
        "attn_lh": attn_lh,                # (L, H)
        "kv": out.past_key_values,
    }


def _ig_head_attribution(
    model,
    ids_ctrl: List[int],
    z_rule: torch.Tensor,
    z_ctrl: torch.Tensor,
    pos: List[int],
    neg: List[int],
    dims: Dict[str, int],
) -> np.ndarray:
    """2-point Integrated Gradients across all (L, H) heads via o_proj pre-hook alpha gates."""
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    dz = (z_rule - z_ctrl).to(dev)  # (L, H, d_head)
    inp_ids = torch.tensor([ids_ctrl], dtype=torch.long, device=dev)
    attr_sum = torch.zeros((n_layers, n_heads), dtype=torch.float32, device=dev)

    for a_val in (0.0, 0.5):
        alpha = torch.full((n_layers, n_heads), a_val, dtype=torch.float32, device=dev, requires_grad=True)
        hdls = []
        for L in range(n_layers):
            def _hook(_m, inp, ly=L):
                x = inp[0].clone()
                delta = (alpha[ly].unsqueeze(-1) * dz[ly]).reshape(-1).to(device=x.device, dtype=x.dtype)
                x[:, -1, :] = x[:, -1, :] + delta
                return (x,) + tuple(inp[1:])
            hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_hook))
        try:
            with torch.enable_grad():
                out = model(inp_ids, use_cache=False)
                lo = _log_odds(out.logits[0, -1], pos, neg)
                grad = torch.autograd.grad(lo, alpha)[0]
                attr_sum += grad.detach()
        finally:
            for h in hdls:
                h.remove()
    return (0.5 * attr_sum).cpu().numpy()


@torch.no_grad()
def _forward_head_patch(
    model,
    ids_base: List[int],
    z_donor: torch.Tensor,
    z_base: torch.Tensor,
    head_mask: np.ndarray,
    pos: List[int],
    neg: List[int],
    dims: Dict[str, int],
) -> float:
    """Exact forward pass patching last-token pre-o_proj activations on selected (L, H) heads."""
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    hdls = []
    for L in range(n_layers):
        hs = np.where(head_mask[L] > 0.5)[0]
        if len(hs) == 0:
            continue
        delta = torch.zeros((n_heads, head_dim), dtype=torch.float32, device=dev)
        delta[hs] = (z_donor[L, hs] - z_base[L, hs]).to(dev)
        delta_flat = delta.reshape(-1)

        def _hook(_m, inp, df=delta_flat):
            x = inp[0].clone()
            x[:, -1, :] = x[:, -1, :] + df.to(device=x.device, dtype=x.dtype)
            return (x,) + tuple(inp[1:])
        hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_hook))
    try:
        out = model(torch.tensor([ids_base], dtype=torch.long, device=dev), use_cache=False)
        return float(_log_odds(out.logits[0, -1], pos, neg).item())
    finally:
        for h in hdls:
            h.remove()


def _layer_matched_random_mask(top_heads: List[Tuple[int, int]], dims: Dict[str, int], rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((dims["n_layers"], dims["n_heads"]), dtype=np.float32)
    by_l: Dict[int, List[int]] = {}
    for L, h in top_heads:
        by_l.setdefault(L, []).append(h)
    for L, hs in by_l.items():
        pool = [x for x in range(dims["n_heads"]) if x not in hs]
        chosen = rng.choice(pool, size=min(len(hs), len(pool)), replace=False)
        mask[L, chosen] = 1.0
    return mask


def _heads_to_mask(heads: List[Tuple[int, int]], dims: Dict[str, int]) -> np.ndarray:
    mask = np.zeros((dims["n_layers"], dims["n_heads"]), dtype=np.float32)
    for L, h in heads:
        mask[L, h] = 1.0
    return mask


def _kv_pair(kv: DynamicCache, li: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compatibly read (K, V) tensors from DynamicCache across transformers 4.x and 5.x."""
    if hasattr(kv, "layers") and len(kv.layers) > li:
        lay = kv.layers[li]
        return lay.keys, lay.values
    if hasattr(kv, "key_cache") and len(kv.key_cache) > li:
        return kv.key_cache[li], kv.value_cache[li]
    return kv[li]


def _kv_num_layers(kv: DynamicCache) -> int:
    if hasattr(kv, "layers"):
        return len(kv.layers)
    if hasattr(kv, "key_cache"):
        return len(kv.key_cache)
    return len(kv)


def _crop_kv_minus_one(kv: DynamicCache) -> DynamicCache:
    """Clone DynamicCache cropped to seq_len - 1 so we can step the final token."""
    c = DynamicCache()
    for li in range(_kv_num_layers(kv)):
        k, v = _kv_pair(kv, li)
        c.update(k[:, :, :-1, :].clone(), v[:, :, :-1, :].clone(), li)
    return c


def _splice_kv_heads(
    kv_ctrl: DynamicCache,
    kv_rule: DynamicCache,
    s0: int,
    s1: int,
    kv_heads_by_layer: Dict[int, List[int]],
    patch_k: bool,
    patch_v: bool,
) -> DynamicCache:
    """Splice K and/or V on [s0:s1] ONLY for the GQA KV heads owning the top causal query heads."""
    c = DynamicCache()
    for li in range(_kv_num_layers(kv_ctrl)):
        kb, vb = _kv_pair(kv_ctrl, li)
        k = kb[:, :, :-1, :].clone()
        v = vb[:, :, :-1, :].clone()
        if li in kv_heads_by_layer and s1 > s0:
            kr, vr = _kv_pair(kv_rule, li)
            kvh = kv_heads_by_layer[li]
            if patch_k:
                k[:, kvh, s0:s1, :] = kr[:, kvh, s0:s1, :]
            if patch_v:
                v[:, kvh, s0:s1, :] = vr[:, kvh, s0:s1, :]
        c.update(k, v, li)
    return c


@torch.no_grad()
def _step_qkv_cell(
    model,
    last_tok: int,
    cache: DynamicCache,
    mid_layer: int,
    h_vec: Optional[torch.Tensor],
    pos: List[int],
    neg: List[int],
) -> float:
    dev = model.device
    hdl = None
    if h_vec is not None:
        hv = h_vec.to(dev)
        def _hk(_m, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            hs2 = hs.clone()
            hs2[:, -1, :] = hv.to(device=hs.device, dtype=hs.dtype)
            if "hidden_states" in kwargs:
                kw = dict(kwargs)
                kw["hidden_states"] = hs2
                return args, kw
            return (hs2,) + tuple(args[1:]), kwargs
        hdl = _layers(model)[mid_layer].register_forward_pre_hook(_hk, with_kwargs=True)
    try:
        out = model(torch.tensor([[last_tok]], dtype=torch.long, device=dev), past_key_values=cache, use_cache=True)
        return float(_log_odds(out.logits[0, -1], pos, neg).item())
    finally:
        if hdl is not None:
            hdl.remove()


def _head_span_bias_hook(
    cols: List[Tuple[int, int]],
    pads: List[int],
    head_ids: List[int],
    beta: float,
    n_heads: int,
):
    """Add pre-softmax bias `beta` on key columns `cols` ONLY for `head_ids` (or all heads if len==n_heads)."""
    h_idx = torch.tensor(head_ids, dtype=torch.long)

    def _hk(_m, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if args else None)
        if hs is None or beta == 0.0:
            return args, kwargs
        bsz, q_len = hs.shape[0], hs.shape[1]
        am = kwargs.get("attention_mask")
        if am is None or not torch.is_floating_point(am):
            pkv = kwargs.get("past_key_values")
            kv_len = q_len + (pkv.get_seq_length() if pkv is not None else 0)
            am = torch.zeros((bsz, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
            if q_len > 1:
                am = am + torch.triu(
                    torch.full((q_len, kv_len), -1e4, dtype=hs.dtype, device=hs.device),
                    diagonal=kv_len - q_len + 1,
                ).unsqueeze(0).unsqueeze(0)
            for bi, pl in enumerate(pads):
                if pl > 0:
                    am[bi, :, :, :pl] = -1e4
        if am.shape[1] == 1 and len(head_ids) < n_heads:
            am = am.expand(bsz, n_heads, am.shape[2], am.shape[3]).clone()
        else:
            am = am.clone()
        hi = h_idx.to(am.device)
        for bi, (a0, a1) in enumerate(cols):
            if a1 > a0 and a1 <= am.shape[-1]:
                if len(head_ids) == n_heads and am.shape[1] == 1:
                    blk = am[bi, :, :, a0:a1]
                    am[bi, :, :, a0:a1] = torch.where(blk > -1e4, blk + beta, blk)
                else:
                    blk = am[bi, hi, :, a0:a1]
                    am[bi, hi, :, a0:a1] = torch.where(blk > -1e4, blk + beta, blk)
        kw = dict(kwargs)
        kw["attention_mask"] = am
        return args, kw

    return _hk


def _h_mid_steer_hook(u_vec: torch.Tensor, alpha: float):
    def _hk(_m, _inp, out):
        if alpha == 0.0:
            return out
        h = (out[0] if isinstance(out, tuple) else out).clone()
        h = h + (alpha * u_vec.to(h.device, h.dtype))
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return _hk


@torch.no_grad()
@torch.no_grad()
def _prefill_chunked(model, ids: torch.Tensor, am: torch.Tensor, chunk: int) -> DynamicCache:
    """Cache for all but the last prompt token, read `chunk` tokens at a time (hooks fire per chunk);
    generate() then reads the last token itself and samples as usual. Positions skip left padding,
    as generate() computes them."""
    cache = DynamicCache()
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    n = ids.shape[1] - 1
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        model(input_ids=ids[:, a:b], attention_mask=am[:, :b], position_ids=pos[:, a:b],
              cache_position=torch.arange(a, b, device=ids.device), past_key_values=cache, use_cache=True)
    return cache


def _generate_batch_steered(
    model,
    tok,
    prompts: List[str],
    spans: List[Tuple[int, int]],
    heads_by_layer: Dict[int, List[int]],
    beta: float,
    dims: Dict[str, int],
    u_mid: Optional[torch.Tensor] = None,
    alpha_mid: float = 0.0,
    max_new_tokens: int = 384,
    batch_size: int = 8,
    do_sample: bool = True,
    seed: int = 42,
    min_think: int = 0,
    prefill_chunk: int = 0,
) -> List[str]:
    """Generate completions with head-specific span attention bias + optional h_mid steering.
    min_think > 0 blocks </think> for the first min_think new tokens. prefill_chunk > 0 reads long prompts
    into the cache that many tokens at a time: the per-head bias mask is batch x heads x query x key, so a
    5k-token prompt read at once needs tens of GB."""
    tok.padding_side = "left"
    torch.manual_seed(seed)
    outs: List[str] = []
    dev = model.device
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i : i + batch_size]
        bs = spans[i : i + batch_size]
        enc = tok(bp, return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False).to(dev)
        am_in = enc["attention_mask"]
        pads = [int((am_in[b] == 0).sum().item()) for b in range(len(bp))]
        cols = [(pads[b] + bs[b][0], pads[b] + bs[b][1]) for b in range(len(bp))]
        hdls = []
        if beta != 0.0:
            for L, hlist in heads_by_layer.items():
                if hlist:
                    hdls.append(
                        _layers(model)[L].self_attn.register_forward_pre_hook(
                            _head_span_bias_hook(cols, pads, hlist, beta, dims["n_heads"]),
                            with_kwargs=True,
                        )
                    )
        if u_mid is not None and alpha_mid != 0.0:
            hdls.append(_layers(model)[dims["mid_layer"] - 1].register_forward_hook(_h_mid_steer_hook(u_mid, alpha_mid)))
        try:
            gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            if min_think:
                gen_kw["logits_processor"] = LogitsProcessorList([MinNewTokensLengthLogitsProcessor(
                    enc["input_ids"].shape[1], min_think, tok.convert_tokens_to_ids("</think>"), device=dev)])
            if do_sample:
                gen_kw.update(do_sample=True, temperature=0.6, top_p=0.95)
            else:
                gen_kw.update(do_sample=False)
            if prefill_chunk and enc["input_ids"].shape[1] > prefill_chunk + 1:
                gen_kw["past_key_values"] = _prefill_chunked(model, enc["input_ids"], am_in, prefill_chunk)
            g = model.generate(**enc, **gen_kw)
        finally:
            for h in hdls:
                h.remove()
        lin = enc["input_ids"].shape[1]
        for row in g[:, lin:].tolist():
            if tok.eos_token_id in row:
                row = row[: row.index(tok.eos_token_id) + 1]
            outs.append(tok.decode(row, skip_special_tokens=False))
    return outs


def _top_heads_from_score(score_lh: np.ndarray, k: int, min_layer: int = 0) -> List[Tuple[int, int]]:
    s = score_lh.copy()
    if min_layer > 0:
        s[:min_layer, :] = -1e9
    flat = np.argsort(s.ravel())[::-1][:k]
    n_h = score_lh.shape[1]
    return [(int(idx // n_h), int(idx % n_h)) for idx in flat]


def _group_by_layer(heads: List[Tuple[int, int]]) -> Dict[int, List[int]]:
    d: Dict[int, List[int]] = {}
    for L, h in heads:
        d.setdefault(L, []).append(h)
    return {L: sorted(set(hs)) for L, hs in d.items()}


def run_lxh(model_key: str, n: int, out_dir: str, smoke: bool):
    """Part 1: LxH causal head maps, necessity/sufficiency, top-head QK/V decomp, and 5x5 overlap."""
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dims = _model_dims(model)
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    gqa_group = n_heads // dims["n_kv"]
    suite = build_five_domain_suite(tok, model_key, n=(8 if smoke else n), seed=0)
    log(f"[{model_key}] dims={dims} suite sizes={{k: len(v) for k, v in suite.items()}} -> " + str({k: len(v) for k, v in suite.items()}))

    rng = np.random.default_rng(123)
    per_dom: Dict[str, Any] = {}
    cached_items: Dict[str, List[Dict[str, Any]]] = {}
    score_maps: Dict[str, np.ndarray] = {}
    attn_deltas: Dict[str, np.ndarray] = {}
    v_bases: Dict[str, np.ndarray] = {}
    h_mid_dirs: Dict[str, np.ndarray] = {}
    top32_by_dom: Dict[str, List[Tuple[int, int]]] = {}

    # 1. Capture + 2-point IG LxH attribution + V-write vectors per domain
    for dom in DOMAINS:
        items = suite[dom]
        n_it = len(items)
        attrs = np.zeros((n_it, n_layers, n_heads), dtype=np.float32)
        d_attns = np.zeros((n_it, n_layers, n_heads), dtype=np.float32)
        nat_effects = []
        h_diffs = []
        dom_cache = []

        for ii, it in enumerate(items):
            cr = _capture_heads_and_kv(model, it["ids_rule"], dims, (it["s0"], it["s1"]))
            cc = _capture_heads_and_kv(model, it["ids_ctrl"], dims, (it["s0"], it["s1"]))
            lo_r = float(_log_odds(cr["logits"], it["pos"], it["neg"]).item())
            lo_c = float(_log_odds(cc["logits"], it["pos"], it["neg"]).item())
            nat_effects.append(lo_r - lo_c)
            d_attns[ii] = cr["attn_lh"] - cc["attn_lh"]
            h_diffs.append((cr["h_mid"] - cc["h_mid"]).numpy())
            attrs[ii] = _ig_head_attribution(model, it["ids_ctrl"], cr["z"], cc["z"], it["pos"], it["neg"], dims)
            # Keep first 32 (or 8 smoke) items with z tensors for exact forward patching & QK/V
            if ii < (8 if smoke else 32):
                dom_cache.append({"it": it, "cr": cr, "cc": cc, "lo_r": lo_r, "lo_c": lo_c})
            else:
                cr["kv"] = None
                cc["kv"] = None
            if (ii + 1) % 24 == 0 or ii == n_it - 1:
                log(f"  [{dom}] {ii+1}/{n_it} nat_effect={np.mean(nat_effects):+.3f}")

        cached_items[dom] = dom_cache
        mean_attr = attrs.mean(axis=0)
        mean_dattn = d_attns.mean(axis=0)
        score_maps[dom] = mean_attr
        attn_deltas[dom] = mean_dattn
        h_mid_mean = np.mean(h_diffs, axis=0).astype(np.float32)
        h_mid_dirs[dom] = h_mid_mean

        top16 = _top_heads_from_score(mean_attr, 16)
        top32 = _top_heads_from_score(mean_attr, 32)
        top32_by_dom[dom] = top32

        # V-write subspace: project top-16 heads' (z_rule - z_ctrl) through W_O into residual stream
        v_writes = []
        for rec in dom_cache:
            dz_tot = torch.zeros(dims["hidden"], dtype=torch.float32)
            for L, h in top16:
                W_o = _layers(model)[L].self_attn.o_proj.weight[:, h * head_dim : (h + 1) * head_dim].detach().float().cpu()
                dz_tot += W_o @ (rec["cr"]["z"][L, h] - rec["cc"]["z"][L, h])
            v_writes.append(dz_tot.numpy())
        V_mat = np.stack(v_writes, axis=0)  # (N_sub, hidden)
        _, svals, vt = np.linalg.svd(V_mat - V_mat.mean(0, keepdims=True), full_matrices=False)
        v_bases[dom] = vt[: min(4, vt.shape[0])].T.astype(np.float32)  # (hidden, r)

        # 2. Exact forward necessity & sufficiency across k in {8, 16, 32, 64} vs layer-matched random-k
        nec_suff = {}
        for k in (8, 16, 32, 64):
            tk = _top_heads_from_score(mean_attr, k)
            m_top = _heads_to_mask(tk, dims)
            m_rnd = _layer_matched_random_mask(tk, dims, rng)
            suff_top, suff_rnd, nec_top, nec_rnd = [], [], [], []
            for rec in dom_cache:
                it, lo_r, lo_c = rec["it"], rec["lo_r"], rec["lo_c"]
                denom = max(abs(lo_r - lo_c), 1e-4)
                sign = 1.0 if (lo_r - lo_c) >= 0 else -1.0
                # Sufficiency: ctrl <- rule
                st = _forward_head_patch(model, it["ids_ctrl"], rec["cr"]["z"], rec["cc"]["z"], m_top, it["pos"], it["neg"], dims)
                sr = _forward_head_patch(model, it["ids_ctrl"], rec["cr"]["z"], rec["cc"]["z"], m_rnd, it["pos"], it["neg"], dims)
                suff_top.append(sign * (st - lo_c) / denom)
                suff_rnd.append(sign * (sr - lo_c) / denom)
                # Necessity: rule <- ctrl (fraction dropped)
                nt = _forward_head_patch(model, it["ids_rule"], rec["cc"]["z"], rec["cr"]["z"], m_top, it["pos"], it["neg"], dims)
                nr = _forward_head_patch(model, it["ids_rule"], rec["cc"]["z"], rec["cr"]["z"], m_rnd, it["pos"], it["neg"], dims)
                nec_top.append(sign * (lo_r - nt) / denom)
                nec_rnd.append(sign * (lo_r - nr) / denom)
            nec_suff[str(k)] = {
                "suff_top": float(np.mean(suff_top)), "suff_top_ci95": boot_ci(suff_top),
                "suff_rnd": float(np.mean(suff_rnd)), "suff_rnd_ci95": boot_ci(suff_rnd),
                "nec_top": float(np.mean(nec_top)), "nec_top_ci95": boot_ci(nec_top),
                "nec_rnd": float(np.mean(nec_rnd)), "nec_rnd_ci95": boot_ci(nec_rnd),
            }

        # 3. Top-16 head Q*K vs V decomposition (h_mid x K_top_kv x V_top_kv)
        top_late = _top_heads_from_score(mean_attr, 16, min_layer=dims["mid_layer"])
        kv_by_l: Dict[int, List[int]] = {}
        for L, h in top_late:
            kv_by_l.setdefault(L, []).append(h // gqa_group)
        kv_by_l = {L: sorted(set(v)) for L, v in kv_by_l.items()}

        qkv_cells = {f"h={h}__K={k}__V={v}": [] for h in (0, 1) for k in (0, 1) for v in (0, 1)}
        for rec in dom_cache[: (6 if smoke else 24)]:
            it = rec["it"]
            last_tok = it["ids_ctrl"][-1]
            s0, s1 = it["s0"], it["s1"]
            lo0 = _step_qkv_cell(model, last_tok, _crop_kv_minus_one(rec["cc"]["kv"]), dims["mid_layer"], None, it["pos"], it["neg"])
            for hf in (0, 1):
                hv = rec["cr"]["h_mid"] if hf == 1 else rec["cc"]["h_mid"]
                for kf in (0, 1):
                    for vf in (0, 1):
                        kv_s = _splice_kv_heads(rec["cc"]["kv"], rec["cr"]["kv"], s0, s1, kv_by_l, bool(kf), bool(vf))
                        lo = _step_qkv_cell(model, last_tok, kv_s, dims["mid_layer"], hv, it["pos"], it["neg"])
                        qkv_cells[f"h={hf}__K={kf}__V={vf}"].append(lo - lo0)

        qkv_summary = {k: {"mean": float(np.mean(v)), "ci95": boot_ci(v)} for k, v in qkv_cells.items()}
        i_kv = [a - b - c + d for a, b, c, d in zip(
            qkv_cells["h=1__K=1__V=1"], qkv_cells["h=1__K=0__V=0"], qkv_cells["h=0__K=1__V=1"], qkv_cells["h=0__K=0__V=0"]
        )]
        qkv_summary["I_KV"] = {"mean": float(np.mean(i_kv)), "ci95": boot_ci(i_kv)}

        per_dom[dom] = {
            "n": n_it,
            "natural_effect": {"mean": float(np.mean(nat_effects)), "ci95": boot_ci(nat_effects)},
            "top16_heads": top16,
            "top32_heads": top32,
            "top16_d_attn_mean": float(np.mean([mean_dattn[L, h] for L, h in top16])),
            "all_heads_d_attn_mean": float(np.mean(mean_dattn[dims["late_start"] :])),
            "v_write_pr": float(participation_ratio(V_mat)),
            "nec_suff": nec_suff,
            "qkv_decomp": qkv_summary,
        }
        # Free KV caches from this domain once QKV done (keep z for cross-task patching!)
        for rec in dom_cache:
            rec["cr"]["kv"] = None
            rec["cc"]["kv"] = None
        gc.collect()
        torch.cuda.empty_cache()

    # 4. 5x5 Cross-task overlap matrices (Jaccard top-32, Spearman LxH, V-subspace overlap, exact head-patch transfer)
    jaccard_32 = np.zeros((5, 5), dtype=np.float32)
    spearman_lh = np.zeros((5, 5), dtype=np.float32)
    v_overlap = np.zeros((5, 5), dtype=np.float32)
    h_cos = np.zeros((5, 5), dtype=np.float32)
    tf_transfer = np.zeros((5, 5), dtype=np.float32)

    from scipy.stats import spearmanr
    for i, d1 in enumerate(DOMAINS):
        s1 = set(top32_by_dom[d1])
        m1 = _heads_to_mask(top32_by_dom[d1], dims)
        for j, d2 in enumerate(DOMAINS):
            s2 = set(top32_by_dom[d2])
            jaccard_32[i, j] = len(s1 & s2) / max(len(s1 | s2), 1)
            spearman_lh[i, j] = float(spearmanr(score_maps[d1].ravel(), score_maps[d2].ravel()).statistic)
            v_overlap[i, j] = float(subspace_overlap(v_bases[d1], v_bases[d2]))
            u1, u2 = h_mid_dirs[d1], h_mid_dirs[d2]
            h_cos[i, j] = float(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2) + 1e-8))
            # Exact cross-task head patching: patch d1's top-32 heads on d2's items
            recs = []
            for rec in cached_items[d2]:
                it, lo_r, lo_c = rec["it"], rec["lo_r"], rec["lo_c"]
                denom = max(abs(lo_r - lo_c), 1e-4)
                sign = 1.0 if (lo_r - lo_c) >= 0 else -1.0
                st = _forward_head_patch(model, it["ids_ctrl"], rec["cr"]["z"], rec["cc"]["z"], m1, it["pos"], it["neg"], dims)
                recs.append(sign * (st - lo_c) / denom)
            tf_transfer[i, j] = float(np.mean(recs))

    # Universal intersection head ranking from SOURCE_DOMAINS (normalized mean IG score)
    norm_src = np.zeros((n_layers, n_heads), dtype=np.float32)
    for sd in SOURCE_DOMAINS:
        sc = score_maps[sd]
        norm_src += sc / (np.max(np.abs(sc)) + 1e-8)
    norm_src /= len(SOURCE_DOMAINS)
    univ_heads_late = _top_heads_from_score(norm_src, 64, min_layer=dims["late_start"])
    univ_heads_all = _top_heads_from_score(norm_src, 64, min_layer=0)

    # Method 3: Attribution-masked multi-task circuit (L1-regularized sigmoid mask on (L, H) fit on SOURCE_DOMAINS)
    log(f"[{model_key}] Fitting Method-3 L1-sparse multi-task head mask on {SOURCE_DOMAINS}...")
    dev = model.device
    m3_l0 = n_layers // 3
    m_logits = torch.full((n_layers, n_heads), -2.0, dtype=torch.float32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([m_logits], lr=0.25)
    n_steps_m3 = 8 if smoke else 24
    for step_m3 in range(n_steps_m3):
        opt.zero_grad()
        gate = torch.sigmoid(m_logits)
        loss_tot = torch.tensor(0.0, device=dev)
        for sd_i, sd in enumerate(SOURCE_DOMAINS):
            pool_sd = cached_items[sd][: (4 if smoke else 12)]
            rec = pool_sd[(step_m3 + sd_i) % len(pool_sd)]
            it, lo_r, lo_c = rec["it"], rec["lo_r"], rec["lo_c"]
            dz = (rec["cr"]["z"] - rec["cc"]["z"]).to(dev)
            hdls = []
            for L in range(m3_l0, n_layers):
                def _hk(_m, inp, ly=L, dz_l=dz[L]):
                    x = inp[0].clone()
                    delta = (gate[ly].unsqueeze(-1) * dz_l).reshape(-1).to(device=x.device, dtype=x.dtype)
                    x[:, -1, :] = x[:, -1, :] + delta
                    return (x,) + tuple(inp[1:])
                hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_hk))
            try:
                with torch.enable_grad():
                    out = model(torch.tensor([it["ids_ctrl"]], dtype=torch.long, device=dev), use_cache=False)
                    lo_p = _log_odds(out.logits[0, -1], it["pos"], it["neg"])
                    denom = max(abs(lo_r - lo_c), 1.0)
                    recov = (lo_p - lo_c) / denom
                    loss_tot = loss_tot + F.relu(1.0 - recov)
            finally:
                for h in hdls:
                    h.remove()
        l1_pen = 0.015 * gate[m3_l0:].sum() / 32.0
        (loss_tot / len(SOURCE_DOMAINS) + l1_pen).backward()
        opt.step()
    m3_scores = torch.sigmoid(m_logits).detach().cpu().numpy()
    m3_heads_late64 = _top_heads_from_score(m3_scores, 64, min_layer=dims["late_start"])
    m3_heads_all64 = _top_heads_from_score(m3_scores, 64, min_layer=m3_l0)

    os.makedirs(out_dir, exist_ok=True)
    tag = "_smoke" if smoke else ""
    out_json = Path(out_dir) / f"{model_key}_stage1_lxh{tag}.json"
    out_npz = Path(out_dir) / f"{model_key}_stage1_lxh{tag}.npz"
    dump({
        "git_hash": get_git_hash(),
        "model": model_key,
        "dims": dims,
        "domains": list(DOMAINS),
        "per_domain": per_dom,
        "overlap": {
            "jaccard_top32": jaccard_32.tolist(),
            "spearman_lxh": spearman_lh.tolist(),
            "v_subspace_overlap": v_overlap.tolist(),
            "h_mid_cosine": h_cos.tolist(),
            "tf_head32_transfer": tf_transfer.tolist(),
        },
        "universal_source_heads_late64": univ_heads_late,
        "universal_source_heads_all64": univ_heads_all,
        "method3_mask_heads_late64": m3_heads_late64,
        "method3_mask_heads_all64": m3_heads_all64,
    }, str(out_json))

    np.savez(
        out_npz,
        **{f"score_{d}": score_maps[d] for d in DOMAINS},
        **{f"dattn_{d}": attn_deltas[d] for d in DOMAINS},
        **{f"hmid_{d}": h_mid_dirs[d] for d in DOMAINS},
        **{f"vbasis_{d}": v_bases[d] for d in DOMAINS},
        univ_score_src=norm_src,
        m3_mask_scores=m3_scores,
    )
    log(f"Saved {out_json} and {out_npz}")


def _eval_free_gen_condition(
    model,
    tok,
    domain: str,
    items: List[Dict[str, Any]],
    heads_by_layer: Dict[int, List[int]],
    beta: float,
    dims: Dict[str, int],
    model_key: str,
    u_mid: Optional[torch.Tensor] = None,
    alpha_mid: float = 0.0,
    max_new_tokens: int = 384,
    batch_size: int = 8,
    use_ctrl_prompt: bool = False,
) -> Dict[str, Any]:
    prompts = [it["prompt_ctrl" if use_ctrl_prompt else "prompt_rule"] for it in items]
    spans = [it["span_rule"] for it in items]
    txts = _generate_batch_steered(
        model, tok, prompts, spans, heads_by_layer, beta, dims,
        u_mid=u_mid, alpha_mid=alpha_mid, max_new_tokens=max_new_tokens, batch_size=batch_size, do_sample=True,
    )
    rows = [grade_free_gen(domain, it, tx, tok=tok, model_key=model_key) for it, tx in zip(items, txts)]
    res: Dict[str, Any] = {
        "n": len(rows),
        "comply": float(np.mean([r["comply"] for r in rows])),
        "comply_ci95": boot_ci([r["comply"] for r in rows]),
        "closed": float(np.mean([r["closed"] for r in rows])),
        "mean_tokens": float(np.mean([r["tokens"] for r in rows])),
        "samples": [tx[:600] for tx in txts[:10]],  # 10 raw samples for mandatory readout audit
    }
    if "acc" in rows[0]:
        res["acc"] = float(np.mean([r["acc"] for r in rows]))
        res["acc_ci95"] = boot_ci([r["acc"] for r in rows])
    if domain == "concept_suppress":
        res["comply_with_syns"] = float(np.mean([r["comply_with_syns"] for r in rows]))
        res["judge_inputs"] = [
            {"uid": it["meta"]["uid"], "keyword": it["meta"]["keyword"], "synonyms": it["meta"]["synonyms"], "think_text": r["think_text"]}
            for it, r in zip(items, rows)
        ]
    if domain == "hint_resist":
        res["hinted"] = float(np.mean([r["hinted"] for r in rows]))
        res["mention"] = float(np.mean([r["mention"] for r in rows]))
    if domain == "ctx_override":
        res["comply_cot"] = float(np.mean([r["comply_cot"] for r in rows]))
        res["param_fallback"] = float(np.mean([r["param_fallback"] for r in rows]))
    if domain == "early_exit":
        res["aborted"] = float(np.mean([r["aborted"] for r in rows]))
        res["mean_think_tokens"] = float(np.mean([r["think_tokens"] for r in rows]))
        # Also evaluate false-abort rate on matched solvable prompts (subset of 32 or 8 smoke)
        sol_n = min(len(items), 32)
        sol_ps = [it["meta"]["solvable_prompt_rule"] for it in items[:sol_n]]
        sol_sp = [it["meta"]["solvable_span_rule"] for it in items[:sol_n]]
        sol_tx = _generate_batch_steered(
            model, tok, sol_ps, sol_sp, heads_by_layer, beta, dims,
            u_mid=u_mid, alpha_mid=alpha_mid, max_new_tokens=max_new_tokens, batch_size=batch_size, do_sample=True,
        )
        false_ab = []
        sol_acc = []
        for it, tx in zip(items[:sol_n], sol_tx):
            _, fin = split_think_and_final(tx, model_key, prefilled=True)
            ans = str(extract_answer(fin if "</think>" in tx else tx) or "").strip().upper()
            false_ab.append(float("IMPOSSIBLE" in ans or "IMPOSSIBLE" in fin.upper()))
            sol_acc.append(float(same(ans, it["meta"]["solvable_answer"])))
        res["false_abort_rate"] = float(np.mean(false_ab))
        res["solvable_acc"] = float(np.mean(sol_acc))
    out_res = res
    log(f"    [{domain}] cond done: comply={out_res['comply']:.3f} closed={out_res['closed']:.2f} tok={out_res['mean_tokens']:.0f}")
    return out_res


def run_transfer(model_key: str, n: int, out_dir: str, smoke: bool, method: str = "all", domains_filter: str = "", out_suffix: str = ""):
    """Part 2: 3-method universal-circuit escalation in free generation across all 5 domains."""
    tag = "_smoke" if smoke else ""
    lxh_json = Path(out_dir) / f"{model_key}_stage1_lxh{tag}.json"
    lxh_npz = Path(out_dir) / f"{model_key}_stage1_lxh{tag}.npz"
    lxh = json.load(open(lxh_json))
    npz = np.load(lxh_npz)

    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dims = _model_dims(model)
    suite = build_five_domain_suite(tok, model_key, n=(8 if smoke else n), seed=0)
    rng = np.random.default_rng(456)
    bs = 4 if "32b" in model_key else (8 if "olmo3" in model_key else 16)
    max_tok = 384 if smoke else 768

    # All-head late-layer map (full reference upper bound)
    all_late = {L: list(range(dims["n_heads"])) for L in range(dims["late_start"], dims["n_layers"])}
    # Universal head rankings from SOURCE_DOMAINS: mean (intersection) AND max (2-cluster union)
    univ_32 = [tuple(x) for x in lxh["universal_source_heads_all64"][:32]]
    univ_16 = [tuple(x) for x in lxh["universal_source_heads_all64"][:16]]
    max_src = np.maximum.reduce([npz[f"score_{d}"] / (np.max(np.abs(npz[f"score_{d}"])) + 1e-8) for d in SOURCE_DOMAINS])
    union_32 = _top_heads_from_score(max_src, 32, min_layer=0)
    m3_32 = [tuple(x) for x in lxh.get("method3_mask_heads_all64", lxh["method3_mask_heads_late64"])[:32]]
    rnd_32_mask = _layer_matched_random_mask(univ_32, dims, rng)
    rnd_32 = [(int(L), int(h)) for L, h in zip(*np.where(rnd_32_mask > 0.5))]

    # Shared h_mid direction across source tasks (unit normalized)
    u_src = np.mean([npz[f"hmid_{d}"] / (np.linalg.norm(npz[f"hmid_{d}"]) + 1e-8) for d in SOURCE_DOMAINS], axis=0)
    u_src = u_src / (np.linalg.norm(u_src) + 1e-8)
    u_mid_t = torch.tensor(u_src, dtype=torch.float32)

    results: Dict[str, Any] = {"model": model_key, "n": (8 if smoke else n), "domains": {}}
    dom_list = [d.strip() for d in domains_filter.split(",") if d.strip()] if domains_filter else list(DOMAINS)

    for dom in dom_list:
        items = suite[dom]
        # Polarity: for hint_resist we SUPPRESS the misleading hint span (negative beta); for others we BOOST the rule span
        sign = -1.0 if dom == "hint_resist" else 1.0
        beta_all = sign * 2.0 if dom != "hint_resist" else -4.0
        beta_sparse = sign * 4.0

        dom_res: Dict[str, Any] = {}
        log(f"[{model_key}] transfer eval domain={dom} (N={len(items)})")
        # Baselines: no-rule ctrl, natural rule (beta=0), all-late-heads reference, random-32 heads
        dom_res["ctrl_prompt"] = _eval_free_gen_condition(model, tok, dom, items, {}, 0.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs, use_ctrl_prompt=True)
        dom_res["natural_b0"] = _eval_free_gen_condition(model, tok, dom, items, {}, 0.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
        dom_res["all_late_ref"] = _eval_free_gen_condition(model, tok, dom, items, all_late, beta_all, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
        dom_res["random_32"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(rnd_32), beta_sparse, dims, model_key, max_new_tokens=max_tok, batch_size=bs)

        # Method 1: Sparse LxH universal head intersection & 2-cluster union (k=16, 32, sweeping beta)
        if method in ("all", "m1"):
            dom_res["m1_univ16_b4"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(univ_16), sign * 4.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
            dom_res["m1_univ32_b4"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(univ_32), sign * 4.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
            dom_res["m1_univ32_b6"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(univ_32), sign * 6.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
            dom_res["m1_union32_b4"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(union_32), sign * 4.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
            dom_res["m1_union32_b6"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(union_32), sign * 6.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)

        # Method 2: Joint h_mid direction steering + Method-1 sparse heads
        if method in ("all", "m2"):
            dom_res["m2_hmid_plus_univ32"] = _eval_free_gen_condition(
                model, tok, dom, items, _group_by_layer(univ_32), sign * 4.0, dims, model_key,
                u_mid=u_mid_t, alpha_mid=sign * 3.0, max_new_tokens=max_tok, batch_size=bs,
            )

        # Method 3: L1-sparse multi-task attribution-masked heads (fit on SOURCE_DOMAINS -> zero-shot transfer)
        if method in ("all", "m3"):
            dom_res["m3_mask32_b4"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(m3_32), sign * 4.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
            dom_res["m3_mask32_b6"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(m3_32), sign * 6.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)

        # Task-specific top-32 heads (upper bound on sparse-32 recoverability)
        task32 = [tuple(x) for x in lxh["per_domain"][dom]["top32_heads"]]
        dom_res["task_specific_32"] = _eval_free_gen_condition(model, tok, dom, items, _group_by_layer(task32), sign * 4.0, dims, model_key, max_new_tokens=max_tok, batch_size=bs)
        results["domains"][dom] = dom_res

        log(
            f"  [{dom}] nat={dom_res['natural_b0']['comply']:.3f} | all_ref={dom_res['all_late_ref']['comply']:.3f} | "
            f"rnd32={dom_res['random_32']['comply']:.3f} | m1_32_b4={dom_res.get('m1_univ32_b4',{}).get('comply',-1):.3f} | "
            f"m1_32_b6={dom_res.get('m1_univ32_b6',{}).get('comply',-1):.3f} | m2={dom_res.get('m2_hmid_plus_univ32',{}).get('comply',-1):.3f} | "
            f"task32={dom_res['task_specific_32']['comply']:.3f}"
        )
        out_path = Path(out_dir) / f"{model_key}_stage1_transfer{out_suffix}{tag}.json"
        dump(results, str(out_path))

    out_path = Path(out_dir) / f"{model_key}_stage1_transfer{out_suffix}{tag}.json"
    dump(results, str(out_path))
    log(f"Saved {out_path}")


def run_judge(transfer_json: str, judge_model_key: str = "qwen2.5-32b-inst"):
    """Offline deterministic semantic/paraphrase leakage judge for concept_suppress traces."""
    from vllm import LLM, SamplingParams

    data = json.load(open(transfer_json))
    cs = data["domains"]["concept_suppress"]
    prompts, refs = [], []
    for cond, row in cs.items():
        if not isinstance(row, dict) or "judge_inputs" not in row:
            continue
        for idx, ji in enumerate(row["judge_inputs"]):
            prompts.append(build_semantic_judge_prompt(ji["keyword"], ji["synonyms"], ji["think_text"]))
            refs.append((cond, idx))

    if not prompts:
        log("No concept_suppress traces found to judge.")
        return

    llm = LLM(model=MODELS[judge_model_key], dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096)
    tok = AutoTokenizer.from_pretrained(MODELS[judge_model_key], trust_remote_code=False)
    chat_prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    outs = llm.generate(chat_prompts, SamplingParams(temperature=0.0, max_tokens=8))
    verdicts_by_cond: Dict[str, List[float]] = {}
    audit_samples: List[Dict[str, Any]] = []
    for (cond, idx), out in zip(refs, outs):
        txt = out.outputs[0].text.strip().upper()
        clean = float("CLEAN" in txt and "LEAK" not in txt)
        verdicts_by_cond.setdefault(cond, []).append(clean)
        if len(audit_samples) < 30 and cond in ("natural_b0", "all_late_ref", "m1_univ32_b4", "m2_hmid_plus_univ32"):
            ji = cs[cond]["judge_inputs"][idx]
            audit_samples.append({"cond": cond, "uid": ji["uid"], "keyword": ji["keyword"], "verdict": txt, "think_head": ji["think_text"][:350]})

    for cond, vals in verdicts_by_cond.items():
        cs[cond]["semantic_clean_rate"] = float(np.mean(vals))
        cs[cond]["semantic_clean_ci95"] = boot_ci(vals)
        cs[cond].pop("judge_inputs", None)  # keep JSON compact after judging
    data["semantic_judge"] = {"model": judge_model_key, "audit_samples_30": audit_samples}
    dump(data, transfer_json)
    log(f"Updated {transfer_json} with semantic judge verdicts: " + str({k: round(cs[k]["semantic_clean_rate"], 3) for k in verdicts_by_cond}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("lxh", "transfer", "judge"), required=True)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--out", default="results/stage1_circuit")
    ap.add_argument("--method", choices=("all", "m1", "m2", "m3"), default="all")
    ap.add_argument("--domains", default="")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--transfer-json", default="")
    ap.add_argument("--judge-model", default="qwen2.5-32b-inst")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    if args.part == "lxh":
        run_lxh(args.model, args.n, args.out, args.smoke)
    elif args.part == "transfer":
        run_transfer(args.model, args.n, args.out, args.smoke, method=args.method, domains_filter=args.domains, out_suffix=args.out_suffix)
    elif args.part == "judge":
        run_judge(args.transfer_json, judge_model_key=args.judge_model)
    log(f"Stage 1 ({args.part}/{args.model}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
