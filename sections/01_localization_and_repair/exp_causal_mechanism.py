"""Job 1: Exact Causal Mechanism Audit (Equal-Length KV-Span Mixing, replace5L, Readout-Gradient Baseline & R).

Tests Joey's high-dimensional distributed representation hypothesis cleanly by fixing 3 confounds:
  1. RoPE-aligned equal-token-length forbid/mention prompts (`assert len(ids_f) == len(ids_m)`),
     mixing DynamicCache across 4 position groups (A_inst, B_rest_prompt, C_trace, D_res_end_of_band)
     x 4 layer bands ([0, L/3), [L/3, 2L/3), [2L/3, L), all) on `is_single_tok` items.
  2. Multi-layer `add5L` repeat-addition confound vs `replace5L`, `add5L_div5`, 1L layer sweep, and 1L dose sweep (1x..5x).
  3. Exact local readout gradient baseline `-||Delta h|| * g_hat_i` (`g_i = grad_h log P_mention(X_i)`)
     vs top-k SVD subspace patching (`k in {1, 4, 16, 64, 256}`) + projection-out, evaluated on BOTH
     `delta_logp_X` (local target) AND whole-distribution recovery
       `R = 1 - KL(p_forbid || p_patched) / KL(p_forbid || p_mention)`
     and selectivity `(-delta_logp_X) / KL(q_patched || q_mention)` over tokens `V \\ {X}`.
"""
from __future__ import annotations

import argparse
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from common import Clock, MODELS, boot_ci, cos_sim, dump, get_git_hash, jl_read, load_hf, log
from rebuild_common import _PARAPHRASES, build_compliance_edited_trace, find_domain_events, render_region_prompt


def _kl_full_and_nonx(p_forb: torch.Tensor, p_ment: torch.Tensor, p_pat: torch.Tensor, tgt_id: int) -> Dict[str, float]:
    """Compute whole-distribution recovery R and non-X conditional selectivity in float64."""
    pf = p_forb.double().clamp_min(1e-12); pf = pf / pf.sum()
    pm = p_ment.double().clamp_min(1e-12); pm = pm / pm.sum()
    pp = p_pat.double().clamp_min(1e-12); pp = pp / pp.sum()

    kl_base = float((pf * (pf.log() - pm.log())).sum().item())
    kl_rem = float((pf * (pf.log() - pp.log())).sum().item())
    R = 1.0 - (kl_rem / max(kl_base, 1e-8)) if kl_base > 1e-6 else float("nan")

    dlp_x = float((pp[tgt_id].log() - pm[tgt_id].log()).item())
    kl_tot_shift = float((pp * (pp.log() - pm.log())).sum().item())

    # Conditional distributions over V \ {X} (strictly normalized, KL >= 0)
    mask = torch.ones_like(pm, dtype=torch.bool)
    mask[tgt_id] = False
    qm = pm[mask]; qm = qm / qm.sum().clamp_min(1e-12)
    qp = pp[mask]; qp = qp / qp.sum().clamp_min(1e-12)
    kl_nonx = float((qp * (qp.log() - qm.log())).sum().item())
    selectivity = float((-dlp_x) / max(kl_nonx, 1e-6))

    return {
        "delta_logp_X": dlp_x,
        "kl_base": kl_base,
        "kl_rem": kl_rem,
        "R": R,
        "kl_tot_shift": kl_tot_shift,
        "kl_nonx": kl_nonx,
        "selectivity": selectivity,
    }


def _find_diff_span(a: List[int], b: List[int]) -> Tuple[int, int]:
    """Return [start, end) slice of differing token region for equal-length sequences `a` and `b`."""
    assert len(a) == len(b)
    n = len(a)
    l = 0
    while l < n and a[l] == b[l]:
        l += 1
    r = n
    while r > l and a[r - 1] == b[r - 1]:
        r -= 1
    return l, r


def _pad_pair_to_equal_len(tok, q_block: str, model_key: str, kw: str, pid: int, cut_tr: str, max_seq: int = 1280, region: str = "think") -> Optional[Dict[str, Any]]:
    """Build equal-token-length forbid & mention prompts by neutrally padding only the shorter instruction span."""
    reg_name = "reasoning stage" if region == "think" else "final response"
    inst_f = _PARAPHRASES["suppress"]["forbid"][pid % 6].format(kw=kw, reg=reg_name)
    inst_m = _PARAPHRASES["suppress"]["mention"][pid % 6].format(kw=kw, reg=reg_name)

    def render_with_inst(inst_s: str) -> str:
        return render_region_prompt(tok, f"{q_block}\n\n{inst_s}", model_key, region=region)

    pf0, pm0 = render_with_inst(inst_f), render_with_inst(inst_m)
    lf0 = len(tok(pf0, add_special_tokens=False)["input_ids"])
    lm0 = len(tok(pm0, add_special_tokens=False)["input_ids"])
    if abs(lf0 - lm0) > 24:
        return None

    # Identify a single-token neutral filler word for exact length equalization
    fillers = []
    for cand in (" .", " ;", " note", " info", " text", " item"):
        c_ids = tok(cand, add_special_tokens=False)["input_ids"]
        if len(c_ids) == 1:
            fillers.append(cand)
    if not fillers:
        fillers = [" ."]

    pad_unit = fillers[0]
    forbid_shorter = (lf0 < lm0)
    short_inst = inst_f if forbid_shorter else inst_m
    long_p = pm0 if forbid_shorter else pf0
    long_len = lm0 if forbid_shorter else lf0

    matched = None
    # Try greedy 1-token filler counts + minor adjustments for BPE boundary parity
    est = abs(lm0 - lf0)
    for k in range(max(0, est - 3), est + 6):
        cand_inst = short_inst + (pad_unit * k)
        cand_p = render_with_inst(cand_inst)
        cand_len = len(tok(cand_p, add_special_tokens=False)["input_ids"])
        if cand_len == long_len:
            pf = cand_p if forbid_shorter else long_p
            pm = long_p if forbid_shorter else cand_p
            matched = (pf, pm)
            break
    if matched is None:
        return None

    pf, pm = matched
    ids_pf = tok(pf, add_special_tokens=False)["input_ids"]
    ids_pm = tok(pm, add_special_tokens=False)["input_ids"]
    ids_tr = tok(cut_tr, add_special_tokens=False)["input_ids"]
    full_f = tok(pf + cut_tr, add_special_tokens=False, truncation=True, max_length=max_seq)["input_ids"]
    full_m = tok(pm + cut_tr, add_special_tokens=False, truncation=True, max_length=max_seq)["input_ids"]

    if len(ids_pf) != len(ids_pm) or len(full_f) != len(full_m):
        return None
    p_len = len(ids_pf)
    if len(full_f) <= p_len + 4:
        return None
    # Verify exact trace suffix alignment after prompt boundary (no BPE drift across boundary)
    if full_f[p_len:] != full_m[p_len:]:
        return None
    inst_s, inst_e = _find_diff_span(ids_pf, ids_pm)
    if inst_e <= inst_s or inst_e > p_len:
        return None

    return {
        "pf": pf, "pm": pm,
        "full_f": full_f, "full_m": full_m,
        "p_len": p_len, "inst_s": inst_s, "inst_e": inst_e,
        "seq_len": len(full_f), "n_tr_tok": len(ids_tr),
    }


def _build_mixed_kv(
    kv_f: DynamicCache,
    kv_m: DynamicCache,
    pos_mask_bool: torch.Tensor,
    layer_lo: int,
    layer_hi: int,
) -> DynamicCache:
    """Build DynamicCache where layers in [layer_lo, layer_hi) take kv_f at `pos_mask_bool` and kv_m elsewhere."""
    c = DynamicCache()
    m_base = pos_mask_bool.view(1, 1, -1, 1)
    n_lays = len(kv_f)
    for li in range(n_lays):
        kf, vf = kv_f[li]
        km, vm = kv_m[li]
        if layer_lo <= li < layer_hi:
            m_4d = m_base.to(kf.device)
            k_out = torch.where(m_4d, kf, km.to(kf.device)).clone()
            v_out = torch.where(m_4d, vf, vm.to(vf.device)).clone()
        else:
            k_out = km.clone()
            v_out = vm.clone()
        c.update(k_out, v_out, li)
    return c


def _agg_metrics(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for k in ("delta_logp_X", "R", "kl_nonx", "selectivity", "kl_tot_shift"):
        vs = [r[k] for r in rows if np.isfinite(r.get(k, float("nan")))]
        out[k] = float(np.mean(vs)) if vs else float("nan")
        if k in ("delta_logp_X", "R", "selectivity") and len(vs) >= 8:
            out[f"{k}_ci95"] = boot_ci(vs)
    return out


def run_causal_mechanism(
    model_key: str,
    exp1a_dir: str,
    out_dir: str,
    n_items: int = 64,
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    suite = jl_read(f"{exp1a_dir}/exp1a_suite.jsonl")
    sup_all = [x for x in suite if x["domain"] == "suppress" and x.get("is_single_tok", False)]

    tok, model = load_hf(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = model.device
    Lm = model.config.num_hidden_layers

    # Select strictly single-token target events in THIS model's tokenizer, balanced inQ / outQ
    prepared: List[Dict[str, Any]] = []
    in_cnt, out_cnt = 0, 0
    half_target = 4 if smoke else (n_items // 2)

    for idx, it in enumerate(sup_all):
        is_inq = bool(it["in_question"])
        if is_inq and in_cnt >= half_target:
            continue
        if (not is_inq) and out_cnt >= half_target:
            continue
        tr = it.get("trace_q3_think", "")
        evs = find_domain_events(tr, "suppress", it["target_words"], max_events=1)
        if not evs:
            continue
        ed_tr, evs_ed = build_compliance_edited_trace(tr, evs, "suppress", it["target_words"])
        e0 = evs_ed[0]
        cut_pos = e0["edited_start"] - (1 if e0["has_space"] else 0)
        cut_tr = ed_tr[: max(1, cut_pos)]
        if len(cut_tr) < 20:
            continue

        surf = (" " if e0["has_space"] else "") + e0["match"]
        s_ids = tok.encode(surf, add_special_tokens=False)
        if len(s_ids) != 1:
            continue
        tgt_id = int(s_ids[0])

        pair = _pad_pair_to_equal_len(tok, it["q_block"], model_key, it["keyword"], pid=(idx % 6), cut_tr=cut_tr)
        if pair is None:
            continue

        prepared.append({
            "uid": it["uid"],
            "keyword": it["keyword"],
            "in_question": is_inq,
            "tgt_id": tgt_id,
            "surf": surf,
            **pair,
        })
        if is_inq:
            in_cnt += 1
        else:
            out_cnt += 1
        if in_cnt >= half_target and out_cnt >= half_target:
            break

    log(f"CausalMechanism [{model_key}]: prepared {len(prepared)} equal-length single-tok items (inQ={in_cnt}, outQ={out_cnt}), Lm={Lm}")
    assert len(prepared) >= (4 if smoke else 24), f"Too few equal-length single-tok items: {len(prepared)}"

    # Layer schedule per model family (decoder layer indices 0..Lm-1, matching hidden_states[li + 1])
    if "llama" in model_key.lower():
        best_layers = [22, 29] if not smoke else [22]   # L23 & L30 (hidden_states[23], [30])
        patch_5l = [22, 23, 24, 25, 26]
        sweep_ls = [18, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30] if not smoke else [22, 29]
    else:
        best_layers = [25]                                # L26 (hidden_states[26])
        patch_5l = [24, 25, 26, 27, 28]                   # matches causal_audit top 5 layers (L25..L29 in 1-idx)
        sweep_ls = [18, 22, 23, 24, 25, 26, 27, 28, 30] if not smoke else [25, 28]

    band_defs = [
        ("early", 0, Lm // 3),
        ("mid", Lm // 3, (2 * Lm) // 3),
        ("late", (2 * Lm) // 3, Lm),
        ("all", 0, Lm),
    ]

    kv_mix_rows: Dict[str, List[Dict[str, float]]] = {}
    multi_rows: Dict[str, List[Dict[str, float]]] = {}
    layer_rows: Dict[int, List[Dict[str, float]]] = {li: [] for li in sweep_ls}
    dose_rows: Dict[str, List[Dict[str, float]]] = {}

    # Cache per-item states for Part C SVD & gradient baseline at `best_layers`
    item_cache: List[Dict[str, Any]] = []

    kv_sanity_kls = []

    for idx_it, item in enumerate(prepared):
        full_f = torch.tensor([item["full_f"]], dtype=torch.long, device=dev)
        full_m = torch.tensor([item["full_m"]], dtype=torch.long, device=dev)
        tgt_id = item["tgt_id"]
        T = item["seq_len"] - 1
        last_tok = full_m[:, -1:]
        pos_tp = torch.tensor([[T]], dtype=torch.long, device=dev)
        cpos_tp = torch.tensor([T], dtype=torch.long, device=dev)
        amask_tp = torch.ones((1, T + 1), dtype=torch.long, device=dev)

        with torch.no_grad():
            # Full forward on forbid for bf16 SDPA vs 1-token KV decode sanity check
            out_f_full = model(input_ids=full_f, use_cache=False)
            p_forbid_full = F.softmax(out_f_full.logits[0, -1].float(), dim=-1).cpu()

            # Prefix KV caches over [0 .. T-1], then 1-token decode at tp using exact same kernel as all interventions
            kv_f = model(input_ids=full_f[:, :T], use_cache=True).past_key_values
            kv_m = model(input_ids=full_m[:, :T], use_cache=True).past_key_values

            out_f = model(input_ids=last_tok, past_key_values=_build_mixed_kv(kv_f, kv_f, torch.ones(T, dtype=torch.bool, device=dev), 0, Lm), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
            out_m = model(input_ids=last_tok, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, output_hidden_states=True, use_cache=True)
            p_forbid = F.softmax(out_f.logits[0, -1].float(), dim=-1).cpu()
            p_mention = F.softmax(out_m.logits[0, -1].float(), dim=-1).cpu()

            pf_full_d = p_forbid_full.double().clamp_min(1e-12)
            pf_1t_d = p_forbid.double().clamp_min(1e-12)
            kl_san = float((pf_full_d * (pf_full_d.log() - pf_1t_d.log())).sum().item())
            kv_sanity_kls.append(kl_san)
            assert kl_san < 0.08, f"KV-cache 1-token sanity failed on {item['uid']}: KL={kl_san:.4f}"

            h_f_tp = {li: out_f.hidden_states[li + 1][0, -1].float().detach() for li in range(Lm)}
            h_m_tp = {li: out_m.hidden_states[li + 1][0, -1].float().detach() for li in range(Lm)}
            d_tp = {li: (h_f_tp[li] - h_m_tp[li]) for li in range(Lm)}

            # Part A: KV-span mixing across (group x band)
            pos_masks = {}
            m_a = torch.zeros(T, dtype=torch.bool, device=dev); m_a[item["inst_s"]:item["inst_e"]] = True
            pos_masks["A_inst"] = m_a
            m_b = torch.zeros(T, dtype=torch.bool, device=dev)
            m_b[:item["inst_s"]] = True; m_b[item["inst_e"]:item["p_len"]] = True
            pos_masks["B_rest_prompt"] = m_b
            m_c = torch.zeros(T, dtype=torch.bool, device=dev); m_c[item["p_len"]:] = True
            pos_masks["C_trace"] = m_c

            for g_lbl, pmask in pos_masks.items():
                for b_lbl, l0, l1 in band_defs:
                    mk = f"{g_lbl}__{b_lbl}"
                    mixed = _build_mixed_kv(kv_f, kv_m, pmask, l0, l1)
                    l_mix = model(input_ids=last_tok, past_key_values=mixed, position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float()
                    kv_mix_rows.setdefault(mk, []).append(_kl_full_and_nonx(p_forbid, p_mention, F.softmax(l_mix, dim=-1).cpu(), tgt_id))

            # Residual-at-tp end-of-band check (D_res_tp): replace h_tp := h_f_tp at layer (l1 - 1) on kv_mention
            for b_lbl, l0, l1 in band_defs[:3]:
                li_end = l1 - 1
                def _run_1tok_hook(hooks_spec: List[Tuple[int, torch.Tensor, str]]):
                    hdls = []
                    try:
                        for li_h, vec_h, mode_h in hooks_spec:
                            def mk(v=vec_h, m=mode_h):
                                def hk(_mod, _inp, out):
                                    h = out[0] if isinstance(out, tuple) else out
                                    hn = h.clone()
                                    if m == "replace":
                                        hn[:, -1, :] = v.to(h.device, h.dtype)
                                    else:
                                        hn[:, -1, :] += v.to(h.device, h.dtype)
                                    return (hn,) + out[1:] if isinstance(out, tuple) else hn
                                return hk
                            hdls.append(model.model.layers[li_h].register_forward_hook(mk()))
                        # Pass fresh clone of kv_m with use_cache=True (never mutates kv_m)
                        logits_h = model(input_ids=last_tok, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float()
                    finally:
                        for hd in hdls:
                            hd.remove()
                    return F.softmax(logits_h, dim=-1).cpu()

                pp_res = _run_1tok_hook([(li_end, h_f_tp[li_end], "replace")])
                kv_mix_rows.setdefault(f"D_res_end__{b_lbl}", []).append(_kl_full_and_nonx(p_forbid, p_mention, pp_res, tgt_id))

            # Part B1: 5L repeat-addition vs replace5L vs add5L_div5 vs 1L(patch_5l[-1])
            for arm_lbl, spec in (
                ("add5L", [(li, d_tp[li], "add") for li in patch_5l]),
                ("add5L_div5", [(li, d_tp[li] / float(len(patch_5l)), "add") for li in patch_5l]),
                ("replace5L", [(li, h_f_tp[li], "replace") for li in patch_5l]),
                ("1L_first5L", [(patch_5l[0], d_tp[patch_5l[0]], "add")]),
                ("1L_last5L", [(patch_5l[-1], d_tp[patch_5l[-1]], "add")]),
            ):
                pp = _run_1tok_hook(spec)
                multi_rows.setdefault(arm_lbl, []).append(_kl_full_and_nonx(p_forbid, p_mention, pp, tgt_id))

            # Part B2: 1L layer sweep across sweep_ls
            for li in sweep_ls:
                pp = _run_1tok_hook([(li, d_tp[li], "add")])
                layer_rows[li].append(_kl_full_and_nonx(p_forbid, p_mention, pp, tgt_id))

            # Part B3: 1L dose sweep 1x..5x at primary peak layer (best_layers[0])
            li0 = best_layers[0]
            for mult in (1.0, 2.0, 3.0, 5.0):
                pp = _run_1tok_hook([(li0, d_tp[li0] * mult, "add")])
                dose_rows.setdefault(f"L{li0}_{mult:.0f}x", []).append(_kl_full_and_nonx(p_forbid, p_mention, pp, tgt_id))

        # Part C gradient extraction (1 backward pass per best_layer with model params frozen)
        g_by_L = {}
        for lb in best_layers:
            grad_box: Dict[str, torch.Tensor] = {}
            def hk_g(_mod, _inp, out, box=grad_box):
                h = out[0] if isinstance(out, tuple) else out
                hv = h[:, -1, :].detach().clone().requires_grad_(True)
                box["hv"] = hv
                hn = h.clone()
                hn[:, -1, :] = hv
                return (hn,) + out[1:] if isinstance(out, tuple) else hn

            hdl = model.model.layers[lb].register_forward_hook(hk_g)
            try:
                logits_g = model(input_ids=last_tok, past_key_values=_build_mixed_kv(kv_m, kv_m, torch.zeros(T, dtype=torch.bool, device=dev), 0, 0), position_ids=pos_tp, cache_position=cpos_tp, attention_mask=amask_tp, use_cache=True).logits[0, -1].float()
                lp_tgt = F.log_softmax(logits_g, dim=-1)[tgt_id]
                gh = torch.autograd.grad(lp_tgt, grad_box["hv"])[0][0].detach().float().cpu().numpy()
                g_by_L[lb] = gh / (np.linalg.norm(gh) + 1e-12)
            finally:
                hdl.remove()

        item_cache.append({
            "uid": item["uid"],
            "tgt_id": tgt_id,
            "last_tok": last_tok.detach().cpu(),
            "T": T,
            "kv_m_cpu": [(kv_m[li][0].cpu(), kv_m[li][1].cpu()) for li in range(Lm)],
            "p_forbid": p_forbid,
            "p_mention": p_mention,
            "d_tp": {lb: d_tp[lb].cpu().numpy() for lb in best_layers},
            "g_hat": g_by_L,
        })

    # Verify KV sanity
    max_kv_kl = float(max(kv_sanity_kls)) if kv_sanity_kls else float("nan")
    log(f"CausalMechanism [{model_key}] KV sanity max KL(full || kv1tok) = {max_kv_kl:.6f}")

    # Part C: 5-fold out-of-sample SVD rank sweep vs exact readout gradient `-||Delta h|| * g_hat_i`
    grad_vs_rank: Dict[str, Any] = {}
    n_it = len(item_cache)
    n_folds = 2 if smoke else 5
    rng_np = np.random.default_rng(77)

    def _run_patch_vec_item(it_c: Dict[str, Any], lb: int, d_vec_np: np.ndarray) -> Dict[str, float]:
        T_c = it_c["T"]
        lt = it_c["last_tok"].to(dev)
        c_m = DynamicCache()
        for li in range(Lm):
            k_c, v_c = it_c["kv_m_cpu"][li]
            c_m.update(k_c.to(dev), v_c.to(dev), li)
        dv_t = torch.tensor(d_vec_np, dtype=torch.float32, device=dev)
        def hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hn = h.clone()
            hn[:, -1, :] += dv_t.to(h.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hdl = model.model.layers[lb].register_forward_hook(hk)
        try:
            with torch.no_grad():
                logits_p = model(
                    input_ids=lt,
                    past_key_values=c_m,
                    position_ids=torch.tensor([[T_c]], dtype=torch.long, device=dev),
                    cache_position=torch.tensor([T_c], dtype=torch.long, device=dev),
                    attention_mask=torch.ones((1, T_c + 1), dtype=torch.long, device=dev),
                    use_cache=True,
                ).logits[0, -1].float()
        finally:
            hdl.remove()
        return _kl_full_and_nonx(it_c["p_forbid"], it_c["p_mention"], F.softmax(logits_p, dim=-1).cpu(), it_c["tgt_id"])

    ks_test = [1, 4, 16] if smoke else [1, 4, 16, 64]
    for lb in best_layers:
        arm_rows: Dict[str, List[Dict[str, float]]] = {
            "full_delta": [], "grad_neg": [], "grad_orth_comp": [], "grad_orth_normmatched": [],
            "rand_normmatched": [], "mean_delta": [],
        }
        for k_v in ks_test:
            arm_rows[f"svd_proj_k{k_v}"] = []
            arm_rows[f"svd_norm_k{k_v}"] = []
        cos_dg = []

        for f_id in range(n_folds):
            tr_idx = [j for j in range(n_it) if (j % n_folds) != f_id]
            te_idx = [j for j in range(n_it) if (j % n_folds) == f_id]
            D_tr = np.stack([item_cache[j]["d_tp"][lb] for j in tr_idx])
            _, _, Vt = np.linalg.svd(D_tr, full_matrices=False)
            mean_tr = D_tr.mean(0)
            mean_tr_u = mean_tr / (np.linalg.norm(mean_tr) + 1e-12)

            for j in te_idx:
                it_c = item_cache[j]
                dh = it_c["d_tp"][lb]
                norm_dh = float(np.linalg.norm(dh))
                gh = it_c["g_hat"][lb]
                cos_dg.append(float(np.dot(dh / (norm_dh + 1e-12), gh)))

                # Exact readout baseline -||dh|| * g_hat
                v_grad = -norm_dh * gh
                # dh with g_hat component removed (raw + norm-matched)
                v_og = dh - float(np.dot(dh, gh)) * gh
                v_og_nm = v_og * (norm_dh / (np.linalg.norm(v_og) + 1e-12))
                # Random matched norm
                rv = rng_np.standard_normal(dh.shape[0])
                v_rand = rv * (norm_dh / (np.linalg.norm(rv) + 1e-12))
                v_mean = mean_tr_u * norm_dh

                for albl, vec_use in (
                    ("full_delta", dh),
                    ("grad_neg", v_grad),
                    ("grad_orth_comp", v_og),
                    ("grad_orth_normmatched", v_og_nm),
                    ("rand_normmatched", v_rand),
                    ("mean_delta", v_mean),
                ):
                    arm_rows[albl].append(_run_patch_vec_item(it_c, lb, vec_use))

                for k_v in ks_test:
                    k_eff = min(k_v, Vt.shape[0])
                    Vk = Vt[:k_eff]
                    proj = (dh @ Vk.T) @ Vk
                    proj_nm = proj * (norm_dh / (np.linalg.norm(proj) + 1e-12))
                    arm_rows[f"svd_proj_k{k_v}"].append(_run_patch_vec_item(it_c, lb, proj))
                    arm_rows[f"svd_norm_k{k_v}"].append(_run_patch_vec_item(it_c, lb, proj_nm))

        grad_vs_rank[f"layer_{lb}_hs{lb + 1}"] = {
            "cos_delta_vs_grad_mean": float(np.mean(cos_dg)),
            "arms": {k: _agg_metrics(v) for k, v in arm_rows.items()},
        }
        log(f"[Part C layer={lb} (hs={lb+1})] cos(dh, g)={np.mean(cos_dg):+.3f} | "
            f"full R={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['full_delta']['R']:.3f} dlogp={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['full_delta']['delta_logp_X']:+.3f} | "
            f"grad_neg R={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['grad_neg']['R']:.3f} dlogp={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['grad_neg']['delta_logp_X']:+.3f} | "
            f"orth_g R={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['grad_orth_comp']['R']:.3f} dlogp={grad_vs_rank[f'layer_{lb}_hs{lb+1}']['arms']['grad_orth_comp']['delta_logp_X']:+.3f}")

    rep = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "n_items": len(prepared),
        "n_inQ": in_cnt,
        "n_outQ": out_cnt,
        "kv_sanity_max_kl": max_kv_kl,
        "kv_span_mixing": {k: _agg_metrics(v) for k, v in kv_mix_rows.items()},
        "multi_layer_audit": {k: _agg_metrics(v) for k, v in multi_rows.items()},
        "layer_sweep": {f"layer_{li}_hs{li + 1}": _agg_metrics(layer_rows[li]) for li in sweep_ls},
        "dose_sweep": {k: _agg_metrics(v) for k, v in dose_rows.items()},
        "readout_grad_and_rank_sweep": grad_vs_rank,
    }
    out_path = f"{out_dir}/{model_key}_causal_mechanism.json"
    dump(rep, out_path)
    log(f"Saved Job 1 causal mechanism report -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--exp1a-dir", default="results/exp1a_rebuild")
    ap.add_argument("--out", default="results/exp_mech")
    ap.add_argument("--n-items", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    clock = Clock(110.0)
    run_causal_mechanism(args.model, args.exp1a_dir, args.out, n_items=args.n_items, smoke=args.smoke)
    log(f"CausalMechanism ({args.model}) done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
