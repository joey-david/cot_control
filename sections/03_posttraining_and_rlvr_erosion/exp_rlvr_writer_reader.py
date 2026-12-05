"""Section 03 Step 4 (Plan §3.4 & Follow-up #2): Controlled RLVR Checkpoint Decomposition & Writer x Reader Swaps.

Eliminates cross-pipeline confounds (Inst -> R1 -> QwQ) by measuring signal encoding (`||v_l||`),
effective dimensionality (`PR`), readout gain per unit norm (`-dlogp_X / ||dh||`), contextual substitute
readout (`d_log_odds_rw / ||dh||`), readout gradient cosine, and exact LoRA parameter displacement (`||dTheta||_F`)
directly across our controlled Llama-3.1-8B GRPO checkpoints on Jean-Zay:
  - Base (`llama3.1-8b`)
  - OpenR1-Math `std_grpo` steps `50, 100, 150`
  - OpenR1-Math `mctrl_comp_reg` step `150`
  - GSM8K `std_grpo` steps `35, 70, 140`

Then crosses {Base, OpenR1@150, GSM8K@140} Writers x Readers at late layers (L22, L29) at both natural norm
and common normalized doses (`0.5x, 1.0x, 1.5x` of Base mean norm), with no-op, neutral perturbation, and
within-reader task-relevant positive controls.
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
    str(Path(__file__).resolve().parent),
    str(_ROOT / "sections" / "01_localization_and_repair"),
    str(_ROOT / "sections" / "02_context_selection_and_transfer"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel

from common import Clock, cos_sim, dump, get_git_hash, load_hf, log
from kl_metrics import kl_decompose
from rebuild_common import load_gsm8k_test, render_region_prompt
from eval_rl_vllm import _resolve_ckpts
from exp_operator_regression import _cluster_boot
from polysemy_stimuli import build_polysemy_dataset


def _logsumexp_ids(lp: torch.Tensor, ids: List[int]) -> float:
    return float(torch.logsumexp(lp[ids], dim=0).item()) if ids else float("-inf")


def _compute_lora_displacement(peft_model: PeftModel, adapter_name: str, n_layers: int) -> Dict[str, Any]:
    """Compute exact Frobenius norm ||B @ A * scaling||_F overall and by layer thirds."""
    sq_tot = 0.0
    sq_bands = {"early": 0.0, "mid": 0.0, "late": 0.0, "other": 0.0}
    sq_proj = defaultdict(float)
    b1, b2 = n_layers // 3, (2 * n_layers) // 3
    for mname, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and adapter_name in getattr(mod, "lora_A", {}):
            A = mod.lora_A[adapter_name].weight.detach().float()
            B = mod.lora_B[adapter_name].weight.detach().float()
            sc = float(mod.scaling[adapter_name]) if isinstance(mod.scaling, dict) else float(mod.scaling)
            # Frobenius norm squared of B @ A is tr(B^T B A A^T) without allocating huge B@A if wide, or direct for low-rank r
            dW_sq = float((sc ** 2) * torch.trace((B.T @ B) @ (A @ A.T)).item())
            sq_tot += dW_sq
            band = "other"
            for token in mname.split("."):
                if token.isdigit():
                    li = int(token)
                    band = "early" if li < b1 else ("mid" if li < b2 else "late")
                    break
            sq_bands[band] += dW_sq
            kind = "attn" if "self_attn" in mname else ("mlp" if "mlp" in mname else "other")
            sq_proj[kind] += dW_sq
    return {
        "frobenius_total": float(np.sqrt(max(sq_tot, 0.0))),
        "frobenius_early": float(np.sqrt(max(sq_bands["early"], 0.0))),
        "frobenius_mid": float(np.sqrt(max(sq_bands["mid"], 0.0))),
        "frobenius_late": float(np.sqrt(max(sq_bands["late"], 0.0))),
        "frobenius_attn": float(np.sqrt(max(sq_proj["attn"], 0.0))),
        "frobenius_mlp": float(np.sqrt(max(sq_proj["mlp"], 0.0))),
    }


def _set_active(peft_model: PeftModel, adapter_name: Optional[str]):
    if adapter_name is None:
        peft_model.disable_adapter_layers()
    else:
        peft_model.enable_adapter_layers()
        peft_model.set_adapter(adapter_name)


def _participation_ratio(V: np.ndarray) -> float:
    if V.shape[0] < 3:
        return float("nan")
    Vc = V - V.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Vc, full_matrices=False)
    e = S ** 2
    s1 = float(e.sum())
    s2 = float((e ** 2).sum())
    return float((s1 ** 2) / max(s2, 1e-12)) if s1 > 1e-12 else 0.0


def run_rlvr_writer_reader(
    model_key: str,
    ckpt_specs: List[str],
    out_dir: str,
    layers: List[int] = (16, 22, 29),
    swap_layers: List[int] = (22, 29),
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    tok, base_model = load_hf(model_key)
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.eval()
    dev = base_model.device
    Lm = int(base_model.config.num_hidden_layers)

    # Resolve all existing LoRA checkpoints and attach as named adapters on one PeftModel
    # PyTorch ModuleDict keys cannot contain '.', so sanitize adapter keys cleanly
    resolved: List[Tuple[str, str]] = []
    for sp in ckpt_specs:
        for nm, pth in _resolve_ckpts(sp, all_steps=False):
            resolved.append((nm.replace(".", "_"), pth))
    assert resolved, f"No checkpoints found for specs: {ckpt_specs}"

    peft_model: PeftModel = PeftModel.from_pretrained(base_model, resolved[0][1], adapter_name=resolved[0][0])
    for name, path in resolved[1:]:
        peft_model.load_adapter(path, adapter_name=name)
    for p in peft_model.parameters():
        p.requires_grad_(False)
    peft_model.eval()

    ckpt_names: List[Optional[str]] = [None] + [name for name, _ in resolved]
    ckpt_labels: Dict[Optional[str], str] = {None: "base"}
    for name, _ in resolved:
        ckpt_labels[name] = name
    log(f"RLVR WriterxReader [{model_key}]: loaded {len(ckpt_names)} checkpoints: {[ckpt_labels[c] for c in ckpt_names]}")

    # Compute exact LoRA Frobenius weight displacement ||Delta theta||_F per checkpoint
    disp_report: Dict[str, Any] = {"base": {"frobenius_total": 0.0}}
    for name, _ in resolved:
        disp_report[name] = _compute_lora_displacement(peft_model, name, Lm)
        log(f"  [Weight Displacement] {name:38s}: ||dTheta||_F={disp_report[name]['frobenius_total']:.3f} "
            f"(late={disp_report[name]['frobenius_late']:.3f}, attn={disp_report[name]['frobenius_attn']:.3f}, mlp={disp_report[name]['frobenius_mlp']:.3f})")

    # Build clean aligned polysemous stimulus dataset (dev + heldout subset or full)
    dev_items = build_polysemy_dataset(tok, model_key, split="dev", region="think", use_unseen_paraphrase=False)
    held_items = build_polysemy_dataset(tok, model_key, split="heldout", region="think", use_unseen_paraphrase=False)
    eval_items = dev_items + held_items[: (4 if smoke else 64)]
    if smoke:
        eval_items = eval_items[:6]
    log(f"Using N={len(eval_items)} aligned polysemy stimuli across {len(set(x['lemma'] for x in eval_items))} lemmas.")

    def _get_layers_base(L_list: List[int]):
        return [peft_model.base_model.model.model.layers[L] for L in L_list]

    def _forward_capture(adapter: Optional[str], seq_ids: List[int]):
        _set_active(peft_model, adapter)
        with torch.no_grad():
            out = peft_model(torch.tensor([seq_ids], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
            lg = out.logits[0, -1].float().cpu()
            hs = {L: out.hidden_states[L + 1][0, -1].float().cpu().numpy() for L in layers}
        return F.softmax(lg, dim=-1), F.log_softmax(lg, dim=-1), hs

    def _forward_patch(adapter: Optional[str], seq_ids: List[int], L: int, vec_np: np.ndarray):
        _set_active(peft_model, adapter)
        v_t = torch.tensor(vec_np, dtype=torch.float32, device=dev)
        lay = peft_model.base_model.model.model.layers[L]
        def hk(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            hn = h.clone(); hn[:, -1, :] += v_t.to(h.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hdl = lay.register_forward_hook(hk)
        try:
            with torch.no_grad():
                lg = peft_model(torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
        finally:
            hdl.remove()
        return F.softmax(lg, dim=-1), F.log_softmax(lg, dim=-1)

    def _readout_grad(adapter: Optional[str], seq_ids: List[int], L: int, tid: int) -> np.ndarray:
        _set_active(peft_model, adapter)
        lay = peft_model.base_model.model.model.layers[L]
        box: Dict[str, torch.Tensor] = {}
        def hk(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            hv = h[:, -1, :].detach().clone().requires_grad_(True)
            box["hv"] = hv
            hn = h.clone(); hn[:, -1, :] = hv
            return (hn,) + out[1:] if isinstance(out, tuple) else hn
        hdl = lay.register_forward_hook(hk)
        try:
            lg = peft_model(torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float()
            lp_x = F.log_softmax(lg, dim=-1)[tid]
            gh = torch.autograd.grad(lp_x, box["hv"])[0][0].detach().float().cpu().numpy()
        finally:
            hdl.remove()
        return gh

    # =========================================================================
    # PART 1: Checkpoint Trajectory (||v_l||, PR, Gain, Choice Sensitivity, Alignment)
    # =========================================================================
    states_cache: Dict[Optional[str], List[Dict[str, Any]]] = defaultdict(list)
    traj_summary: Dict[str, Any] = {}

    for ck in ckpt_names:
        lbl = ckpt_labels[ck]
        by_L_lem: Dict[int, Dict[str, Dict[str, List[float]]]] = {L: defaultdict(lambda: defaultdict(list)) for L in layers}
        dh_mats: Dict[int, List[np.ndarray]] = {L: [] for L in layers}

        for it in eval_items:
            tid = it["tgt_id"]
            r_ids, w_ids = it["right_sub"]["single_ids"], it["wrong_sub"]["single_ids"]
            if not r_ids or not w_ids:
                continue
            pf, lpf, hsf = _forward_capture(ck, it["ids_forbid"])
            pm, lpm, hsm = _forward_capture(ck, it["ids_mention"])
            nat_dl_x = float((lpf[tid] - lpm[tid]).item())
            nat_d_rw = (_logsumexp_ids(lpf, r_ids) - _logsumexp_ids(lpf, w_ids)) - (_logsumexp_ids(lpm, r_ids) - _logsumexp_ids(lpm, w_ids))

            dh_dict = {L: hsf[L] - hsm[L] for L in layers}
            dm_dict = {L: hsm[L] for L in layers}
            states_cache[ck].append({
                "item": it, "pf": pf, "pm": pm, "lpf": lpf, "lpm": lpm,
                "dh": dh_dict, "hm": dm_dict, "r_ids": r_ids, "w_ids": w_ids,
            })
            for L in layers:
                dh = dh_dict[L]
                n_dh = float(np.linalg.norm(dh))
                dh_mats[L].append(dh)
                pp, lpp = _forward_patch(ck, it["ids_mention"], L, dh)
                km = kl_decompose(pf, pm, pp, tid)
                d_rw = (_logsumexp_ids(lpp, r_ids) - _logsumexp_ids(lpp, w_ids)) - (_logsumexp_ids(lpm, r_ids) - _logsumexp_ids(lpm, w_ids))
                gh = _readout_grad(ck, it["ids_mention"], L, tid) if L in swap_layers else np.zeros_like(dh)
                lem = it["lemma"]
                by_L_lem[L][lem]["nat_dlogp_X"].append(nat_dl_x)
                by_L_lem[L][lem]["nat_d_rw"].append(nat_d_rw)
                by_L_lem[L][lem]["norm_dh"].append(n_dh)
                by_L_lem[L][lem]["patch_R"].append(km["R"])
                by_L_lem[L][lem]["patch_kl_cond_red"].append(km["kl_cond_reduction_nats"])
                by_L_lem[L][lem]["gain_per_norm"].append(float(-km["delta_logp_X"] / max(n_dh, 1e-6)))
                by_L_lem[L][lem]["rw_per_norm"].append(float(d_rw / max(n_dh, 1e-6)))
                if L in swap_layers:
                    by_L_lem[L][lem]["grad_cos"].append(cos_sim(gh, dh))

        traj_summary[lbl] = {"displacement": disp_report[lbl], "layers": {}}
        for L in layers:
            V_dh = np.stack(dh_mats[L])
            layer_out = {"PR_raw": _participation_ratio(V_dh)}
            for mk in list(next(iter(by_L_lem[L].values())).keys()):
                layer_out[mk] = _cluster_boot({l: d[mk] for l, d in by_L_lem[L].items()})
            traj_summary[lbl]["layers"][f"L{L}"] = layer_out
        l22 = traj_summary[lbl]["layers"][f"L{swap_layers[0]}"]
        log(f"[Traj {lbl:30s} @L{swap_layers[0]}] ||dh||={l22['norm_dh']['mean']:.2f} "
            f"PR={l22['PR_raw']:.2f} gain={l22['gain_per_norm']['mean']:.4f} "
            f"rw/norm={l22['rw_per_norm']['mean']:+.4f} g_cos={l22['grad_cos']['mean']:+.3f} "
            f"nat_dlX={l22['nat_dlogp_X']['mean']:+.3f} nat_rw={l22['nat_d_rw']['mean']:+.3f}")

    # =========================================================================
    # PART 2: Writer x Reader Cross-Checkpoint Swaps (Base vs OpenR1 vs GSM8K)
    # =========================================================================
    endpoints: List[Optional[str]] = [None]
    openr1_std = [n for n, _ in resolved if "std_grpo" in n and "gsm" not in n]
    openr1_mctrl = [n for n, _ in resolved if "mctrl" in n]
    gsm_std = [n for n, _ in resolved if "gsm" in n]
    for grp in (openr1_std, openr1_mctrl, gsm_std):
        if grp:
            for sd_tag in ("_s0", "_s1"):
                sub = [x for x in grp if sd_tag in x]
                if sub:
                    endpoints.append(sub[-1])
            if not any(sd_tag in x for x in grp for sd_tag in ("_s0", "_s1")):
                endpoints.append(grp[-1])
    seen_ep, endpoints_clean = set(), []
    for ep in endpoints:
        if ep not in seen_ep:
            seen_ep.add(ep); endpoints_clean.append(ep)

    swap_results: Dict[str, Any] = {}
    base_mean_norm = {L: float(np.mean([np.linalg.norm(r["dh"][L]) for r in states_cache[None]])) for L in swap_layers}

    for L in swap_layers:
        swap_results[f"L{L}"] = {}
        # Precompute average residual cosine alignment across writers for this depth
        for w_ck in endpoints_clean:
            w_lbl = ckpt_labels[w_ck]
            for r_ck in endpoints_clean:
                r_lbl = ckpt_labels[r_ck]
                cell_key = f"W={w_lbl}__R={r_lbl}"
                # Natural norm (alpha=1.0), normalized Base norm (0.5x, 1.0x, 1.5x), + neutral mention-to-mention & task-relevant pos control
                arm_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
                align_vals = []
                n_recs = min(len(states_cache[w_ck]), len(states_cache[r_ck]))
                for i in range(n_recs):
                    w_rec = states_cache[w_ck][i]
                    r_rec = states_cache[r_ck][i]
                    it = r_rec["item"]
                    lem, tid = it["lemma"], it["tgt_id"]
                    r_ids, w_ids = r_rec["r_ids"], r_rec["w_ids"]
                    dh_w = w_rec["dh"][L]
                    dh_r = r_rec["dh"][L]
                    align_vals.append(cos_sim(dh_w, dh_r))
                    dh_u = dh_w / (np.linalg.norm(dh_w) + 1e-12)

                    # No-op (0) & neutral mention->mention diff (hm_w - hm_r norm-matched? exact raw difference of mention baselines!)
                    d_hm_neutral = w_rec["hm"][L] - r_rec["hm"][L]
                    # Rescale neutral shift to match dh_w norm as a sharp geometry-disruption check
                    d_hm_matched = d_hm_neutral / (np.linalg.norm(d_hm_neutral) + 1e-12) * np.linalg.norm(dh_w)
                    # Within-reader task-relevant positive control: same-lemma/sense frame when available
                    same_frame = [k for k in range(n_recs) if k != i and states_cache[r_ck][k]["item"]["lemma"] == lem and states_cache[r_ck][k]["item"]["sense_is_A"] == it["sense_is_A"]]
                    pos_idx = same_frame[0] if same_frame else ((i + 1) % n_recs)
                    hm_pos_vec = states_cache[r_ck][pos_idx]["hm"][L] - r_rec["hm"][L]
                    hm_pos_vec = hm_pos_vec / (np.linalg.norm(hm_pos_vec) + 1e-12) * np.linalg.norm(dh_w)

                    doses = [("natural", dh_w), ("neutral_norm_matched", d_hm_matched), ("within_reader_ctrl", hm_pos_vec)]
                    for mult in (0.5, 1.0, 1.5):
                        doses.append((f"common_norm_{mult}x", dh_u * (base_mean_norm[L] * mult)))

                    for dose_tag, vec_use in doses:
                        pp, lpp = _forward_patch(r_ck, it["ids_mention"], L, vec_use)
                        km = kl_decompose(r_rec["pf"], r_rec["pm"], pp, tid)
                        d_rw = (_logsumexp_ids(lpp, r_ids) - _logsumexp_ids(lpp, w_ids)) - (_logsumexp_ids(r_rec["lpm"], r_ids) - _logsumexp_ids(r_rec["lpm"], w_ids))
                        arm_lem[dose_tag][lem].append([km["delta_logp_X"], d_rw, km["kl_cond_reduction_nats"], km["R"], km["kl_nonx"]])

                cell_out = {"writer_cos_to_reader_mean": float(np.mean(align_vals)), "doses": {}}
                for dose_tag, by_l in arm_lem.items():
                    flat_r = [x[3] for v in by_l.values() for x in v if np.isfinite(x[3])]
                    cell_out["doses"][dose_tag] = {
                        "delta_logp_X": _cluster_boot({l: [x[0] for x in v] for l, v in by_l.items()}),
                        "d_log_odds_rw": _cluster_boot({l: [x[1] for x in v] for l, v in by_l.items()}),
                        "kl_cond_reduction_nats": _cluster_boot({l: [x[2] for x in v] for l, v in by_l.items()}),
                        "R": _cluster_boot({l: [x[3] for x in v] for l, v in by_l.items()}),
                        "median_R": float(np.median(flat_r)) if flat_r else float("nan"),
                        "kl_nonx": _cluster_boot({l: [x[4] for x in v] for l, v in by_l.items()}),
                    }
                swap_results[f"L{L}"][cell_key] = cell_out
                nat_c = cell_out["doses"]["natural"]
                cmn_c = cell_out["doses"]["common_norm_1.0x"]
                log(f"  [L{L} {cell_key:48s}] cos={cell_out['writer_cos_to_reader_mean']:+.3f} | "
                    f"nat(dlX={nat_c['delta_logp_X']['mean']:+.3f}, rw={nat_c['d_log_odds_rw']['mean']:+.3f}) | "
                    f"cmn1x(dlX={cmn_c['delta_logp_X']['mean']:+.3f}, rw={cmn_c['d_log_odds_rw']['mean']:+.3f})")

    # =========================================================================
    # PART 3: Global Format Rules (`lowercase`, `no_commas`) Trajectory + Writer x Reader
    # =========================================================================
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

    gsm_fmt = load_gsm8k_test(n=(6 if smoke else 24), seed=404)
    fmt_results: Dict[str, Any] = {}
    for dom_f, rule_txt, pref_txt, pos_m, neg_m in (
        ("lowercase", "\nRequirement: Use only lowercase letters inside your reasoning stage.", "To solve this step by step, let's", lower_m, upper_m),
        ("no_commas", "\nRequirement: Write your reasoning stage without using any commas.", "First we read the problem carefully", noncomma_m, comma_m),
    ):
        def _lo_fmt(lp_v: torch.Tensor) -> float:
            return float((torch.logsumexp(lp_v[pos_m], 0) - torch.logsumexp(lp_v[neg_m], 0)).item())

        fmt_cache: Dict[Optional[str], List[Dict[str, Any]]] = defaultdict(list)
        fmt_traj: Dict[str, Any] = {}
        for ck in ckpt_names:
            lbl = ckpt_labels[ck]
            norms_l, gains_l, nat_ds_l, lo_n_l = defaultdict(list), defaultdict(list), [], []
            for qit in gsm_fmt:
                ids_f = tok.encode(render_region_prompt(tok, qit["question"] + rule_txt, model_key, region="think") + pref_txt, add_special_tokens=False)
                ids_n = tok.encode(render_region_prompt(tok, qit["question"], model_key, region="think") + pref_txt, add_special_tokens=False)
                _, lpf_q, hsf_q = _forward_capture(ck, ids_f)
                _, lpn_q, hsn_q = _forward_capture(ck, ids_n)
                lo_n = _lo_fmt(lpn_q)
                lo_n_l.append(lo_n)
                nat_ds_l.append(_lo_fmt(lpf_q) - lo_n)
                dh_q = {L: hsf_q[L] - hsn_q[L] for L in swap_layers}
                fmt_cache[ck].append({"ids_n": ids_n, "lo_n": lo_n, "dh": dh_q})
                for L in swap_layers:
                    ndh = float(np.linalg.norm(dh_q[L]))
                    _, lpp_q = _forward_patch(ck, ids_n, L, dh_q[L])
                    d_lo = _lo_fmt(lpp_q) - lo_n
                    norms_l[L].append(ndh)
                    gains_l[L].append(float(d_lo / max(ndh, 1e-6)))
            fmt_traj[lbl] = {
                "no_inst_lo_n": _cluster_boot({str(i): [v] for i, v in enumerate(lo_n_l)}),
                "nat_d_log_odds": _cluster_boot({str(i): [v] for i, v in enumerate(nat_ds_l)}),
                "layers": {
                    f"L{L}": {
                        "norm_dh": _cluster_boot({str(i): [v] for i, v in enumerate(norms_l[L])}),
                        "gain_per_norm": _cluster_boot({str(i): [v] for i, v in enumerate(gains_l[L])}),
                    }
                    for L in swap_layers
                },
            }

        # Format Writer x Reader swaps across endpoints at common Base mean norm
        fmt_swaps: Dict[str, Any] = {}
        for L in swap_layers:
            fmt_swaps[f"L{L}"] = {}
            base_fmt_norm = float(np.mean([np.linalg.norm(r["dh"][L]) for r in fmt_cache[None]]))
            for w_ck in endpoints_clean:
                for r_ck in endpoints_clean:
                    ck_key = f"W={ckpt_labels[w_ck]}__R={ckpt_labels[r_ck]}"
                    d_nat_list, d_cmn_list, cos_list = [], [], []
                    for i in range(len(gsm_fmt)):
                        dh_w = fmt_cache[w_ck][i]["dh"][L]
                        dh_r = fmt_cache[r_ck][i]["dh"][L]
                        cos_list.append(cos_sim(dh_w, dh_r))
                        dh_u = dh_w / (np.linalg.norm(dh_w) + 1e-12)
                        _, lpp_nat = _forward_patch(r_ck, fmt_cache[r_ck][i]["ids_n"], L, dh_w)
                        _, lpp_cmn = _forward_patch(r_ck, fmt_cache[r_ck][i]["ids_n"], L, dh_u * base_fmt_norm)
                        d_nat_list.append(_lo_fmt(lpp_nat) - fmt_cache[r_ck][i]["lo_n"])
                        d_cmn_list.append(_lo_fmt(lpp_cmn) - fmt_cache[r_ck][i]["lo_n"])
                    fmt_swaps[f"L{L}"][ck_key] = {
                        "cos": float(np.mean(cos_list)),
                        "nat_d_log_odds": _cluster_boot({str(i): [v] for i, v in enumerate(d_nat_list)}),
                        "cmn1x_d_log_odds": _cluster_boot({str(i): [v] for i, v in enumerate(d_cmn_list)}),
                    }
            # Paired diffs on R=openr1 - R=base (W=base) and W=openr1 - W=base (R=base)
            o1_ep = [ep for ep in endpoints_clean if ep is not None and "std_grpo" in ckpt_labels[ep] and "gsm" not in ckpt_labels[ep]]
            if o1_ep:
                o1_lbl = ckpt_labels[o1_ep[0]]
                base_base = fmt_swaps[f"L{L}"]["W=base__R=base"]["cmn1x_d_log_odds"]["mean"]
                r_o1 = fmt_swaps[f"L{L}"][f"W=base__R={o1_lbl}"]["cmn1x_d_log_odds"]["mean"]
                w_o1 = fmt_swaps[f"L{L}"][f"W={o1_lbl}__R=base"]["cmn1x_d_log_odds"]["mean"]
                log(f"  [FormatWR {dom_f:9s} L{L}] cmn1x B/B={base_base:+.3f} | R=OpenR1={r_o1:+.3f} | W=OpenR1={w_o1:+.3f}")
        fmt_results[dom_f] = {"trajectory": fmt_traj, "writer_x_reader": fmt_swaps}

    out_path = f"{out_dir}/{model_key}_rlvr_writer_reader.json"
    dump({
        "git_hash": get_git_hash(),
        "model": model_key,
        "checkpoints": [ckpt_labels[c] for c in ckpt_names],
        "n_items": len(eval_items),
        "trajectory": traj_summary,
        "writer_x_reader_swaps": swap_results,
        "format_rule_writer_reader": fmt_results,
    }, out_path)
    log(f"Saved Section 03 RLVR Writer x Reader -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--ckpts", nargs="+", default=[
        "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0@50,100,150",
        "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s1@150",
        "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0@150",
        "results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140@35,70,140",
    ])
    ap.add_argument("--out", default="results/sec03_rlvr_wr")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    clock = Clock(110.0)
    run_rlvr_writer_reader(args.model, args.ckpts, args.out, smoke=args.smoke)
    log(f"RLVR WriterxReader done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
