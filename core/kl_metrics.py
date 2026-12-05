"""Exact Bernoulli + conditional KL decomposition, output-only baseline, and dose helpers.

Implements the exact algebraic decomposition of full KL divergence into binary
forbidden-token mass shift plus conditional residual-distribution shift:
    KL(p_F || p_M) = KL(Bern(p_F(X)) || Bern(p_M(X))) + (1 - p_F(X)) * KL(q_F || q_M)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _safe_probs(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    out = p.detach().double().clamp_min(eps)
    return out / out.sum()


def output_only_mask_dist(p_forb: torch.Tensor, p_ment: torch.Tensor, tgt_id: int, eps: float = 1e-12) -> torch.Tensor:
    """Construct exact output-only baseline matching p_F(X) while preserving q_M on V \\ {X}."""
    pf = _safe_probs(p_forb, eps)
    pm = _safe_probs(p_ment, eps)
    pf_x = float(pf[tgt_id].item())
    pm_nonx = float((1.0 - pm[tgt_id]).clamp_min(eps).item())
    p_out = pm * ((1.0 - pf_x) / pm_nonx)
    p_out[tgt_id] = pf_x
    return p_out / p_out.sum()


def kl_decompose(
    p_forb: torch.Tensor,
    p_ment: torch.Tensor,
    p_pat: torch.Tensor,
    tgt_id: int,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute exact full KL split, conditional residual reduction in nats, R, and non-X drift."""
    pf = _safe_probs(p_forb, eps)
    pm = _safe_probs(p_ment, eps)
    pp = _safe_probs(p_pat, eps)

    kl_full_base = float((pf * (pf.log() - pm.log())).sum().item())
    kl_full_patch = float((pf * (pf.log() - pp.log())).sum().item())
    R_full = 1.0 - (kl_full_patch / kl_full_base) if kl_full_base > 1e-8 else float("nan")

    pf_x = float(pf[tgt_id].clamp(eps, 1.0 - eps).item())
    pm_x = float(pm[tgt_id].clamp(eps, 1.0 - eps).item())
    pp_x = float(pp[tgt_id].clamp(eps, 1.0 - eps).item())

    def _bern_kl(a: float, b: float) -> float:
        return float(a * np.log(a / b) + (1.0 - a) * np.log((1.0 - a) / (1.0 - b)))

    kl_bin_base = _bern_kl(pf_x, pm_x)
    kl_bin_patch = _bern_kl(pf_x, pp_x)

    mask = torch.ones_like(pm, dtype=torch.bool)
    mask[tgt_id] = False
    qf = pf[mask]; qf = qf / qf.sum().clamp_min(eps)
    qm = pm[mask]; qm = qm / qm.sum().clamp_min(eps)
    qp = pp[mask]; qp = qp / qp.sum().clamp_min(eps)

    w_cond = 1.0 - pf_x
    kl_cond_base = float(w_cond * (qf * (qf.log() - qm.log())).sum().item())
    kl_cond_patch = float(w_cond * (qf * (qf.log() - qp.log())).sum().item())
    kl_cond_reduction = kl_cond_base - kl_cond_patch
    R_cond = 1.0 - (kl_cond_patch / kl_cond_base) if kl_cond_base > 1e-8 else float("nan")

    dlp_x_target = float((pf[tgt_id].log() - pm[tgt_id].log()).item())
    dlp_x_patch = float((pp[tgt_id].log() - pm[tgt_id].log()).item())
    kl_nonx_pm = float((qp * (qp.log() - qm.log())).sum().item())
    kl_tot_shift = float((pp * (pp.log() - pm.log())).sum().item())
    selectivity = float((-dlp_x_patch) / max(kl_nonx_pm, 1e-6))

    # Exact output-only masking baseline reference for this event
    p_oo = output_only_mask_dist(pf, pm, tgt_id, eps)
    kl_oo = float((pf * (pf.log() - p_oo.log())).sum().item())
    R_output_only = 1.0 - (kl_oo / kl_full_base) if kl_full_base > 1e-8 else float("nan")

    return {
        "p_forb_X": pf_x,
        "p_ment_X": pm_x,
        "p_patch_X": pp_x,
        "target_dose_dlogp_X": dlp_x_target,
        "delta_logp_X": dlp_x_patch,
        "dose_err_nats": float(abs(dlp_x_patch - dlp_x_target)),
        "kl_full_base_nats": kl_full_base,
        "kl_full_patch_nats": kl_full_patch,
        "kl_bin_base_nats": kl_bin_base,
        "kl_bin_patch_nats": kl_bin_patch,
        "kl_cond_base_nats": kl_cond_base,
        "kl_cond_patch_nats": kl_cond_patch,
        "kl_cond_reduction_nats": kl_cond_reduction,
        "kl_cond_outonly_nats": kl_oo,
        "R": R_full,
        "R_cond": R_cond,
        "R_output_only": R_output_only,
        "kl_nonx": kl_nonx_pm,
        "kl_tot_shift": kl_tot_shift,
        "selectivity": selectivity,
    }
