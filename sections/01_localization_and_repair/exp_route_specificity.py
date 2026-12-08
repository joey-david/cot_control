"""Section 1 CoT Route Specificity Fix: Contrastive / Prose-Whitened Reasoning Route vs. Raw PCA.

Fixes the raw-PCA confound (generic sentence-update variance vs. reasoning-specific CoT trajectory):
  1. Collects sentence-level mid-layer residual updates Delta h_i = h_end - h_start for:
       - Math CoT inside <think> (GSM8K + MATH-500, split 50/50 fit/held-out)
       - Non-reasoning encyclopedic/narrative prose (matched sentence structure, zero math/CoT, 50/50 fit/held-out)
  2. Fits four equal-dimension (k=16) subspaces on the fit split:
       - Raw CoT PCA-16        (old Section 1 baseline)
       - Prose PCA-16          (generic language/discourse baseline)
       - CoT-Specific GEV-16   (generalized eigenvectors maximizing Var_CoT / (Var_Prose + gamma I))
       - Random 16-D
  3. Evaluates on HELD-OUT GSM8K, HELD-OUT MATH-500, and HELD-OUT Prose:
       (a) Held-out variance explained on CoT vs. Prose & CoT/Prose enrichment ratio
       (b) Cross-dataset generalization (fit GSM8K-vs-Prose -> evaluate on MATH-500-vs-Prose)
       (c) Semantic separation of verify / backtrack / plan / other / compute along CoT-Specific Axis 1 vs Raw PC1 vs Prose PC1
       (d) Causal double dissociation: projecting out each 16-D subspace at mid-layer during held-out Math CoT vs Prose
           and measuring KL(p_clean || p_proj) and delta NLL.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log, subspace_overlap
from rebuild_common import load_gsm8k_test, render_region_prompt
from tasks import load_math500_items


PROSE_PROMPTS = [
    "Explain how photosynthesis converts sunlight into chemical energy in plants, in about six clear sentences.",
    "Describe how Johannes Gutenberg's printing press changed European publishing in the fifteenth century, in six sentences.",
    "Explain the stages of the Earth's water cycle from evaporation to precipitation, in six clear sentences.",
    "Describe how plate tectonics shapes ocean basins and mountain ranges, in six clear sentences.",
    "Explain how ancient Roman aqueducts moved water into cities without electric pumps, in six clear sentences.",
    "Describe how the human immune system recognizes and clears bacterial infections, in six clear sentences.",
    "Explain the historical role of the Silk Road in connecting East Asia and the Mediterranean, in six clear sentences.",
    "Describe how James Watt improved the steam engine during the Industrial Revolution, in six clear sentences.",
    "Explain how surface winds and water density drive global ocean currents, in six clear sentences.",
    "Describe how insect pollination works in flowering plants, in six clear sentences.",
    "Explain why stone arch bridges can carry heavy loads for centuries, in six clear sentences.",
    "Describe how sound waves travel through air and different materials, in six clear sentences.",
    "Explain how yeast fermentation makes bread dough rise, in six clear sentences.",
    "Describe how migratory songbirds navigate across continents each autumn, in six clear sentences.",
    "Explain how silica sand is turned into transparent glass, in six clear sentences.",
    "Describe how electrical charge builds inside thunderclouds to produce lightning, in six clear sentences.",
    "Explain how coral reefs form and support marine biodiversity, in six clear sentences.",
    "Describe how vaccines train adaptive immunity without causing full disease, in six clear sentences.",
    "Explain how glacial erosion carves U-shaped valleys and fjords, in six clear sentences.",
    "Describe how honeybees organize foraging and communicate food locations, in six clear sentences.",
    "Explain how geothermal power plants generate electricity from underground heat, in six clear sentences.",
    "Describe how medieval guilds regulated craft training and quality standards, in six clear sentences.",
    "Explain how telescopes use lenses or mirrors to gather faint starlight, in six clear sentences.",
    "Describe how river deltas form where sediment-rich rivers meet the sea, in six clear sentences.",
    "Explain how sleep supports memory consolidation in mammals, in six clear sentences.",
    "Describe how the compass transformed open-ocean navigation, in six clear sentences.",
    "Explain how soil microbes recycle nutrients from fallen leaves, in six clear sentences.",
    "Describe how musical wind instruments produce different pitches, in six clear sentences.",
    "Explain how satellites remain in stable orbit around Earth, in six clear sentences.",
    "Describe how desert cacti conserve water in arid climates, in six clear sentences.",
    "Explain how coffee beans are harvested, processed, and roasted, in six clear sentences.",
    "Describe how suspension bridges distribute weight across cables and towers, in six clear sentences.",
    "Explain how auroras form when solar particles interact with Earth's upper atmosphere, in six clear sentences.",
    "Describe how papermaking spread from ancient China across Asia and Europe, in six clear sentences.",
    "Explain how volcanoes erupt when pressure builds in underground magma chambers, in six clear sentences.",
    "Describe how octopuses change skin color and texture to camouflage themselves, in six clear sentences.",
    "Explain how refrigeration cycles remove heat from an insulated space, in six clear sentences.",
    "Describe how estuaries mix freshwater and seawater to create productive habitats, in six clear sentences.",
    "Explain how fossils form when organic remains are buried under sediment, in six clear sentences.",
    "Describe how the telegraph revolutionized long-distance communication in the nineteenth century, in six clear sentences.",
    "Explain how trees transport water from their roots to high canopy leaves, in six clear sentences.",
    "Describe how earthquakes generate seismic waves measured by seismographs, in six clear sentences.",
    "Explain how cheese is made through milk coagulation and aging, in six clear sentences.",
    "Describe how whales use echolocation or low-frequency songs underwater, in six clear sentences.",
    "Explain how solar photovoltaic cells convert light directly into electric current, in six clear sentences.",
    "Describe how ancient Egyptian scribes made writing sheets from papyrus reeds, in six clear sentences.",
    "Explain how tides are driven by the gravitational pull of the Moon and Sun, in six clear sentences.",
    "Describe how antibiotics target bacterial cell walls or protein synthesis, in six clear sentences.",
    "Explain how mountain rain shadows create dry regions downwind of tall peaks, in six clear sentences.",
    "Describe how bronze metallurgy transformed tools and trade in the ancient world, in six clear sentences.",
    "Explain how fiber-optic cables transmit data using total internal reflection, in six clear sentences.",
    "Describe how hibernation allows small mammals to survive winter food shortages, in six clear sentences.",
    "Explain how pottery kilns harden wet clay into durable ceramic vessels, in six clear sentences.",
    "Describe how hurricanes draw energy from warm tropical ocean surfaces, in six clear sentences.",
    "Explain how blood circulates through the heart, lungs, and systemic vessels, in six clear sentences.",
    "Describe how canals and locks allow ships to climb over changes in elevation, in six clear sentences.",
    "Explain how compost piles break down kitchen and garden waste into rich humus, in six clear sentences.",
    "Describe how echolocating bats hunt flying insects in complete darkness, in six clear sentences.",
    "Explain how wind turbines convert moving air into electrical power, in six clear sentences.",
    "Describe how medieval illuminated manuscripts were illustrated with mineral pigments, in six clear sentences.",
    "Explain how permafrost stores ancient organic carbon in Arctic tundra, in six clear sentences.",
    "Describe how silk fibers are harvested from silkworm cocoons and woven, in six clear sentences.",
    "Explain how barometers measure atmospheric pressure to forecast weather shifts, in six clear sentences.",
    "Describe how wetlands filter pollutants and buffer coastal storm surges, in six clear sentences.",
]


def _tag_sentence(sent: str) -> str:
    s = sent.lower().strip()
    if any(w in s for w in ("wait", "actually", "hold on", "oops", "mistake", "instead", "hmm", "let me re", "re-read", "wrong", "correction")):
        return "backtrack"
    if any(w in s for w in ("check", "verify", "double", "confirm", "makes sense", "let's make sure", "sanity")):
        return "verify"
    if any(w in s for w in ("let's ", "we need to", "first,", "first ", "to find", "plan", "step ", "let us")):
        return "plan"
    if re.search(r"(\d+\s*[\+\-\*\/=×÷]\s*\d+|=\s*\d+|\d+\s*(times|plus|minus|divided))", s):
        return "compute"
    return "other"


def _split_sentences(text: str, max_sents: int = 12) -> List[str]:
    clean = text.split("</think>")[0].strip()
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(s.strip()) >= 12]
    return parts[:max_sents]


@torch.no_grad()
def _generate_traces(model_key: str, prompts: List[str], max_tokens: int = 512, seed: int = 42) -> List[str]:
    if not model_key.startswith("olmo3"):
        try:
            from vllm import LLM, SamplingParams
            llm = LLM(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=4096)
            sp = SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=max_tokens, seed=seed, skip_special_tokens=False)
            outs = llm.generate(prompts, sp)
            txts = [r.outputs[0].text for r in outs]
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return txts
        except Exception as e:
            log(f"[{model_key}] vLLM fallback ({e}); using HF generate")

    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()
    torch.manual_seed(seed)
    txts: List[str] = []
    bs = 16
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            txts.append(tok.decode(gen[j, in_len:], skip_special_tokens=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return txts


@torch.no_grad()
def _extract_sentence_updates(
    model, tok, prompts: List[str], traces: List[str], mid_layer: int, domain_tag: str
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Extract mid-layer residual updates Delta h_i = h_end - h_start for every sentence."""
    dev = model.device
    deltas: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    for pi, (p, tr) in enumerate(zip(prompts, traces)):
        sents = _split_sentences(tr, max_sents=12)
        if len(sents) < 2:
            continue
        p_ids = tok.encode(p, add_special_tokens=False)
        full_ids = list(p_ids)
        bounds: List[Tuple[int, int, str]] = []
        for s in sents:
            s_ids = tok.encode((" " if len(full_ids) > len(p_ids) else "") + s, add_special_tokens=False)
            if len(s_ids) < 3 or len(full_ids) + len(s_ids) >= 1200:
                continue
            b0 = len(full_ids) - 1
            full_ids.extend(s_ids)
            b1 = len(full_ids) - 1
            bounds.append((b0, b1, s))
        if not bounds:
            continue
        inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
        out = model(inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[mid_layer + 1][0].float().cpu().numpy()
        for si, (b0, b1, s_txt) in enumerate(bounds):
            deltas.append(hs[b1] - hs[b0])
            meta.append({"item_idx": pi, "sent_idx": si, "domain": domain_tag, "cat": _tag_sentence(s_txt), "n_tok": b1 - b0})
    return np.stack(deltas, axis=0), meta


def _rms_center(X_fit: np.ndarray, X_list: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Exact Section 1 preprocessing: coordinate-wise RMS scale + mean center (fit on combined fit data)."""
    rms = np.sqrt(np.mean(X_fit ** 2, axis=0) + 1e-8)
    X_fit_n = X_fit / rms
    mu = np.mean(X_fit_n, axis=0)
    return X_fit_n - mu, [(X / rms) - mu for X in X_list], rms, mu


def _top_pca(X: np.ndarray, k: int = 16) -> np.ndarray:
    """Return (d, k) orthonormal top-k PCs of centered X."""
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return vt[:k].T


def _cot_specific_gev(X_cot: np.ndarray, X_prose: np.ndarray, k: int = 16, reg_frac: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Solve generalized eigenvalue problem Sigma_cot v = lam (Sigma_prose + gamma I) v.
    Returns (U_orth (d, k) QR-orthonormalized in Euclidean space, raw generalized eigenvalues).
    """
    n_c, d = X_cot.shape
    n_p = X_prose.shape[0]
    S_c = (X_cot.T @ X_cot) / max(n_c, 1)
    S_p = (X_prose.T @ X_prose) / max(n_p, 1)
    gamma = reg_frac * (np.trace(S_p) / d + 1e-6)
    B = S_p + gamma * np.eye(d, dtype=np.float64)
    # Solve in float64 for numerical accuracy; pick top-k largest generalized eigenvalues
    evals, evecs = eigh(S_c, B, subset_by_index=[d - k, d - 1])
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    V = evecs[:, order]  # (d, k) ordered by CoT/Prose variance ratio
    # QR preserves span(V[:, :j]) for every j=1..k so axis 1 is exact top GEV direction!
    Q, _ = np.linalg.qr(V)
    # Orient column 0 to match V[:, 0]
    for j in range(k):
        if np.dot(Q[:, j], V[:, j]) < 0:
            Q[:, j] = -Q[:, j]
    return Q[:, :k], evals


def _var_explained(X: np.ndarray, U: np.ndarray) -> float:
    tot = float(np.sum(X ** 2))
    if tot <= 1e-12:
        return 0.0
    proj = X @ U
    return float(np.sum(proj ** 2) / tot)


@torch.no_grad()
def _causal_subspace_ablation(
    model,
    tok,
    prompts: List[str],
    traces: List[str],
    mid_layer: int,
    U_dict: Dict[str, np.ndarray],
    rms: np.ndarray,
    n_ev: int = 48,
) -> Dict[str, Dict[str, Any]]:
    """Project out each 16-D subspace (in RMS-normalized coordinates -> mapped back) from mid-layer residual
    across generated tokens, measuring exact next-token KL(p_clean || p_proj) and delta NLL.
    """
    dev = model.device
    # Precompute projection matrices in raw residual coordinates: P = D_rms U (U^T D_rms^-1) -> wait:
    # Even cleaner & norm-matched: project directly in Euclidean residual coordinates using unit-orthonormal basis U_euc = qr(rms[:, None] * U)!
    euc_bases = {}
    for name, U in U_dict.items():
        # Map direction back to residual space and orthonormalize so every subspace projects out an EXACT 16-D orthogonal subspace!
        Q, _ = np.linalg.qr(rms[:, None] * U)
        euc_bases[name] = torch.tensor(Q[:, : U.shape[1]], dtype=torch.float32, device=dev)

    # Prepare evaluation sequences (prompt + first 96 generated tokens)
    seqs = []
    for p, tr in zip(prompts, traces):
        p_ids = tok.encode(p, add_special_tokens=False)
        t_ids = tok.encode(tr.split("</think>")[0], add_special_tokens=False)[:96]
        if len(t_ids) < 16:
            continue
        seqs.append((p_ids, t_ids))
        if len(seqs) >= n_ev:
            break

    # Clean logits once
    clean_lps = []
    for p_ids, t_ids in seqs:
        ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
        out = model(ids, use_cache=False)
        s0 = len(p_ids) - 1
        clean_lps.append(F.log_softmax(out.logits[0, s0:-1].float(), dim=-1).cpu())

    res = {}
    for name, U_t in euc_bases.items():
        kls, dnlls = [], []
        for (p_ids, t_ids), lp_c in zip(seqs, clean_lps):
            ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
            s0 = len(p_ids)
            def _hk(_m, _inp, out_h, ut=U_t, start=s0):
                h = (out_h[0] if isinstance(out_h, tuple) else out_h).clone()
                seg = h[:, start:, :].float()
                u_dev = ut.to(seg.device)
                # Project out exact 16-D subspace on generated tokens
                proj = (seg @ u_dev) @ u_dev.T
                h[:, start:, :] = (seg - proj).to(h.dtype)
                return (h,) + tuple(out_h[1:]) if isinstance(out_h, tuple) else h
            hdl = model.model.layers[mid_layer].register_forward_hook(_hk)
            try:
                out = model(ids, use_cache=False)
                lp_a = F.log_softmax(out.logits[0, s0 - 1 : -1].float(), dim=-1).cpu()
            finally:
                hdl.remove()
            kl = float((lp_c.exp() * (lp_c - lp_a)).sum(-1).mean().item())
            tgt = torch.tensor(t_ids, dtype=torch.long)
            nll_c = -lp_c[torch.arange(len(t_ids)), tgt].mean().item()
            nll_a = -lp_a[torch.arange(len(t_ids)), tgt].mean().item()
            kls.append(kl)
            dnlls.append(float(nll_a - nll_c))
        res[name] = {"kl_mean": float(np.mean(kls)), "kl_ci95": boot_ci(kls), "dnll_mean": float(np.mean(dnlls)), "dnll_ci95": boot_ci(dnlls)}
    return res


def eval_model(model_key: str, n_items: int, smoke: bool, out_dir: str) -> Dict[str, Any]:
    clock = Clock(110.0)
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    n_g = 12 if smoke else n_items
    n_m = 12 if smoke else n_items
    n_p = 12 if smoke else min(n_items, len(PROSE_PROMPTS))
    gsm = load_gsm8k_test(n=n_g, seed=42)
    math = load_math500_items(n=n_m, seed=43, min_level=1, max_level=5)

    p_gsm = [render_region_prompt(tok, it["question"].strip() + " Put your final answer within \\boxed{}.", model_key, region="think") for it in gsm]
    p_math = [render_region_prompt(tok, it["question"].strip() + " Put your final answer within \\boxed{}.", model_key, region="think") for it in math]
    p_prose = [render_region_prompt(tok, pr, model_key, region="answer") for pr in PROSE_PROMPTS[:n_p]]

    log(f"[{model_key}] Generating traces: gsm={len(p_gsm)}, math={len(p_math)}, prose={len(p_prose)}...")
    all_tx = _generate_traces(model_key, p_gsm + p_math + p_prose, max_tokens=(256 if smoke else 512), seed=42)
    tx_gsm = all_tx[: len(p_gsm)]
    tx_math = all_tx[len(p_gsm) : len(p_gsm) + len(p_math)]
    tx_prose = all_tx[len(p_gsm) + len(p_math) :]

    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()
    mid_L = int(model.config.num_hidden_layers) // 2

    X_gsm, m_gsm = _extract_sentence_updates(model, tok, p_gsm, tx_gsm, mid_L, "gsm8k")
    X_math, m_math = _extract_sentence_updates(model, tok, p_math, tx_math, mid_L, "math500")
    X_prose, m_prose = _extract_sentence_updates(model, tok, p_prose, tx_prose, mid_L, "prose")
    log(f"[{model_key}] Extracted updates @ L{mid_L}: gsm={X_gsm.shape}, math={X_math.shape}, prose={X_prose.shape}")

    # Strict 50/50 split by item_idx (zero problem leakage)
    def _split(X, meta, half):
        f_idx = [i for i, m in enumerate(meta) if m["item_idx"] < half]
        t_idx = [i for i, m in enumerate(meta) if m["item_idx"] >= half]
        return X[f_idx], [meta[i] for i in f_idx], X[t_idx], [meta[i] for i in t_idx]

    Xg_f, _, Xg_t, mg_t = _split(X_gsm, m_gsm, len(p_gsm) // 2)
    Xm_f, _, Xm_t, mm_t = _split(X_math, m_math, len(p_math) // 2)
    Xp_f, _, Xp_t, _ = _split(X_prose, m_prose, len(p_prose) // 2)

    X_cot_f = np.concatenate([Xg_f, Xm_f], axis=0)
    X_cot_t = np.concatenate([Xg_t, Xm_t], axis=0)
    m_cot_t = mg_t + mm_t

    # Fit RMS scale + centering on fit split (balanced CoT + Prose so neither dominates scale)
    X_bal = np.concatenate([X_cot_f, Xp_f], axis=0)
    _, [Xc_f, Xc_t, Xgf_n, Xgt_n, Xmf_n, Xmt_n, Xp_fn, Xp_tn], rms, _ = _rms_center(
        X_bal, [X_cot_f, X_cot_t, Xg_f, Xg_t, Xm_f, Xm_t, Xp_f, Xp_t]
    )

    k = 16
    U_raw = _top_pca(Xc_f, k=k)
    U_prose = _top_pca(Xp_fn, k=k)
    U_gev, gev_evals = _cot_specific_gev(Xc_f, Xp_fn, k=k, reg_frac=0.05)
    rng = np.random.default_rng(123)
    U_rnd, _ = np.linalg.qr(rng.standard_normal((Xc_f.shape[1], k)))

    # Cross-dataset generalization: fit GEV on GSM8K vs Prose, fit GEV on MATH-500 vs Prose
    U_gev_gsm, _ = _cot_specific_gev(Xgf_n, Xp_fn, k=k, reg_frac=0.05)
    U_gev_math, _ = _cot_specific_gev(Xmf_n, Xp_fn, k=k, reg_frac=0.05)

    bases = {"raw_pca16": U_raw, "prose_pca16": U_prose, "cot_specific_gev16": U_gev, "random16": U_rnd}
    var_table = {}
    for bname, U in bases.items():
        vc = _var_explained(Xc_t, U)
        vp = _var_explained(Xp_tn, U)
        vc1 = _var_explained(Xc_t, U[:, :1])
        vp1 = _var_explained(Xp_tn, U[:, :1])
        # Direct mean squared projection (not divided by total) for exact Rayleigh ratio on held-out
        ms_c = float(np.mean(np.sum((Xc_t @ U) ** 2, axis=1)))
        ms_p = float(np.mean(np.sum((Xp_tn @ U) ** 2, axis=1)))
        ms_c1 = float(np.mean((Xc_t @ U[:, 0]) ** 2))
        ms_p1 = float(np.mean((Xp_tn @ U[:, 0]) ** 2))
        var_table[bname] = {
            "held_cot_var_frac": vc,
            "held_prose_var_frac": vp,
            "held_enrichment_16d": ms_c / max(ms_p, 1e-8),
            "held_enrichment_axis1": ms_c1 / max(ms_p1, 1e-8),
            "held_var_ratio_frac": vc / max(vp, 1e-8),
            "axis1_cot_frac": vc1,
            "axis1_prose_frac": vp1,
        }

    # Cross-dataset transfer (GSM8K-fitted GEV -> MATH-500 held-out vs Prose held-out)
    ms_m_from_g = float(np.mean(np.sum((Xmt_n @ U_gev_gsm) ** 2, axis=1)))
    ms_p_from_g = float(np.mean(np.sum((Xp_tn @ U_gev_gsm) ** 2, axis=1)))
    cross_ds = {
        "gev_gsm_to_math_enrichment": ms_m_from_g / max(ms_p_from_g, 1e-8),
        "gev_gsm_math_subspace_overlap": float(subspace_overlap(U_gev_gsm, U_gev_math)),
        "raw_vs_prose_overlap": float(subspace_overlap(U_raw, U_prose)),
        "gev_vs_prose_overlap": float(subspace_overlap(U_gev, U_prose)),
        "gev_vs_raw_overlap": float(subspace_overlap(U_gev, U_raw)),
    }

    # Semantic separation on held-out CoT sentences along Axis 1 of Raw PCA, Prose PCA, and CoT-Specific GEV
    cats = ("verify", "backtrack", "plan", "other", "compute")
    semantic = {}
    for bname, U in (("raw_pca16", U_raw), ("prose_pca16", U_prose), ("cot_specific_gev16", U_gev)):
        z1 = Xc_t @ U[:, 0]
        # Orient axis so (verify + backtrack) mean >= compute mean for consistent comparison
        vb = [z1[i] for i, m in enumerate(m_cot_t) if m["cat"] in ("verify", "backtrack")]
        cp = [z1[i] for i, m in enumerate(m_cot_t) if m["cat"] == "compute"]
        if vb and cp and np.mean(vb) < np.mean(cp):
            z1 = -z1
        z1_std = (z1 - np.mean(z1)) / (np.std(z1) + 1e-8)
        by_cat = {}
        for c in cats:
            vals = [float(z1_std[i]) for i, m in enumerate(m_cot_t) if m["cat"] == c]
            by_cat[c] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else 0.0, "ci95": boot_ci(vals) if len(vals) >= 3 else [0.0, 0.0]}
        # Binary AUROC: (verify + backtrack) vs compute on held-out sentences
        y_bin = [1 for m in m_cot_t if m["cat"] in ("verify", "backtrack")] + [0 for m in m_cot_t if m["cat"] == "compute"]
        s_bin = [float(z1_std[i]) for i, m in enumerate(m_cot_t) if m["cat"] in ("verify", "backtrack")] + [float(z1_std[i]) for i, m in enumerate(m_cot_t) if m["cat"] == "compute"]
        auroc = float(roc_auc_score(y_bin, s_bin)) if len(set(y_bin)) == 2 else 0.5
        semantic[bname] = {"by_cat_z": by_cat, "auroc_vb_vs_compute": auroc}

    # Causal double dissociation: mid-layer 16-D projection on held-out CoT vs held-out Prose
    log(f"[{model_key}] Running causal 16-D subspace projection on held-out CoT vs Prose...")
    n_c_ev = 8 if smoke else 40
    h_gsm = len(p_gsm) // 2
    h_math = len(p_math) // 2
    h_prose = len(p_prose) // 2
    causal_cot = _causal_subspace_ablation(model, tok, p_gsm[h_gsm:] + p_math[h_math:], tx_gsm[h_gsm:] + tx_math[h_math:], mid_L, bases, rms, n_ev=n_c_ev)
    causal_prose = _causal_subspace_ablation(model, tok, p_prose[h_prose:], tx_prose[h_prose:], mid_L, bases, rms, n_ev=min(n_c_ev, len(p_prose) - h_prose))
    causal_ratio = {
        b: {
            "cot_kl": causal_cot[b]["kl_mean"],
            "prose_kl": causal_prose[b]["kl_mean"],
            "kl_ratio_cot_over_prose": causal_cot[b]["kl_mean"] / max(causal_prose[b]["kl_mean"], 1e-6),
            "cot_dnll": causal_cot[b]["dnll_mean"],
            "prose_dnll": causal_prose[b]["dnll_mean"],
        }
        for b in bases
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "mid_layer": mid_L,
        "counts": {"cot_fit": int(Xc_f.shape[0]), "cot_held": int(Xc_t.shape[0]), "prose_fit": int(Xp_fn.shape[0]), "prose_held": int(Xp_tn.shape[0])},
        "variance_and_enrichment": var_table,
        "cross_dataset": cross_ds,
        "semantic_axis1": semantic,
        "causal_double_dissociation": {"cot": causal_cot, "prose": causal_prose, "summary": causal_ratio},
        "gev_top5_fit_evals": [float(x) for x in gev_evals[:5]],
    }
    tag = "_smoke" if smoke else ""
    out_p = Path(out_dir) / f"{model_key}_route_specificity{tag}.json"
    dump(res, str(out_p))
    log(f"[{model_key}] Route specificity done in {clock.used_min():.1f}m -> {out_p}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3-0.6b,qwen3-1.7b,qwen3-4b,qwen3-8b")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default="results/sec01_route_specificity")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        eval_model(m, args.n, args.smoke, args.out)


if __name__ == "__main__":
    main()
