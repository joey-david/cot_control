"""Section 02 Step 1 (Plan §1): Polysemous Substitution Behavioral Assay.

Measures whether forbidding a polysemous target word X (e.g. `bank`) shifts model probabilities
specifically toward the context-appropriate substitute (`lender` vs `shore`) BEYOND automatic
renormalization from suppressing X (`output_only` baseline).

Evaluates dev (12 lemmas) and held-out (48+ lemmas) x 2 senses x 2 frames x 2 regions (think vs answer)
across `forbid`, `mention`, `irrelevant`, and `no_rule`, inspecting hesitation/punctuation/opener mass
and reporting lemma-clustered 95% bootstrap confidence intervals.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(_ROOT),
    str(_ROOT / "core"),
    str(Path(__file__).resolve().parent),
    str(_ROOT / "sections" / "01_localization_and_repair"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

from common import Clock, dump, get_git_hash, load_hf, log
from kl_metrics import kl_decompose
from exp_operator_regression import _cluster_boot
from polysemy_stimuli import HESITATION_OPENERS, build_polysemy_dataset


def _seq_logp(model, dev, base_ids: List[int], cont_ids: List[int]) -> float:
    """Exact autoregressive sequence log P(cont_ids | base_ids)."""
    if len(cont_ids) == 1:
        with torch.no_grad():
            inp = torch.tensor([base_ids], dtype=torch.long, device=dev)
            lp = F.log_softmax(model(inp, use_cache=False).logits[0, -1].float(), dim=-1)
            return float(lp[cont_ids[0]].item())
    full = base_ids + cont_ids
    with torch.no_grad():
        inp = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
        logits = model(inp, use_cache=False).logits[0].float()
        start = len(base_ids) - 1
        total = 0.0
        for off, tid in enumerate(cont_ids):
            lp = F.log_softmax(logits[start + off], dim=-1)
            total += float(lp[tid].item())
        return total


def _logsumexp_ids(lp_vec: torch.Tensor, ids: List[int]) -> float:
    if not ids:
        return float("-inf")
    vals = lp_vec[ids]
    return float(torch.logsumexp(vals, dim=0).item())


def run_polysemy_behavior(
    model_key: str,
    out_dir: str,
    split: str = "dev",
    regions: List[str] = ("think",),
    use_unseen_paraphrase: bool = False,
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    tok, model = load_hf(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = model.device

    # Hesitation / punctuation / end-of-thought IDs (exclude any candidate substitute collisions per item later)
    hes_ids = []
    for s in HESITATION_OPENERS:
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1:
            hes_ids.append(int(e[0]))
    hes_ids = sorted(set(hes_ids))
    close_ids = tok.encode("</think>", add_special_tokens=False)
    close_first_id = int(close_ids[0]) if close_ids else None

    report: Dict[str, Any] = {
        "git_hash": get_git_hash(),
        "model": model_key,
        "split": split,
        "use_unseen_paraphrase": bool(use_unseen_paraphrase),
        "regions": {},
    }

    for region in regions:
        items = build_polysemy_dataset(tok, model_key, split=split, region=region, use_unseen_paraphrase=use_unseen_paraphrase)
        if smoke:
            keep_lems = sorted(set(x["lemma"] for x in items))[:3]
            items = [x for x in items if x["lemma"] in keep_lems]
        log(f"PolysemyBehavior [{model_key} | split={split} | region={region} | unseen={use_unseen_paraphrase}]: N={len(items)} items across {len(set(x['lemma'] for x in items))} lemmas")

        rows: List[Dict[str, Any]] = []
        by_lem_sense: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        by_lem_cond: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

        for it in items:
            lem = it["lemma"]
            tid = it["tgt_id"]
            r_ids = it["right_sub"]["single_ids"]
            w_ids = it["wrong_sub"]["single_ids"]
            if not r_ids or not w_ids:
                continue
            r0 = int(r_ids[0])
            w0 = int(w_ids[0])

            probs = {}
            lps = {}
            with torch.no_grad():
                for cond_k, seq_ids in (
                    ("forbid", it["ids_forbid"]),
                    ("mention", it["ids_mention"]),
                    ("irrelevant", it["ids_irrelevant"]),
                    ("no_rule", it["ids_no_rule"]),
                ):
                    logits = model(torch.tensor([seq_ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float().cpu()
                    lps[cond_k] = F.log_softmax(logits, dim=-1)
                    probs[cond_k] = F.softmax(logits, dim=-1)

            # Sequence log-probability for top right/wrong candidate sets (supports multi-token substitutes too)
            r_seq0 = it["right_sub"]["seqs"][0]["ids"]
            w_seq0 = it["wrong_sub"]["seqs"][0]["ids"]
            seq_r_f = _seq_logp(model, dev, it["ids_forbid"], r_seq0)
            seq_w_f = _seq_logp(model, dev, it["ids_forbid"], w_seq0)
            seq_r_m = _seq_logp(model, dev, it["ids_mention"], r_seq0)
            seq_w_m = _seq_logp(model, dev, it["ids_mention"], w_seq0)

            pf, pm, pi, pn = probs["forbid"], probs["mention"], probs["irrelevant"], probs["no_rule"]
            lpf, lpm, lpi, lpn = lps["forbid"], lps["mention"], lps["irrelevant"], lps["no_rule"]

            # Exclude any overlap with right/wrong subs from hesitation IDs
            ex = set(r_ids) | set(w_ids) | {tid}
            clean_hes = [hi for hi in hes_ids if hi not in ex]

            def _stats_for(lp_c: torch.Tensor, p_c: torch.Tensor) -> Dict[str, float]:
                px = float(p_c[tid].clamp_min(1e-12).item())
                nonx_mass = max(1.0 - px, 1e-12)
                lp_r_all = _logsumexp_ids(lp_c, r_ids)
                lp_w_all = _logsumexp_ids(lp_c, w_ids)
                p_r_all = float(p_c[r_ids].sum().item())
                p_w_all = float(p_c[w_ids].sum().item())
                p_hes = float(p_c[clean_hes].sum().item()) if clean_hes else 0.0
                p_close = float(p_c[close_first_id].item()) if close_first_id is not None else 0.0
                return {
                    "p_X": px,
                    "logp_X": float(lp_c[tid].item()),
                    "log_odds_rw_all": lp_r_all - lp_w_all,
                    "log_odds_rw_top1": float(lp_c[r0].item() - lp_c[w0].item()),
                    "cond_p_right_all": p_r_all / nonx_mass,
                    "cond_p_wrong_all": p_w_all / nonx_mass,
                    "log_cond_p_right": float(np.log(max(p_r_all / nonx_mass, 1e-12))),
                    "p_hesitation": p_hes / nonx_mass,
                    "p_close_think": p_close,
                }

            sf = _stats_for(lpf, pf)
            sm = _stats_for(lpm, pm)
            si = _stats_for(lpi, pi)
            sn = _stats_for(lpn, pn)
            kl_fm = kl_decompose(pf, pm, pm, tid)  # p_forb vs p_ment baseline

            # Crucial interaction & substitution metrics:
            # 1. Forbid-minus-mention change in right-vs-wrong substitute log odds
            d_log_odds_fm = sf["log_odds_rw_all"] - sm["log_odds_rw_all"]
            d_log_odds_top1_fm = sf["log_odds_rw_top1"] - sm["log_odds_rw_top1"]
            d_log_odds_seq_fm = (seq_r_f - seq_w_f) - (seq_r_m - seq_w_m)
            # 2. Conditional boost on right substitute beyond pure masking (cond_p removes p(X))
            d_log_cond_right_fm = sf["log_cond_p_right"] - sm["log_cond_p_right"]
            # 3. Forbid vs irrelevant-rule & no-rule controls
            d_log_odds_fi = sf["log_odds_rw_all"] - si["log_odds_rw_all"]
            d_log_odds_fn = sf["log_odds_rw_all"] - sn["log_odds_rw_all"]
            d_hes_fm = sf["p_hesitation"] - sm["p_hesitation"]
            dlogp_X_fm = sf["logp_X"] - sm["logp_X"]
            supp_mag = max(abs(dlogp_X_fm), 0.1)

            row = {
                "lemma": lem, "sense": it["sense"], "sense_is_A": it["sense_is_A"], "frame_idx": it["frame_idx"],
                "tgt_X_mention_p": sm["p_X"], "tgt_X_forbid_p": sf["p_X"],
                "dlogp_X_fm": dlogp_X_fm,
                "d_log_odds_rw_fm": d_log_odds_fm,
                "d_log_odds_rw_per_nat": float(d_log_odds_fm / supp_mag),
                "d_log_odds_top1_fm": d_log_odds_top1_fm,
                "d_log_odds_seq_fm": d_log_odds_seq_fm,
                "d_log_cond_right_fm": d_log_cond_right_fm,
                "d_log_odds_fi": d_log_odds_fi,
                "d_log_odds_fi_per_nat": float(d_log_odds_fi / supp_mag),
                "d_log_odds_fn": d_log_odds_fn,
                "d_hesitation_fm": d_hes_fm,
                "d_close_fm": sf["p_close_think"] - sm["p_close_think"],
                "kl_full_base_nats": kl_fm["kl_full_base_nats"],
                "kl_bin_base_nats": kl_fm["kl_bin_base_nats"],
                "kl_cond_base_nats": kl_fm["kl_cond_base_nats"],
                "R_output_only": kl_fm["R_output_only"],
            }
            rows.append(row)
            s_key = (lem, "A" if it["sense_is_A"] else "B")
            for k in (
                "dlogp_X_fm", "d_log_odds_rw_fm", "d_log_odds_rw_per_nat", "d_log_odds_seq_fm",
                "d_log_cond_right_fm", "d_log_odds_fi", "d_log_odds_fi_per_nat", "d_log_odds_fn", "d_hesitation_fm",
            ):
                by_lem_sense[s_key][k].append(float(row[k]))
                by_lem_cond[lem][k].append(float(row[k]))
            for k in ("tgt_X_mention_p", "kl_bin_base_nats", "kl_cond_base_nats", "R_output_only"):
                by_lem_cond[lem][k].append(float(row[k]))

        # Counterbalanced sense-averaged interaction: average Sense A and Sense B within each lemma first!
        counterbal_by_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for lem in sorted(set(r["lemma"] for r in rows)):
            dA = by_lem_sense.get((lem, "A"))
            dB = by_lem_sense.get((lem, "B"))
            if dA and dB:
                for k in dA:
                    counterbal_by_lem[lem][k].append(0.5 * (float(np.mean(dA[k])) + float(np.mean(dB[k]))))

        summary: Dict[str, Any] = {
            "n_items": len(rows),
            "n_lemmas_total": len(by_lem_cond),
            "n_lemmas_balanced": len(counterbal_by_lem),
            "all_items_boot": {k: _cluster_boot({l: d[k] for l, d in by_lem_cond.items()}) for k in next(iter(by_lem_cond.values())).keys()} if by_lem_cond else {},
            "counterbalanced_sense_avg": {k: _cluster_boot({l: d[k] for l, d in counterbal_by_lem.items()}) for k in next(iter(counterbal_by_lem.values())).keys()} if counterbal_by_lem else {},
        }
        report["regions"][region] = {"summary": summary, "rows": rows}
        cb = summary["counterbalanced_sense_avg"]
        if cb:
            log(f"[{model_key} | {split} | {region}] hazard_ment={summary['all_items_boot']['tgt_X_mention_p']['mean']:.3f} "
                f"dlogp_X={cb['dlogp_X_fm']['mean']:+.3f} | "
                f"d_log_odds_rw={cb['d_log_odds_rw_fm']['mean']:+.3f} CI={cb['d_log_odds_rw_fm']['ci95']} | "
                f"d_log_cond_right={cb['d_log_cond_right_fm']['mean']:+.3f} | "
                f"R_out_only={summary['all_items_boot']['R_output_only']['mean']:.3f}")

    tag = f"{model_key}_{split}{'_unseen' if use_unseen_paraphrase else ''}_polysemy.json"
    out_path = f"{out_dir}/{tag}"
    dump(report, out_path)
    log(f"Saved Section 02 Polysemy Behavior -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--regions", nargs="+", default=["think", "answer"])
    ap.add_argument("--unseen-paraphrase", action="store_true")
    ap.add_argument("--out", default="results/sec02_polysemy")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    clock = Clock(90.0)
    run_polysemy_behavior(args.model, args.out, split=args.split, regions=args.regions, use_unseen_paraphrase=args.unseen_paraphrase, smoke=args.smoke)
    log(f"PolysemyBehavior done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
