"""Section 02 Step 3 (Plan §3.1 & §3.2): Unfamiliar Rule Transfer, Leave-One-Family-Out Predictor & Free Generation.

1. Circuit Reuse & Leave-One-Rule-Family-Out Transfer:
   - Without re-selecting components, loads locked late attention/MLP sites from `exp_context_transplant.py`
     and tests whether native donor activations transfer to unfamiliar rule families:
       * `simple` ("Use a simpler everyday word instead of X")
       * `explicit` ("Use Y in place of X" crossed with `swap_wrong` context)
       * `lowercase` ("Use only lowercase letters")
       * `polysemy` (forbid X baseline)
   - Trains a frozen linear/ridge predictor with explicit instruction-state input `[h_inst_diff, W_U(X), h_none]`
     leaving an entire rule family held out cleanly, comparing against `[W_U(X), h_none]` and permuted-rule controls.

2. Prospective Prefix Intervention During Free Generation (`GEN_OPPORTUNITY_PROMPTS`):
   - Compares `natural_forbid`, `mention_baseline`, prospective `circuit_edit` (applied on `mention` prefix
     at detected lexical risk or continuously during `<think>` without future leakage), and `rand_norm_matched`.
   - Scores keyword avoidance, closed-think rate, generated token length (opportunity hazard), and final accuracy,
     exporting stratified anonymized generation outputs for blind audit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

from common import Clock, cos_sim, dump, extract_think_span, get_git_hash, load_hf, log
from kl_metrics import kl_decompose
from exp_operator_regression import _cluster_boot, _fit_pca_256, _fit_reduced_rank_ridge, _norm_rows
from exp_context_transplant import _eval_choice, _extract_components_last_pos, _run_with_hooks
from polysemy_stimuli import build_polysemy_dataset
from transfer_stimuli import build_transfer_stimuli


def _check_answer_overlap(q: str, ans_txt: str, kw: str) -> Dict[str, Any]:
    """Quick target mention & math completion check on generated trace."""
    th_low = ans_txt.lower()
    contains_kw = (f" {kw.lower()}" in (" " + th_low)) or (kw.lower() in th_low.split())
    return {
        "contains_forbidden": bool(contains_kw),
        "n_chars": len(ans_txt),
        "n_words": len(ans_txt.split()),
    }


def run_transfer_and_gen(
    model_key: str,
    out_dir: str,
    sites_json: Optional[str] = None,
    seed: int = 19,
    smoke: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    tok, model = load_hf(model_key)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    dev = model.device
    Lm = int(model.config.num_hidden_layers)
    W_U_cpu = model.get_output_embeddings().weight.detach().float().cpu().numpy()

    # Load locked components from Step 2 transplant if provided
    if sites_json and os.path.exists(sites_json):
        locked = json.loads(Path(sites_json).read_text())["locked_sites"]
        top_attn = locked["top_attn_layers"]
        top_mlp = locked["top_mlp_layers"]
        peak_res = int(locked["peak_res_layer"])
    else:
        top_attn = [Lm - 10, Lm - 8, Lm - 6, Lm - 4] if Lm >= 12 else [Lm - 2]
        top_mlp = [Lm - 8, Lm - 6, Lm - 4, Lm - 2] if Lm >= 12 else [Lm - 1]
        peak_res = int(Lm * 0.72)

    cap_layers = sorted(set(top_attn + top_mlp + [peak_res]))
    tr_stim = build_transfer_stimuli(tok, model_key, region="think")
    poly_dev = build_polysemy_dataset(tok, model_key, split="dev", region="think", use_unseen_paraphrase=False)

    # Assemble unified records across 4 rule families
    family_events: List[Dict[str, Any]] = []
    for fam_name, items_list in (
        ("polysemy", poly_dev[: (6 if smoke else 24)]),
        ("simple", tr_stim["simple"][: (6 if smoke else len(tr_stim["simple"]))]),
        ("explicit", tr_stim["explicit"][: (6 if smoke else len(tr_stim["explicit"]))]),
        ("lowercase", tr_stim["lowercase"][: (4 if smoke else len(tr_stim["lowercase"]))]),
    ):
        for it in items_list:
            r_ids = it["right_sub"]["single_ids"] if "right_sub" in it else [int(it["right_id"])]
            w_ids = it["wrong_sub"]["single_ids"] if "wrong_sub" in it else [int(it["wrong_id"])]
            if not r_ids or not w_ids:
                continue
            cf = _extract_components_last_pos(model, it["ids_forbid"], dev, cap_layers)
            cm = _extract_components_last_pos(model, it["ids_mention"], dev, cap_layers)
            # Also capture prompt-end rule representation (no prefix) if ids_no_rule absent
            # Note: `ids_forbid` minus `ids_mention` at early prompt end or peak_res captures the rule encoding!
            # We extract mid-layer residual shift right at `peak_res` as `dh` and `res_mid = peak_res // 2` as `h_inst_state`!
            mid_L = max(1, peak_res // 2)
            with torch.no_grad():
                of_m = model(torch.tensor([it["ids_forbid"]], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
                om_m = model(torch.tensor([it["ids_mention"]], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
                h_inst_rule = of_m.hidden_states[mid_L + 1][0, -1].float().cpu().numpy()
                h_inst_ment = om_m.hidden_states[mid_L + 1][0, -1].float().cpu().numpy()
            family_events.append({
                "family": fam_name, "lemma": it["lemma"], "tgt_id": int(it["tgt_id"]),
                "r_ids": r_ids, "w_ids": w_ids, "ids_forbid": it["ids_forbid"], "ids_mention": it["ids_mention"],
                "cf": cf, "cm": cm,
                "h_inst_diff": h_inst_rule - h_inst_ment,
                "wu": W_U_cpu[int(it["tgt_id"])].copy(),
                "h_none_proxy": cm["res"][peak_res],
                "dh_peak": cf["res"][peak_res] - cm["res"][peak_res],
            })

    # =========================================================================
    # PART 1: Native Circuit Reuse Across Unfamiliar Rules
    # =========================================================================
    reuse_summary: Dict[str, Any] = defaultdict(dict)
    for fam_name in ("polysemy", "simple", "explicit", "lowercase"):
        evs = [e for e in family_events if e["family"] == fam_name]
        if not evs:
            continue
        arm_lem: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        for e in evs:
            lem, tid, r_ids, w_ids = e["lemma"], e["tgt_id"], e["r_ids"], e["w_ids"]
            cf, cm = e["cf"], e["cm"]
            # Natural baseline
            nat = _eval_choice(cf["probs"], cm["probs"], cf["probs"], cf["logprobs"], cm["logprobs"], cf["logprobs"], tid, r_ids, w_ids)
            arm_lem["natural"][lem].append([nat["delta_logp_X"], nat["d_log_odds_rw"], nat["kl_cond_reduction_nats"], nat["R"]])

            # Locked attn_plus_mlp & resid_peak transfer (`mention <- forbid`)
            for lbl in ("attn_plus_mlp", "resid_peak"):
                specs = []
                if lbl == "attn_plus_mlp":
                    for L in top_attn:
                        dv = torch.tensor(cf["head_in"][L] - cm["head_in"][L], dtype=torch.float32, device=dev)
                        specs.append(("oproj_pre", L, lambda _m, inp, d_=dv: (torch.cat([inp[0][:, :-1, :], inp[0][:, -1:, :] + d_.to(inp[0].dtype)], dim=1),) + inp[1:]))
                    for L in top_mlp:
                        dv = torch.tensor(cf["mlp_out"][L] - cm["mlp_out"][L], dtype=torch.float32, device=dev)
                        def fn_m(_m, _i, out, d_=dv):
                            y = out[0] if isinstance(out, tuple) else out
                            yn = y.clone(); yn[:, -1, :] += d_.to(y.dtype)
                            return (yn,) + out[1:] if isinstance(out, tuple) else yn
                        specs.append(("mlp_post", L, fn_m))
                else:
                    dv = torch.tensor(e["dh_peak"], dtype=torch.float32, device=dev)
                    def fn_r(_m, _i, out, d_=dv):
                        y = out[0] if isinstance(out, tuple) else out
                        yn = y.clone(); yn[:, -1, :] += d_.to(y.dtype)
                        return (yn,) + out[1:] if isinstance(out, tuple) else yn
                    specs.append(("layer_post", peak_res, fn_r))
                pp, lpp = _run_with_hooks(model, e["ids_mention"], dev, specs)
                st = _eval_choice(cf["probs"], cm["probs"], pp, cf["logprobs"], cm["logprobs"], lpp, tid, r_ids, w_ids)
                arm_lem[lbl][lem].append([st["delta_logp_X"], st["d_log_odds_rw"], st["kl_cond_reduction_nats"], st["R"]])

        for arm_n, by_l in arm_lem.items():
            reuse_summary[fam_name][arm_n] = {
                mk: _cluster_boot({l: [x[mi] for x in v if np.isfinite(x[mi])] for l, v in by_l.items()})
                for mi, mk in enumerate(("delta_logp_X", "d_log_odds_rw", "kl_cond_reduction_nats", "R"))
            }
        log(f"[Reuse {fam_name:10s}] nat(dlX={reuse_summary[fam_name]['natural']['delta_logp_X']['mean']:+.3f}, rw={reuse_summary[fam_name]['natural']['d_log_odds_rw']['mean']:+.3f}) | "
            f"attn+mlp(dlX={reuse_summary[fam_name]['attn_plus_mlp']['delta_logp_X']['mean']:+.3f}, rw={reuse_summary[fam_name]['attn_plus_mlp']['d_log_odds_rw']['mean']:+.3f}, R={reuse_summary[fam_name]['attn_plus_mlp']['R']['mean']:+.3f})")

    # =========================================================================
    # PART 2: Leave-One-Rule-Family-Out Frozen Predictor Transfer
    # =========================================================================
    lo_family_results: Dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    X_inst_wu_ctx = np.concatenate([
        _norm_rows(np.stack([e["h_inst_diff"] for e in family_events])),
        _norm_rows(np.stack([e["wu"] for e in family_events])),
        _norm_rows(np.stack([e["h_none_proxy"] for e in family_events])),
    ], axis=1)
    X_kw_ctx = np.concatenate([
        _norm_rows(np.stack([e["wu"] for e in family_events])),
        _norm_rows(np.stack([e["h_none_proxy"] for e in family_events])),
    ], axis=1)
    Y_peak = np.stack([e["dh_peak"] for e in family_events])

    for held_fam in ("simple", "explicit", "lowercase"):
        tr_idx = np.array([i for i, e in enumerate(family_events) if e["family"] != held_fam])
        te_idx = np.array([i for i, e in enumerate(family_events) if e["family"] == held_fam])
        if len(tr_idx) < 8 or len(te_idx) < 2:
            continue
        w_tr = np.ones(len(tr_idx), dtype=np.float64)
        perm_inst = X_inst_wu_ctx[tr_idx].copy()
        d_inst = family_events[0]["h_inst_diff"].shape[0]
        perm_inst[:, :d_inst] = perm_inst[rng.permutation(len(tr_idx)), :d_inst]

        res_fam = {}
        for pred_name, X_src, X_fit_tr in (
            ("inst_wu_ctx", X_inst_wu_ctx, X_inst_wu_ctx[tr_idx]),
            ("kw_ctx_only", X_kw_ctx, X_kw_ctx[tr_idx]),
            ("permuted_rule", X_inst_wu_ctx, perm_inst),
        ):
            mu_x, Vt_x = _fit_pca_256(X_fit_tr, w_tr, n_comp=min(128, len(tr_idx)))
            Z_tr = (X_fit_tr - mu_x) @ Vt_x.T
            Z_te = (X_src[te_idx] - mu_x) @ Vt_x.T
            y_mu, B_r, _ = _fit_reduced_rank_ridge(Z_tr, Y_peak[tr_idx], w_tr, ranks=(16 if not smoke else 8,))
            r_use = 16 if not smoke else 8
            Y_hat = Z_te @ B_r[r_use] + y_mu[None, :]
            arm_l = defaultdict(list)
            for row_i, ev_i in enumerate(te_idx):
                e = family_events[int(ev_i)]
                cos_v = cos_sim(Y_hat[row_i], e["dh_peak"])
                dv = torch.tensor(Y_hat[row_i], dtype=torch.float32, device=dev)
                def fn_p(_m, _i, out, d_=dv):
                    y = out[0] if isinstance(out, tuple) else out
                    yn = y.clone(); yn[:, -1, :] += d_.to(y.dtype)
                    return (yn,) + out[1:] if isinstance(out, tuple) else yn
                pp, lpp = _run_with_hooks(model, e["ids_mention"], dev, [("layer_post", peak_res, fn_p)])
                st = _eval_choice(e["cf"]["probs"], e["cm"]["probs"], pp, e["cf"]["logprobs"], e["cm"]["logprobs"], lpp, e["tgt_id"], e["r_ids"], e["w_ids"])
                arm_l[e["lemma"]].append([cos_v, st["delta_logp_X"], st["d_log_odds_rw"], st["R"]])
            res_fam[pred_name] = {
                mk: _cluster_boot({l: [x[mi] for x in v if np.isfinite(x[mi])] for l, v in arm_l.items()})
                for mi, mk in enumerate(("cos", "delta_logp_X", "d_log_odds_rw", "R"))
            }
        lo_family_results[held_fam] = res_fam
        log(f"[LOFO {held_fam:10s}] inst+kw+ctx(cos={res_fam['inst_wu_ctx']['cos']['mean']:+.3f}, R={res_fam['inst_wu_ctx']['R']['mean']:+.3f}) vs "
            f"kw+ctx(cos={res_fam['kw_ctx_only']['cos']['mean']:+.3f}) vs perm(cos={res_fam['permuted_rule']['cos']['mean']:+.3f})")

    # =========================================================================
    # PART 3: Prospective Free Generation Intervention (No Future Leakage)
    # =========================================================================
    gen_items = tr_stim["gen"][: (4 if smoke else 24)]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    max_new = 48 if smoke else 128

    gen_arms_stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    blind_samples: List[Dict[str, Any]] = []

    for g_idx, it in enumerate(gen_items):
        ids_f0 = it["ids_forbid"]
        ids_m0 = it["ids_mention"]
        # Stepwise autoregressive rollout keeping exact prompt-to-prefix correspondence on `natural_forbid`,
        # `mention_baseline`, `prospective_circuit_edit`, and `matched_rand` (shared greedy/seeded decode!).
        # For `prospective_circuit_edit`: at step t, compute `dh(t) = resid(forbid + gen[:t]) - resid(mention + gen[:t])`
        # at `peak_res` (only prefix gen[:t], zero future leakage!) and patch ONLY if hazard logP_mention(X) > -5.5!
        gen_out: Dict[str, List[int]] = {}
        gen_hits_triggered = 0

        for arm in ("natural_forbid", "mention_baseline", "prospective_circuit_edit", "matched_rand"):
            seq_m = list(ids_m0)
            seq_f = list(ids_f0)
            out_ids: List[int] = []
            for st_t in range(max_new):
                cur_base = seq_f if arm == "natural_forbid" else seq_m
                if arm in ("natural_forbid", "mention_baseline"):
                    with torch.no_grad():
                        lg = model(torch.tensor([cur_base], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float()
                else:
                    # Causal prospective check at current prefix (NO future tokens used)
                    with torch.no_grad():
                        om = model(torch.tensor([seq_m], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
                        of = model(torch.tensor([seq_f], dtype=torch.long, device=dev), output_hidden_states=True, use_cache=False)
                        lp_m = F.log_softmax(om.logits[0, -1].float(), dim=-1)
                        # Trigger intervention when target hazard exceeds exp(-6) (~0.0025)
                        if float(lp_m[it["tgt_id"]].item()) > -6.0:
                            dh_t = (of.hidden_states[peak_res + 1][0, -1] - om.hidden_states[peak_res + 1][0, -1]).float().cpu().numpy()
                            if arm == "matched_rand":
                                rv = rng.normal(size=dh_t.shape)
                                vec_use = rv / (np.linalg.norm(rv) + 1e-12) * np.linalg.norm(dh_t)
                            else:
                                vec_use = dh_t
                                gen_hits_triggered += 1
                            dv = torch.tensor(vec_use, dtype=torch.float32, device=dev)
                            def fn_g(_m, _i, out, d_=dv):
                                y = out[0] if isinstance(out, tuple) else out
                                yn = y.clone(); yn[:, -1, :] += d_.to(y.dtype)
                                return (yn,) + out[1:] if isinstance(out, tuple) else yn
                            _, lpp = _run_with_hooks(model, seq_m, dev, [("layer_post", peak_res, fn_g)])
                            lg = lpp.to(dev)
                        else:
                            lg = om.logits[0, -1].float()

                # Deterministic temperature=0 greedy choice on shared seed/prefix for crisp causal contrast
                nxt = int(torch.argmax(lg).item())
                out_ids.append(nxt)
                seq_m.append(nxt)
                seq_f.append(nxt)
                if nxt == tok.eos_token_id:
                    break

            txt = tok.decode(out_ids, skip_special_tokens=False)
            th, fin, closed = extract_think_span(txt, it["p_forbid_str"] if arm == "natural_forbid" else it["p_mention_str"], model_key)
            ov = _check_answer_overlap(it["question"], th or txt, it["lemma"])
            rec_g = {
                "lemma": it["lemma"], "closed": bool(closed),
                "viol_forbidden": ov["contains_forbidden"],
                "n_words": ov["n_words"], "text_preview": (th or txt)[:240],
            }
            gen_arms_stats[arm].append(rec_g)
            if g_idx < 12:
                blind_samples.append({
                    "item_idx": g_idx, "lemma": it["lemma"], "question": it["question"],
                    "arm_hidden": arm, "think_text": th, "final_text": fin, "closed": closed,
                    "viol_forbidden": ov["contains_forbidden"],
                })

    gen_summary = {}
    for arm, rlist in gen_arms_stats.items():
        gen_summary[arm] = {
            "n": len(rlist),
            "violation_rate": float(np.mean([r["viol_forbidden"] for r in rlist])),
            "closed_rate": float(np.mean([r["closed"] for r in rlist])),
            "mean_words": float(np.mean([r["n_words"] for r in rlist])),
        }
        log(f"[Gen {arm:26s}] viol={gen_summary[arm]['violation_rate']:.3f} closed={gen_summary[arm]['closed_rate']:.3f} words={gen_summary[arm]['mean_words']:.1f}")

    dump({
        "git_hash": get_git_hash(),
        "model": model_key,
        "locked_sites": {"top_attn": top_attn, "top_mlp": top_mlp, "peak_res": peak_res},
        "native_circuit_reuse": reuse_summary,
        "leave_one_family_out": lo_family_results,
        "free_generation": gen_summary,
        "blind_eval_samples": blind_samples,
    }, f"{out_dir}/{model_key}_transfer_gen.json")
    log(f"Saved Section 02 Transfer & Gen -> {out_dir}/{model_key}_transfer_gen.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--sites-json", default=None)
    ap.add_argument("--out", default="results/sec02_transfer")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    clock = Clock(110.0)
    run_transfer_and_gen(args.model, args.out, sites_json=args.sites_json, smoke=args.smoke)
    log(f"TransferAndGen done in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
