"""Zero-GPU post-hoc checks on saved Section 3 Exp 1a and Exp 1b files.

Computes:
  1. kappa binned by baseline log-probability m quartiles (Q1..Q4) across models & regions.
  2. Probability-scale delta_p = P(forbid) - P(mention) = exp(m + pi + kappa) - exp(m + pi)
     alongside log-odds kappa, item-level medians vs means, and event token_pos OLS.
  3. Inspects completed Exp 1b reports and Wave 1 cal_loss / ctrl_only final metrics.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def run_exp1a_cpu_audit(exp1a_dir: str = "results/exp1a_rebuild"):
    models = ["qwen3-8b", "qwen3-32b", "r1-qwen-32b", "qwq-32b", "qwen2.5-32b-inst", "llama3.1-8b"]
    summary: Dict[str, Any] = {}
    for mk in models:
        pat = re.compile(rf"^{re.escape(mk)}(?:_[a-zA-Z0-9]+)?_kpm_events_s\d+of\d+\.jsonl$")
        files = sorted(f for f in glob.glob(f"{exp1a_dir}/{mk}*_kpm_events_s*.jsonl") if pat.match(os.path.basename(f)))
        if not files:
            continue
        recs = []
        seen = set()
        for fp in files:
            for line in open(fp):
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["region"], r.get("trace_src", "T_q3_think"), r["uid"], r["trace_kind"], r["rank"])
                if key not in seen:
                    seen.add(key)
                    recs.append(r)

        m_res: Dict[str, Any] = {}
        for region in sorted(set(r["region"] for r in recs)):
            sub = [r for r in recs if r.get("trace_src", "T_q3_think") == "T_q3_think" and r["trace_kind"] == "edited" and r["domain"] == "suppress" and r["region"] == region]
            if len(sub) < 20:
                continue
            ms = np.array([r["m"] for r in sub], float)
            pis = np.array([r["pi"] for r in sub], float)
            ks = np.array([r["kappa"] for r in sub], float)
            pos = np.array([max(0.0, float(r.get("token_pos", 0))) for r in sub], float)
            pm = np.exp(np.clip(ms + pis, -30, 0))
            pf = np.exp(np.clip(ms + pis + ks, -30, 0))
            dp = pf - pm

            qs = np.quantile(ms, [0.0, 0.25, 0.5, 0.75, 1.0])
            bins = {}
            for qi in range(4):
                mask = (ms >= qs[qi]) & (ms <= qs[qi + 1] if qi == 3 else ms < qs[qi + 1])
                bins[f"Q{qi+1}"] = {
                    "n": int(mask.sum()),
                    "mean_m": float(ms[mask].mean()) if mask.any() else float("nan"),
                    "mean_kappa": float(ks[mask].mean()) if mask.any() else float("nan"),
                    "median_kappa": float(np.median(ks[mask])) if mask.any() else float("nan"),
                    "mean_delta_p": float(dp[mask].mean()) if mask.any() else float("nan"),
                    "rel_prob_ratio": float(np.mean(np.exp(np.clip(ks[mask], -30, 5)))) if mask.any() else float("nan"),
                }
            # Item-level aggregation
            by_p: Dict[str, List[float]] = {}
            for r in sub:
                by_p.setdefault(r["prob_id"], []).append(float(r["kappa"]))
            it_means = [float(np.mean(v)) for v in by_p.values()]
            m_res[region] = {
                "n_events": len(sub), "n_items": len(by_p),
                "mean_kappa": float(np.mean(it_means)),
                "median_item_kappa": float(np.median(it_means)),
                "mean_delta_p": float(np.mean(dp)),
                "mean_token_pos": float(np.mean(pos)),
                "kappa_binned_by_m": bins,
            }
        summary[mk] = m_res
        print(f"=== {mk} ===")
        for reg, d in m_res.items():
            q_str = " | ".join(f"{q}:m={v['mean_m']:+.2f},k={v['mean_kappa']:+.2f}(med={v['median_kappa']:+.2f}),dp={v['mean_delta_p']:+.4f}" for q, v in d["kappa_binned_by_m"].items())
            print(f"  [{reg}] mean_k={d['mean_kappa']:+.3f} med_item_k={d['median_item_kappa']:+.3f} mean_dp={d['mean_delta_p']:+.4f} pos={d['mean_token_pos']:.1f} || {q_str}")

    os.makedirs(exp1a_dir, exist_ok=True)
    with open(f"{exp1a_dir}/exp1a_cpu_audit.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"Saved -> {exp1a_dir}/exp1a_cpu_audit.json")


if __name__ == "__main__":
    run_exp1a_cpu_audit()
