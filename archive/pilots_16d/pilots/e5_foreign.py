"""E5 self vs foreign vs human traces, skip-tested by Qwen3-1.7B.

build   : merge Qwen3-1.7B self traces, DeepSeek-R1-Distill-Qwen-1.5B traces (foreign model) and reference
          solutions (human) for problems all three got right; re-prompt every trace in Qwen3's chat format.
analyze : skip failure and off-route energy by source at matched k, plus logistic with token count.
"""
import random
import re
import sys

import numpy as np

from common import (SEED, dump, extract_answer, jl_read, jl_write, same, split_sentences, step_type)


def build(self_dir, foreign_dir, out, min_sent=5):
    self_raw = jl_read(f"{self_dir}/raw_traces.jsonl")
    for_raw = jl_read(f"{foreign_dir}/raw_traces.jsonl")
    by_self = {t["id"]: t for t in self_raw if t["correct"] and t["finished"] and t["thinking"]}
    by_for = {t["id"]: t for t in for_raw if t["correct"] and t["finished"] and t["thinking"]}
    ids = sorted(by_self)
    random.Random(SEED).shuffle(ids)
    route = set(ids[: int(0.35 * len(ids))])
    traces = []
    for pid in ids:
        s = by_self[pid]
        sents = split_sentences(s["thinking"])
        if pid in route:
            if 8 <= len(sents) <= 160:
                traces.append({**s, "sents": sents, "types": [step_type(x) for x in sents], "role": "route",
                               "source": "self"})
            continue
        if pid not in by_for:
            continue
        hum = re.sub(r"<<[^>]*>>", "", s["solution"])  # GSM8K calculator annotations
        cands = {"self": s["thinking"], "foreign": by_for[pid]["thinking"], "human": hum}
        ok = {}
        for src, txt in cands.items():
            ss = split_sentences(txt, min_chars=6)
            if min_sent <= len(ss) <= 160:
                ok[src] = ss
        if len(ok) < 3:
            continue
        for src, ss in ok.items():
            traces.append({**s, "sents": ss, "types": [step_type(x) for x in ss], "role": "eval", "source": src,
                           "pred": s["answer"] if src == "human" else s["pred"], "src": src})
    jl_write(traces, out)
    print({src: sum(t.get("source") == src and t["role"] == "eval" for t in traces) for src in ["self", "foreign", "human"]},
          "route", sum(t["role"] == "route" for t in traces))


def analyze(d, feat_file="features.jsonl", out_file="report.json"):
    from analyze_skip import labelled
    from common import cv_auroc
    rows, y = labelled(jl_read(f"{d}/{feat_file}"))
    srcs = np.array([r["trace_source"] for r in rows])
    ks = np.array([r["k"] for r in rows])
    out = {"by_source": {}}
    for s in ["self", "foreign", "human"]:
        m = srcs == s
        if m.any():
            out["by_source"][s] = {"n": int(m.sum()), "fail_rate": float(y[m].mean()),
                                   "off_route": float(np.mean([r["off_route"] for r, mm in zip(rows, m) if mm])),
                                   "phi": float(np.mean([r["phi"] for r, mm in zip(rows, m) if mm])),
                                   "curvature": float(np.mean([r["curvature"] for r, mm in zip(rows, m) if mm])),
                                   "n_tokens": float(np.mean([r["n_tokens"] for r, mm in zip(rows, m) if mm])),
                                   "fail_by_k": {int(k): float(y[m & (ks == k)].mean()) for k in sorted(set(ks)) if (m & (ks == k)).any()}}
    from sklearn.linear_model import LogisticRegression
    X = np.column_stack([(srcs == "foreign"), (srcs == "human"), ks, [r["n_tokens"] for r in rows]]).astype(float)
    X[:, 2:] = (X[:, 2:] - X[:, 2:].mean(0)) / (X[:, 2:].std(0) + 1e-9)
    if 5 <= y.sum() <= len(y) - 5:
        c = LogisticRegression().fit(X, y).coef_[0]
        out["logit_coef"] = {"foreign": float(c[0]), "human": float(c[1]), "k": float(c[2]), "n_tokens": float(c[3])}
        off = np.array([r["off_route"] for r in rows])
        X2 = np.column_stack([X, (off - off.mean()) / (off.std() + 1e-9)])
        c2 = LogisticRegression().fit(X2, y).coef_[0]
        out["logit_coef_with_offroute"] = {"foreign": float(c2[0]), "human": float(c2[1]), "off_route": float(c2[4])}
    out["off_route_self_vs_foreign_auroc"] = cv_auroc(
        np.array([r["off_route"] for r in rows if r["trace_source"] in ("self", "foreign")]),
        np.array([r["trace_source"] == "foreign" for r in rows if r["trace_source"] in ("self", "foreign")]))
    dump(out, f"{d}/{out_file}")
    print(out)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        analyze(sys.argv[2], *(sys.argv[3:5]))
