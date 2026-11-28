# Re-analyze saved states/spans from E1b, E3b, E4b, E6b, E7b, E10b with fixed RMS-scaled Route,
# magnitude-preserving off_route_energy, trace-grouped within-k CV, and length-controlled E10.
# Zero LLM forward passes; writes only to $OUT (results/AUDIT_SAVED).
set -e
$PY - <<'EOF'
import json, os, pickle
import numpy as np
import common, analyze_skip, e1_atlas, e6_collapse, e10_spectral

OUT = os.environ["OUT"]
os.makedirs(OUT, exist_ok=True)

def refit_and_rescore(src_dir, out_dir, span_file="spans_forced.jsonl", old_feat_file="features_forced.jsonl"):
    os.makedirs(out_dir, exist_ok=True)
    traces = common.jl_read(f"{src_dir}/traces.jsonl")
    spans = common.jl_read(f"{src_dir}/{span_file}")
    meta = json.load(open(f"{src_dir}/feat_meta.json"))
    lay = meta["mid"]
    _, by = e1_atlas.load(src_dir)
    st = by[lay]
    # Keep token/surprisal/DTR columns from existing features file when present.
    old_map = {}
    old_path = f"{src_dir}/{old_feat_file}"
    if os.path.exists(old_path):
        for r in common.jl_read(old_path):
            old_map[(r["trace"], r["i"], r["k"])] = r
    route_tis = [ti for ti in st if traces[ti].get("role") == "route"]
    route = common.fit_route([st[ti] for ti in route_tis])
    pickle.dump(route, open(f"{out_dir}/route_L{lay}.pkl", "wb"))
    rows = []
    for s in spans:
        ti = s["trace"]
        if ti not in st:
            continue
        f = common.span_features(st[ti], s, route, len(traces[ti]["sents"]))
        old = old_map.get((ti, s["i"], s["k"]), {})
        for col in ("n_tokens", "surprisal", "surprisal_per_tok", "dtr"):
            if col in old:
                f[col] = old[col]
        rows.append({**s, **f, "src": traces[ti].get("src"), "trace_source": traces[ti].get("source", "self")})
    common.jl_write(rows, f"{out_dir}/features_forced.jsonl")
    return rows, route

print("=== 1. E3b FORCED SKIPS (RMS-scaled Route + off_route_energy + trace-grouped within-k CV) ===")
rows_e3, _ = refit_and_rescore("results/E3b", f"{OUT}/E3b")
rep_e3 = analyze_skip.report(rows_e3)
common.dump(rep_e3, f"{OUT}/e3b_report_audit.json")
print("  verdict:", rep_e3["verdict"])
print("  auroc_single:", {k: round(v, 3) for k, v in rep_e3["auroc_single"].items()})
print("  auroc_within_k:", {k: round(v, 3) for k, v in rep_e3["auroc_within_k"].items()})
print("  auroc_with_len:", {k: round(v, 3) for k, v in rep_e3["auroc_with_len"].items()})

print("\n=== 2. E4b FAMILIARITY MEDIATION (RMS-scaled Route + off_route_energy) ===")
rows_e4, _ = refit_and_rescore("results/E4b", f"{OUT}/E4b")
from sklearn.linear_model import LogisticRegression
rows_l, y_l = analyze_skip.labelled(rows_e4)
e4_out = {}
for pair in [("arith10", "arith7"), ("gsm", "gsm_renamed")]:
    sel = [i for i, x in enumerate(rows_l) if x["src"] in pair]
    yy = y_l[sel]
    cond = np.array([rows_l[i]["src"] == pair[1] for i in sel], float)
    k = np.array([rows_l[i]["k"] for i in sel], float)
    e4_out[pair[1]] = {}
    for feat in ["off_route", "off_route_energy", "off_route_sum", "phi", "phi_mean", "curvature"]:
        v = np.array([rows_l[i][feat] for i in sel], float)
        vz = (v - v.mean()) / (v.std() + 1e-9)
        c1 = LogisticRegression().fit(np.column_stack([cond, k]), yy).coef_[0][0]
        c2 = LogisticRegression().fit(np.column_stack([cond, k, vz]), yy).coef_[0]
        e4_out[pair[1]][feat] = {"cond": float(c1), "cond_with_feat": float(c2[0]), "feat_coef": float(c2[2])}
    print(f"  {pair[1]}:", {fk: {kk: round(vv, 3) for kk, vv in fv.items()} for fk, fv in e4_out[pair[1]].items()})
common.dump(e4_out, f"{OUT}/e4b_mediation_audit.json")

print("\n=== 3. E6b THRESHOLD COLLAPSE (Qwen-only + all, RMS-scaled Route) ===")
for m in ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "llama3.1-8b"]:
    refit_and_rescore(f"results/E6b/{m}", f"{OUT}/E6b/{m}")
os.system(f"FEAT=features_forced.jsonl $PY e6_collapse.py {OUT}/e6b_collapse_audit.json "
          f"{OUT}/E6b/qwen3-0.6b {OUT}/E6b/qwen3-1.7b {OUT}/E6b/qwen3-4b {OUT}/E6b/qwen3-8b {OUT}/E6b/llama3.1-8b")
e6r = json.load(open(f"{OUT}/e6b_collapse_audit.json"))
print("  gate3 (all):", e6r.get("gate3"))
print("  gate3_qwen:", e6r.get("gate3_qwen"))
print("  spread_qwen:", {f: round(v["spread_over_pooled_sd"], 3) for f, v in e6r.get("spread_qwen", {}).items()})

print("\n=== 4. E10b SPECTRAL ERROR DETECTOR (length-controlled) ===")
e10_out = {}
for m in ["qwen3-0.6b", "qwen3-4b"]:
    src = f"results/E10b/{m}"
    dst = f"{OUT}/E10b/{m}"
    refit_and_rescore(src, dst, span_file="spans_forced.jsonl", old_feat_file="features.jsonl")
    # Symlink states/traces/meta so e10_spectral.one can read them alongside our new route + features
    for dst_fn, target in [("features.jsonl", f"{dst}/features_forced.jsonl"),
                           ("traces.jsonl", f"{src}/traces.jsonl"),
                           ("states.npz", f"{src}/states.npz"),
                           ("feat_meta.json", f"{src}/feat_meta.json")]:
        link = f"{dst}/{dst_fn}"
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(os.path.abspath(target), link)
    e10_out[m] = e10_spectral.one(dst)
    print(f"  {m} skips auroc_tail={e10_out[m].get('auroc_tail'):.3f} auroc_k={e10_out[m].get('auroc_k'):.3f}")
    print(f"  {m} natural:", e10_out[m]["natural"])
common.dump(e10_out, f"{OUT}/e10b_spectral_audit.json")

print("\n=== 5. E1b ATLAS (within-trace state PR + GSM8K<->MATH transfer) ===")
e1_path = f"{OUT}/e1b_atlas_audit.json"
e1_out = json.load(open(e1_path)) if os.path.exists(e1_path) else {}
for m in ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b"]:
    if m in e1_out and len(e1_out[m]) == 3:
        print(f"  {m}: cached")
        continue
    d = f"results/E1b/{m}"
    traces, by = e1_atlas.load(d)
    e1_out[m] = {}
    for l in sorted(by):
        r = e1_atlas.atlas(traces, by[l])
        r["gate1"] = e1_atlas.gate1(r)
        e1_out[m][f"L{l}"] = r
        print(f"  {m} L{l}: PR upd={r['pr_updates']:.1f} state={r['pr_states']:.1f} state_within={r['pr_states_within_trace']:.1f} "
              f"transfer={r['transfer']['ratio']:.3f} cross={r.get('cross_dataset_transfer')}", flush=True)
    common.dump(e1_out, e1_path)
EOF
