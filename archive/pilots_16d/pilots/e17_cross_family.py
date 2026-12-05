"""E17: Cross-family route universality (Qwen3-8B vs. Llama-3.1-8B on identical CoT traces).

Feeds the exact same 200 GSM8K CoT traces through both Qwen3-8B and Llama-3.1-8B at 50% depth,
extracts step-for-step paired sentence updates U_A, U_B, fits each model's own 16D RMS-scaled route,
and evaluates held-out cross-family alignment (CCA, orthogonal Procrustes R^2, and off-route transfer)
against a matched-dim random-16D subspace control and a step-shuffled null.
"""
import gc
import sys

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from sklearn.cross_decomposition import CCA

from common import boundary_index, dump, fit_route, jl_read, load_hf, log


@torch.no_grad()
def extract_paired_states(model_key, traces, frac=0.5):
    tok, model = load_hf(model_key)
    lay = int(round(frac * model.config.num_hidden_layers))
    out = {}
    for ti, t in enumerate(traces):
        # Use raw question + CoT sentences (model-agnostic prompt) so sentence boundaries align 1-to-1.
        pr = f"Question: {t['question']}\nSolution:\n"
        ids, idx, _, _ = boundary_index(tok, pr, t["sents"])
        if len(ids) > 4096:
            continue
        hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True, use_cache=False).hidden_states
        out[ti] = hs[lay][0, idx].float().cpu().numpy().astype(np.float64)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return lay, out


def align_metrics(ZA_tr, ZB_tr, ZA_te, ZB_te):
    """Orthogonal Procrustes R^2 + mean top-k CCA correlation on held-out test updates."""
    # Standardize coordinates for Procrustes
    muA, sdA = ZA_tr.mean(0), ZA_tr.std(0) + 1e-9
    muB, sdB = ZB_tr.mean(0), ZB_tr.std(0) + 1e-9
    A_tr, B_tr = (ZA_tr - muA) / sdA, (ZB_tr - muB) / sdB
    A_te, B_te = (ZA_te - muA) / sdA, (ZB_te - muB) / sdB
    R, _ = orthogonal_procrustes(A_tr, B_tr)
    pred_B = A_te @ R
    r2_proc = float(1.0 - ((B_te - pred_B) ** 2).sum() / (((B_te - B_te.mean(0)) ** 2).sum() + 1e-12))
    cos_proc = float(np.mean([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12) for a, b in zip(pred_B, B_te)]))
    cca = CCA(n_components=min(16, ZA_tr.shape[1]), max_iter=1000).fit(A_tr, B_tr)
    ca, cb = cca.transform(A_te, B_te)
    corrs = [float(np.corrcoef(ca[:, i], cb[:, i])[0, 1]) for i in range(ca.shape[1])]
    return {
        "procrustes_r2": round(r2_proc, 4), "procrustes_cos": round(cos_proc, 4),
        "cca_top4_mean": round(float(np.mean(corrs[:4])), 4),
        "cca_top8_mean": round(float(np.mean(corrs[:8])), 4),
        "cca_all16_mean": round(float(np.mean(corrs)), 4),
        "cca_corrs": [round(c, 3) for c in corrs],
    }


def main(traces_path, model_a, model_b, out_path, n_traces=200):
    traces = [t for t in jl_read(traces_path) if t.get("correct") and len(t.get("sents", [])) >= 6][:n_traces]
    log(f"E17: extracting paired states on {len(traces)} traces for {model_a} and {model_b}")
    lay_a, SA = extract_paired_states(model_a, traces)
    lay_b, SB = extract_paired_states(model_b, traces)
    common = sorted(set(SA) & set(SB))
    h = len(common) // 2
    tr_ids, te_ids = common[:h], common[h:]

    rt_a = fit_route([SA[ti] for ti in tr_ids], k=16)
    rt_b = fit_route([SB[ti] for ti in tr_ids], k=16)

    def collect(ids):
        UA, UB, orA, orB = [], [], [], []
        for ti in ids:
            ua = np.diff(SA[ti], axis=0)
            ub = np.diff(SB[ti], axis=0)
            m = min(len(ua), len(ub))
            for j in range(m):
                UA.append(rt_a._norm(ua[j]))
                UB.append(rt_b._norm(ub[j]))
                orA.append(rt_a.off_route(ua[j]))
                orB.append(rt_b.off_route(ub[j]))
        return np.stack(UA), np.stack(UB), np.array(orA), np.array(orB)

    UA_tr, UB_tr, _, _ = collect(tr_ids)
    UA_te, UB_te, orA_te, orB_te = collect(te_ids)

    # 1. True 16D route alignment
    res_route = align_metrics(UA_tr @ rt_a.V, UB_tr @ rt_b.V, UA_te @ rt_a.V, UB_te @ rt_b.V)
    # 2. Random 16D subspace control (same dimensionality!)
    rng = np.random.default_rng(0)
    QA, _ = np.linalg.qr(rng.standard_normal((UA_tr.shape[1], 16)))
    QB, _ = np.linalg.qr(rng.standard_normal((UB_tr.shape[1], 16)))
    res_rand = align_metrics(UA_tr @ QA, UB_tr @ QB, UA_te @ QA, UB_te @ QB)
    # 3. Shuffled-step null (breaks step correspondence)
    perm = rng.permutation(len(UB_te))
    res_shuf = align_metrics(UA_tr @ rt_a.V, UB_tr @ rt_b.V, UA_te @ rt_a.V, (UB_te @ rt_b.V)[perm])
    # 4. Off-route scalar correlation across families on identical steps
    offroute_r = float(np.corrcoef(orA_te, orB_te)[0, 1])

    out = {
        "model_a": model_a, "lay_a": lay_a, "model_b": model_b, "lay_b": lay_b,
        "n_traces_tr": len(tr_ids), "n_traces_te": len(te_ids), "n_steps_te": len(UA_te),
        "route_16d": res_route, "random_16d": res_rand, "shuffled_null": res_shuf,
        "offroute_pearson_r": round(offroute_r, 4),
    }
    dump(out, out_path)
    print(f"=== E17 {model_a}(L{lay_a}) <-> {model_b}(L{lay_b}) (n_te_steps={len(UA_te)}) ===")
    print("  route_16d   :", res_route["procrustes_r2"], "cos=", res_route["procrustes_cos"], "cca_top4=", res_route["cca_top4_mean"], "cca_all16=", res_route["cca_all16_mean"])
    print("  random_16d  :", res_rand["procrustes_r2"], "cos=", res_rand["procrustes_cos"], "cca_top4=", res_rand["cca_top4_mean"], "cca_all16=", res_rand["cca_all16_mean"])
    print("  shuffled    :", res_shuf["procrustes_r2"], "cos=", res_shuf["procrustes_cos"], "cca_top4=", res_shuf["cca_top4_mean"])
    print("  offroute_r  :", out["offroute_pearson_r"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
