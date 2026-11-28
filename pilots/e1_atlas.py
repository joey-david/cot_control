"""E1 route atlas: are sentence-step updates low-dimensional, step-type specific, and reused across problems?"""
import sys

import numpy as np

from common import STEP_TYPES, dump, jl_read, participation_ratio, twonn_id, log


def load(d):
    traces = jl_read(f"{d}/traces.jsonl")
    z = np.load(f"{d}/states.npz")
    by = {}
    for key in z.files:
        ti, l = map(int, key.split("_"))
        by.setdefault(l, {})[ti] = z[key].astype(np.float32)
    return traces, by


def top_basis(U, k):
    _, _, vt = np.linalg.svd(U, full_matrices=False)
    return vt[:k].T


def captured(U, V):
    return float(((U @ V) ** 2).sum() / (U ** 2).sum())


def atlas(traces, st, k=16, kt=8, seed=0):
    rng = np.random.default_rng(seed)
    tis = sorted(st)
    pid = sorted({traces[t]["id"] for t in tis})
    rng.shuffle(pid)
    half = set(pid[: len(pid) // 2])
    U, S, Sw, T, H, SRC = [], [], [], [], [], []
    for t in tis:
        u = np.diff(st[t], axis=0)
        s_tr = st[t][1:]
        U.append(u)
        S.append(s_tr)
        # Demean states per trace to remove the shared problem-level offset that artificially lowers PR(S).
        Sw.append(s_tr - s_tr.mean(0, keepdims=True))
        T += traces[t]["types"][: len(u)]
        H += [traces[t]["id"] in half] * len(u)
        SRC += [traces[t].get("src", "")] * len(u)
    U, S, Sw, T, H, SRC = (np.concatenate(U), np.concatenate(S), np.concatenate(Sw),
                           np.array(T), np.array(H), np.array(SRC))
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)  # directions; norms vary a lot
    Uc = U - U.mean(0)
    d = U.shape[1]
    zs = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)  # per-dim z-score: removes massive-activation dims
    Uz, Sz, Swz = zs(U), zs(S), zs(Sw)
    r = {"n_updates": int(len(U)), "d_model": int(d),
         "pr_updates": participation_ratio(Uz), "pr_states": participation_ratio(Sz),
         "pr_states_within_trace": participation_ratio(Swz),
         "twonn_updates": twonn_id(Uz), "twonn_states": twonn_id(Sz)}
    ev = np.linalg.eigvalsh(Uc.T @ Uc / len(Uc))[::-1]
    r["var_top16"] = float(ev[:16].sum() / ev.sum())
    r["var_top64"] = float(ev[:64].sum() / ev.sum())
    # transfer: subspace fit on half A, captured energy on half B, vs fit-on-B ceiling and random-k floor
    A, B = Uc[H], Uc[~H]
    VA, VB = top_basis(A, k), top_basis(B, k)
    Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    r["transfer"] = {"heldout_captured": captured(B, VA), "ceiling": captured(B, VB), "random": captured(B, Q)}
    r["transfer"]["ratio"] = r["transfer"]["heldout_captured"] / r["transfer"]["ceiling"]
    # cross-dataset transfer (GSM8K -> MATH), harder test than random split-half of the same pool
    mg, mm = (SRC == "gsm8k"), (SRC == "math500")
    if mg.sum() >= 200 and mm.sum() >= 200:
        VG, VM = top_basis(Uc[mg], k), top_basis(Uc[mm], k)
        r["cross_dataset_transfer"] = {"gsm_to_math": captured(Uc[mm], VG) / captured(Uc[mm], VM),
                                       "math_to_gsm": captured(Uc[mg], VM) / captured(Uc[mg], VG)}
    # step-type specificity: nearest-subspace classification on held-out half vs shuffled-label control
    types = [t for t in STEP_TYPES if (T[H] == t).sum() >= 50 and (T[~H] == t).sum() >= 20]
    r["type_counts"] = {t: int((T == t).sum()) for t in STEP_TYPES}

    def nearest_acc(labels_train):
        bases = {t: top_basis(A[labels_train == t] - A[labels_train == t].mean(0), kt) for t in types}
        means = {t: A[labels_train == t].mean(0) for t in types}
        mask = np.isin(T[~H], types)
        Bt, yt = B[mask], T[~H][mask]
        sc = np.stack([(((Bt - means[t]) @ bases[t]) ** 2).sum(1) / (((Bt - means[t]) ** 2).sum(1) + 1e-9) for t in types], 1)
        pred = np.array(types)[sc.argmax(1)]
        return float((pred == yt).mean()), float(max((yt == t).mean() for t in types))

    if len(types) >= 2:
        acc, maj = nearest_acc(T[H])
        shuf = T[H].copy()
        rng.shuffle(shuf)
        acc_s, _ = nearest_acc(shuf)
        r["type_subspace"] = {"types": types, "acc": acc, "majority": maj, "shuffled_label_acc": acc_s}
        # principal-angle overlap between type subspaces (mean cos^2), vs same-type split-half
        bases = {t: top_basis(A[T[H] == t] - A[T[H] == t].mean(0), kt) for t in types}
        basesB = {t: top_basis(B[T[~H] == t] - B[T[~H] == t].mean(0), kt) for t in types}
        same = np.mean([np.mean(np.linalg.svd(bases[t].T @ basesB[t], compute_uv=False) ** 2) for t in types])
        diff = np.mean([np.mean(np.linalg.svd(bases[a].T @ bases[b], compute_uv=False) ** 2)
                        for a in types for b in types if a < b])
        r["type_subspace"]["overlap_same_type_splithalf"] = float(same)
        r["type_subspace"]["overlap_diff_type"] = float(diff)
    return r


def gate1(r):
    ok_dim = r["pr_updates"] < 0.05 * r["d_model"] and r["twonn_updates"] < 0.05 * r["d_model"]
    ok_tr = r["transfer"]["ratio"] > 0.9 and r["transfer"]["heldout_captured"] > 3 * r["transfer"]["random"]
    ts = r.get("type_subspace", {})
    ok_ty = bool(ts) and ts["acc"] > ts["shuffled_label_acc"] + 0.05 and ts["overlap_same_type_splithalf"] > ts["overlap_diff_type"]
    return {"low_dim": bool(ok_dim), "transfers": bool(ok_tr), "type_specific": bool(ok_ty),
            "pass": bool(ok_dim and ok_tr and ok_ty)}


if __name__ == "__main__":
    out = {}
    for d in sys.argv[2:]:
        traces, by = load(d)
        name = d.rstrip("/").split("/")[-1]
        out[name] = {}
        for l in sorted(by):
            log(f"atlas {name} layer {l}")
            r = atlas(traces, by[l])
            r["gate1"] = gate1(r)
            out[name][f"L{l}"] = r
    dump(out, sys.argv[1])
    for m, v in out.items():
        for l, r in v.items():
            print(m, l, "PR upd/state %.1f/%.1f" % (r["pr_updates"], r["pr_states"]),
                  "ID upd/state %.1f/%.1f" % (r["twonn_updates"], r["twonn_states"]),
                  "transfer %.2f" % r["transfer"]["ratio"], "gate1", r["gate1"])
