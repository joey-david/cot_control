"""E11c: is the observation 'reset' grounding (new information) or format (any non-generated input block)?

Teacher-forced splice test on a model's own keep-harness agent rollouts. For a thinking turn with sentences
s_0..s_{n-1}, pick a splice point j (3 <= j <= n-4) and insert a block between s_{j-1} and s_j. The sentences are
identical across conditions, so position-in-turn and content are held fixed; only the inserted block differs.
  none           : no insertion (reference)
  obs_novel      : tool response carrying this turn's real (not yet seen) observation       -> new, relevant info
  obs_irrelevant : tool response with a real fact about an unrelated entity               -> new, irrelevant info
  obs_repeat     : tool response repeating the previous turn's observation (already seen)  -> no new info
  obs_timestamp  : tool response with only a timestamp                                     -> no info, tool format
  user_continue  : user turn "Continue." (role switch, not a tool)                          -> no info, chat format
  inline_note    : timestamp note inside the thinking, no role switch                       -> no info, no format
Every tool/user block closes the assistant turn and reopens "<|im_start|>assistant\n<think>\n", exactly as a real
observation does. Per condition, the state at the end of each sentence is taken at 3 layers. Measures (cond - none,
same sentences): off-route energy of the crossing update (h_j - h_{j-1}) and of the next 4 updates, normalized by
the pre-splice level (mean of the 3 updates before the splice); PHi; cosine drift from the turn-start state.
Also: on the unspliced data, the within-turn rise with an explicit position control (regression).
"""
import json
import random
import sys

import numpy as np
import torch

from common import Clock, dump, fit_route, jl_read, load_hf, log, split_sentences, thinking_of
from e11_agentic import world

CONDS = ["none", "obs_novel", "obs_irrelevant", "obs_repeat", "obs_timestamp", "user_continue", "inline_note"]
TS = '{"timestamp": "2026-03-14T09:26:53Z"}'


def block(body):
    return f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"


def inserts(ep, ti, kb_facts, rng):
    t = ep["turns"][ti]
    prev = ep["turns"][ti - 1].get("obs") if ti > 0 else None
    d = {"none": ""}
    if t.get("obs"):
        d["obs_novel"] = block(t["obs"])
    d["obs_irrelevant"] = block(json.dumps({"result": rng.choice(kb_facts)}))
    if prev:
        d["obs_repeat"] = block(prev)
    d["obs_timestamp"] = block(TS)
    d["user_continue"] = "<|im_end|>\n<|im_start|>user\nContinue.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    d["inline_note"] = "\n[timestamp 2026-03-14T09:26:53Z]\n"
    return d


def sentence_end_tokens(tok, segs):
    """segs: list of (text, is_sentence). Returns ids and the token index of the end of each sentence segment,
    plus the index of the end of the first segment (turn start)."""
    text = "".join(s for s, _ in segs)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ends = np.array([e for _, e in enc["offset_mapping"]])
    pos, idx, start = 0, [], None
    for k, (s, is_sent) in enumerate(segs):
        pos += len(s)
        j = int(np.searchsorted(ends, pos, side="right") - 1)
        if k == 0:
            start = j
        if is_sent:
            idx.append(j)
    return enc["input_ids"], [start] + idx


def main(rollouts, out, model_key, budget, max_items=1500, per_turn=2):
    clock = Clock(budget)
    rec = [e for e in jl_read(rollouts) if e["harness"] == "keep"]
    kb, _, _ = world()
    kb_facts = [v for ent in kb.values() for v in ent.values()]
    rng = random.Random(0)
    tok, model = load_hf(model_key)
    Lm = model.config.num_hidden_layers
    layers = sorted({round(f * Lm) for f in (0.25, 0.5, 0.75)})
    items = []
    for ei, e in enumerate(rec):
        for ti, t in enumerate(e["turns"]):
            if not t["gen"].startswith("<think>"):
                continue
            th, _ = thinking_of(t["gen"])
            if not th:
                continue
            s = split_sentences(th)
            if len(s) < 8:
                continue
            for j in rng.sample(range(3, len(s) - 3), min(per_turn, len(s) - 6)):
                items.append((ei, ti, j))
    rng.shuffle(items)
    items = items[:max_items]
    log(f"{len(rec)} keep episodes, {len(items)} splice items, layers {layers}")
    W0, W1 = 4, 5  # window: sentences j-4 .. j+4 (states), updates j-3..j+4
    rows = []  # per item: {cond: states [layers][win+1, d]}
    natural = []  # unspliced full-turn states for route fit + regression
    seen_turn = set()
    for n_it, (ei, ti, j) in enumerate(items):
        if clock.left() < 240:
            log(f"budget stop at item {n_it}")
            break
        e, t = rec[ei], rec[ei]["turns"][ti]
        th, _ = thinking_of(t["gen"])
        s = split_sentences(th)
        ins = inserts(e, ti, kb_facts, rng)
        r = {"ep": ei, "turn": ti, "j": j, "n": len(s), "task": e["task"]["id"], "states": {}}
        for c, x in ins.items():
            segs = [(t["ctx"] + "<think>\n", False)] + [(q, True) for q in s[:j]] + ([(x, False)] if x else []) + \
                   [(q, True) for q in s[j:]]
            ids, idx = sentence_end_tokens(tok, segs)
            if len(ids) > 15000:
                break
            want = [idx[0]] + idx[1:][max(0, j - W0): j + W1]
            with torch.no_grad():
                hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
            r["states"][c] = {l: hs[l][0, want].float().cpu().numpy() for l in layers}
            if c == "none" and (ei, ti) not in seen_turn:
                seen_turn.add((ei, ti))
                natural.append({"ep": ei, "turn": ti, "task": e["task"]["id"],
                                "st": {l: hs[l][0, idx].float().cpu().numpy() for l in layers},
                                "tok": np.array(idx) - idx[0], "abs_tok": np.array(idx)})
        if "none" in r["states"] and len(r["states"]) > 1:
            rows.append(r)
        if n_it % 100 == 0:
            log(f"{n_it}/{len(items)} ({clock.used_min():.1f} min)")
    log(f"{len(rows)} items, {len(natural)} natural turns")
    tasks_ = sorted({n["task"] for n in natural})
    random.Random(1).shuffle(tasks_)
    fit = set(tasks_[: len(tasks_) // 2])
    res = {"model": model_key, "layers": layers, "n_items": 0, "per_layer": {}}
    for l in layers:
        route = fit_route([n["st"][l].astype(np.float64) for n in natural if n["task"] in fit])
        ev = [r for r in rows if r["task"] not in fit]
        res["n_items"] = len(ev)
        out_l = {}
        for c in CONDS[1:]:
            d_cross, d_post, d_post_norm, d_phi, d_drift, base_pre = [], [], [], [], [], []
            for r in ev:
                if c not in r["states"]:
                    continue
                a, b = r["states"]["none"][l].astype(np.float64), r["states"][c][l].astype(np.float64)
                # rows: 0 = turn start, then sentences j-W0.. ; splice sits before local index p
                p = 1 + min(W0, r["j"])
                if len(a) < p + 3 or p < 4:
                    continue
                off = lambda S, k: route.off_route(S[k] - S[k - 1])
                pre = np.mean([off(a, k) for k in range(p - 3, p)])
                post_a = [off(a, k) for k in range(p + 1, min(len(a), p + 5))]
                post_b = [off(b, k) for k in range(p + 1, min(len(b), p + 5))]
                d_cross.append(off(b, p) - off(a, p))
                d_post.append(np.mean(post_b) - np.mean(post_a))
                d_post_norm.append((np.mean(post_b) - np.mean(post_a)) / (pre + 1e-9))
                d_phi.append(np.mean([route.phi_err(b[k - 1], b[k]) - route.phi_err(a[k - 1], a[k])
                                      for k in range(p, min(len(a), p + 5))]))
                cos = lambda S, k: 1 - np.dot(S[k], S[0]) / (np.linalg.norm(S[k]) * np.linalg.norm(S[0]) + 1e-9)
                d_drift.append(np.mean([cos(b, k) - cos(a, k) for k in range(p, min(len(a), p + 5))]))
                base_pre.append(pre)

            def ms(v):
                v = np.asarray(v, float)
                if len(v) < 5:
                    return None
                bs = np.random.default_rng(0).choice(v, (1000, len(v))).mean(1)
                return {"mean": float(v.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "n": len(v)}
            out_l[c] = {"d_off_cross": ms(d_cross), "d_off_post4": ms(d_post), "d_off_post4_over_pre": ms(d_post_norm),
                        "d_phi_5": ms(d_phi), "d_drift_from_turnstart_5": ms(d_drift), "pre_level": ms(base_pre)}
        # natural within-turn rise with position control: off ~ log1p(tok_since_obs) + log1p(abs_tok) + turn index
        X, Y, G = [], [], []
        for n in natural:
            if n["task"] in fit:
                continue
            S = n["st"][l].astype(np.float64)
            for k in range(1, len(S)):
                X.append([np.log1p(n["tok"][k]), np.log1p(n["abs_tok"][k]), n["turn"], k / len(S)])
                Y.append(route.off_route(S[k] - S[k - 1]))
                G.append(n["ep"] * 100 + n["turn"])
        X, Y, G = np.array(X), np.array(Y), np.array(G)
        if len(X) > 50:
            from numpy.linalg import lstsq
            Z = np.column_stack([np.ones(len(X)), X[:, :3]])
            coef = lstsq(Z, Y, rcond=None)[0]
            Yd, Xd = Y.copy(), X[:, 0].copy()  # within-turn (turn fixed effects)
            for g in np.unique(G):
                m = G == g
                Yd[m] -= Yd[m].mean()
                Xd[m] -= Xd[m].mean()
            out_l["natural"] = {"n_updates": len(Y), "ols_log_tok_since_obs": float(coef[1]), "ols_log_abs_tok": float(coef[2]),
                                "ols_turn": float(coef[3]), "within_turn_slope_log_tok": float((Xd @ Yd) / (Xd @ Xd))}
        res["per_layer"][str(l)] = out_l
    dump(res, out)
    # Report every measured depth (25%, 50%, 75%) so late-layer information effects are not hidden.
    for l in layers:
        sl = str(l)
        print(f"=== Layer {l} ===")
        for c in CONDS[1:]:
            v = res["per_layer"][sl].get(c, {})
            f = lambda k: (None if not v.get(k) else f"{v[k]['mean']:+.4f} [{v[k]['ci'][0]:+.4f},{v[k]['ci'][1]:+.4f}]")
            print(" ", c, "cross", f("d_off_cross"), "post4", f("d_off_post4"), "post/pre", f("d_off_post4_over_pre"),
                  "phi", f("d_phi_5"), "drift", f("d_drift_from_turnstart_5"))
        print("  natural", res["per_layer"][sl].get("natural"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
