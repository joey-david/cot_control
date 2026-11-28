"""E11d: free-generation observation test across 3 depths (25%, 50%, 75%).

Modes (env E11D_MODE):
  boundary (default): replace the tool response at an actual completed </think><tool_call>...</tool_call>
                      boundary on turns ti >= 1 that have both a real current obs and a prior obs (common
                      item set across all conditions, no malformed unclosed <think>).
  midturn           : mid-turn splice (closes </think> cleanly before any role-switch block).

Tracks selection bias explicitly (drop_rate for continuations with <3 thinking sentences, mean_th_sents)
and reports paired deltas on the common intersection of surviving items at every measured layer.
"""
import collections
import json
import os
import random
import sys

import numpy as np
import torch

from common import (Clock, dump, fit_route, jl_read, jl_write, load_hf, log, make_llm, sp, split_sentences,
                    step_type, thinking_of)
from e11_agentic import world
from e11c_splice import CONDS, TS, block, inserts, sentence_end_tokens


def boundary_inserts(ep, ti, kb_facts, rng):
    """Tool-response variants appended right after a real </tool_call>."""
    t = ep["turns"][ti]
    prev = ep["turns"][ti - 1].get("obs") if ti > 0 else None
    d = {"obs_novel": block(t["obs"]),
         "obs_irrelevant": block(json.dumps({"result": rng.choice(kb_facts)})),
         "obs_repeat": block(prev),
         "obs_timestamp": block(TS),
         "user_continue": "<|im_end|>\n<|im_start|>user\nContinue.<|im_end|>\n<|im_start|>assistant\n<think>\n"}
    return d


def main(rollouts, out, model_key, budget, n_items=None):
    if n_items is None:
        n_items = int(os.environ.get("E11D_N", "700"))
    clock = Clock(budget)
    mode = os.environ.get("E11D_MODE", "boundary")
    rec = [e for e in jl_read(rollouts) if e["harness"] == "keep"]
    kb, _, _ = world()
    kb_facts = [v for ent in kb.values() for v in ent.values()]
    rng = random.Random(0)
    tasks_ = sorted({e["task"]["id"] for e in rec})
    random.Random(1).shuffle(tasks_)
    fit = set(tasks_[: len(tasks_) // 2])
    items, nat = [], []
    for ei, e in enumerate(rec):
        for ti, t in enumerate(e["turns"]):
            th, _ = thinking_of(t["gen"]) if t["gen"].startswith("<think>") else (None, None)
            if not th:
                continue
            s = split_sentences(th)
            if len(s) < (4 if mode == "boundary" else 8):
                continue
            if e["task"]["id"] in fit:
                nat.append((ei, ti))
            else:
                # Require ti >= 1 and both current and prior obs so every condition shares the exact same items.
                if not (ti >= 1 and t.get("obs") and e["turns"][ti - 1].get("obs")):
                    continue
                j = len(s) if mode == "boundary" else rng.randrange(3, len(s) - 3)
                items.append((ei, ti, j))
    rng.shuffle(items)
    items = items[:n_items]
    gens = []
    for ei, ti, j in items:
        e, t = rec[ei], rec[ei]["turns"][ti]
        th, after = thinking_of(t["gen"])
        s = split_sentences(th)
        r_item = random.Random(ei * 100 + ti)
        if mode == "boundary":
            ins_map = boundary_inserts(e, ti, kb_facts, r_item)
            tail = "</think>" + (after or "")
            for c, x in ins_map.items():
                gens.append({"ei": ei, "ti": ti, "j": j, "cond": c,
                             "pre": t["ctx"] + "<think>\n", "s": s, "ins": tail + x})
        else:
            for c, x in inserts(e, ti, kb_facts, r_item).items():
                # Close </think> before role-switching blocks so the prompt stays well-formed.
                ins = ("</think>" + x) if x.startswith("<|im_end|>") else x
                gens.append({"ei": ei, "ti": ti, "j": j, "cond": c,
                             "pre": t["ctx"] + "<think>\n", "s": s[:j], "ins": ins})
    log(f"mode={mode}: {len(items)} items, {len(gens)} generations, {len(nat)} natural fit turns")
    stage = os.environ.get("E11D_STAGE", "all")
    gpath = out.replace(".json", ".gens.jsonl")
    if stage in ("all", "gen"):
        llm = make_llm(model_key, mem=0.45 if stage == "all" else 0.85, max_len=16384)
        prompts = [g["pre"] + "".join(g["s"]) + g["ins"] for g in gens]
        res = llm.generate(prompts, sp(n=1, max_tokens=400, temp=0.6, seed=0), use_tqdm=False)
        for g, r in zip(gens, res):
            g["cont"] = r.outputs[0].text
        log(f"generated ({clock.used_min():.1f} min)")
        if stage == "gen":
            jl_write([{"cont": g["cont"]} for g in gens], gpath)
            return
    else:
        for g, c in zip(gens, jl_read(gpath)):
            g["cont"] = c["cont"]
    tok, model = load_hf(model_key)
    Lm = model.config.num_hidden_layers
    layers = sorted({round(f * Lm) for f in (0.25, 0.5, 0.75)})

    @torch.no_grad()
    def states(segs):
        ids, idx = sentence_end_tokens(tok, segs)
        if len(ids) > 15000:
            return None
        hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        return {l: hs[l][0, idx].float().cpu().numpy().astype(np.float64) for l in layers}

    fitS = {l: [] for l in layers}
    for ei, ti in nat[:500]:
        t = rec[ei]["turns"][ti]
        st = states([(t["ctx"] + "<think>\n", False)] + [(q, True) for q in split_sentences(thinking_of(t["gen"])[0])])
        if st is not None:
            for l in layers:
                fitS[l].append(st[l])
    routes = {l: fit_route(fitS[l]) for l in layers}
    ts_lvl = {l: float(np.mean([routes[l].off_route(S[k] - S[k - 1]) for S in fitS[l] for k in range(1, min(5, len(S)))]))
              for l in layers}
    mid_lvl = {l: float(np.mean([routes[l].off_route(S[k] - S[k - 1])
                                 for S in fitS[l] for k in range(len(S) // 2, min(len(S), len(S) // 2 + 4))]))
               for l in layers}
    attempted = collections.Counter()
    dropped_short = collections.Counter()
    rows = []
    for n, g in enumerate(gens):
        if clock.left() < 180:
            log(f"budget stop {n}/{len(gens)}")
            break
        attempted[g["cond"]] += 1
        th_part = g["cont"].split("</think>")[0]
        all_cs = split_sentences(th_part) if th_part.strip() else []
        cs = all_cs[:5]
        if len(cs) < 3:
            dropped_short[g["cond"]] += 1
            continue
        segs = [(g["pre"] + "".join(g["s"][:-3]), False)] + [(q, True) for q in g["s"][-3:]] + \
               ([(g["ins"], False)] if g["ins"] else []) + [(q, True) for q in cs]
        S_all = states(segs)
        if S_all is None:
            continue
        per_l = {}
        for l in layers:
            S = S_all[l]
            rt = routes[l]
            pre = float(np.mean([rt.off_route(S[k] - S[k - 1]) for k in (2, 3)]))
            post = [rt.off_route(S[k] - S[k - 1]) for k in range(5, min(len(S), 9))]
            per_l[l] = {"pre": pre, "post": float(np.mean(post))}
        rows.append({"cond": g["cond"], "ei": g["ei"], "ti": g["ti"], "layers": per_l,
                     "first_type": step_type(cs[0]), "thinks_closed": "</think>" in g["cont"],
                     "n_th_sent": len(all_cs)})
        if n % 500 == 0:
            log(f"{n}/{len(gens)} ({clock.used_min():.1f} min)")
    conds_used = [c for c in CONDS if attempted[c] > 0]
    ref_cond = "none" if "none" in conds_used else "obs_timestamp"
    by_cond = {c: {(r["ei"], r["ti"]): r for r in rows if r["cond"] == c} for c in conds_used}
    common_keys = set.intersection(*(set(m) for m in by_cond.values())) if by_cond else set()
    out_r = {"model": model_key, "mode": mode, "layers": layers, "ref_cond": ref_cond,
             "n_common_items": len(common_keys),
             "natural_turnstart_level": {str(l): ts_lvl[l] for l in layers},
             "natural_midturn_level": {str(l): mid_lvl[l] for l in layers},
             "per_layer": {}}
    bs = lambda v: ([float(np.quantile(np.random.default_rng(0).choice(v, (1000, len(v))).mean(1), q))
                     for q in (.025, .975)] if len(v) > 5 else None)
    for l in layers:
        conds_out = {}
        for c in conds_used:
            R = [r for r in rows if r["cond"] == c]
            if not R:
                continue
            ref_map = by_cond[ref_cond]
            d_all = [r["layers"][l]["post"] - ref_map[(r["ei"], r["ti"])]["layers"][l]["post"]
                     for r in R if (r["ei"], r["ti"]) in ref_map]
            dn_all = [(r["layers"][l]["post"] - ref_map[(r["ei"], r["ti"])]["layers"][l]["post"])
                      / (r["layers"][l]["pre"] + 1e-9) for r in R if (r["ei"], r["ti"]) in ref_map]
            d_com = [by_cond[c][k]["layers"][l]["post"] - ref_map[k]["layers"][l]["post"] for k in common_keys]
            dn_com = [(by_cond[c][k]["layers"][l]["post"] - ref_map[k]["layers"][l]["post"])
                      / (by_cond[c][k]["layers"][l]["pre"] + 1e-9) for k in common_keys]
            ft = collections.Counter(r["first_type"] for r in R)
            conds_out[c] = {"n": len(R), "attempted": int(attempted[c]),
                            "drop_rate_short": float(dropped_short[c] / max(attempted[c], 1)),
                            "mean_th_sent": float(np.mean([r["n_th_sent"] for r in R])),
                            "post_level": float(np.mean([r["layers"][l]["post"] for r in R])),
                            "d_post_vs_ref": float(np.mean(d_all)) if d_all else None,
                            "ci": bs(np.array(d_all)) if d_all else None,
                            "d_post_over_pre": float(np.mean(dn_all)) if dn_all else None,
                            "ci_norm": bs(np.array(dn_all)) if dn_all else None,
                            "d_common_vs_ref": float(np.mean(d_com)) if d_com else None,
                            "d_common_over_pre": float(np.mean(dn_com)) if dn_com else None,
                            "first_type": {k: v / len(R) for k, v in ft.items()},
                            "closes_think": float(np.mean([r["thinks_closed"] for r in R]))}
        out_r["per_layer"][str(l)] = conds_out
    dump(out_r, out)
    for l in layers:
        print(f"=== Layer {l} (turnstart {ts_lvl[l]:.4f}, midturn {mid_lvl[l]:.4f}, common n={len(common_keys)}) ===")
        for c, v in out_r["per_layer"][str(l)].items():
            print(f"  {c:15s} n={v['n']:3d}/{v['attempted']:3d} drop={v['drop_rate_short']:.2f} "
                  f"post={v['post_level']:.4f} d_com={v['d_common_over_pre']} "
                  f"plan%={v['first_type'].get('plan', 0):.2f} closes={v['closes_think']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
