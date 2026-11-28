"""Two stages shared by E3/E5/E6/E7/E8/E10.

  gen  : vLLM. Generate thinking traces, keep correct+finished ones, split into sentences, choose deletion
         spans on the eval half, resample skip and no-deletion control continuations.
  feat : HF. Boundary states for every trace, route stats fit on the route half, span features.

Separate processes so vLLM's memory is gone before HF loads.
"""
import argparse
import os
import random

import numpy as np

from common import (BASE_OF, Clock, dump, fit_route, generate_traces, jl_read, jl_write, load_gsm8k, load_hf,
                    load_math500, log, make_llm, make_spans, mid_layer, run_skips, span_features, split_sentences,
                    step_type, token_nll_bits, trace_states, SEED)


def prepare(traces, min_sent=10, max_sent=160, keep_incorrect=False):
    keep = []
    for t in traces:
        if not (t.get("finished") and t.get("thinking")):
            continue
        if not t.get("correct") and not keep_incorrect:
            continue
        s = split_sentences(t["thinking"])
        if min_sent <= len(s) <= max_sent:
            t["sents"] = s
            t["types"] = [step_type(x) for x in s]
            keep.append(t)
    return keep


def cmd_gen(a):
    clock = Clock(a.budget)
    from transformers import AutoTokenizer
    from common import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[a.model])
    llm = make_llm(a.model, mem=a.mem, max_len=a.max_len)
    if a.traces_from:
        traces = jl_read(a.traces_from)  # already prepared traces from another source (E5/E7)
        log(f"loaded {len(traces)} external traces")
    else:
        probs = load_gsm8k("test", a.n_gsm) + load_math500(a.n_math, max_level=a.max_level)
        random.Random(SEED).shuffle(probs)
        raw = generate_traces(llm, tok, a.model, probs, clock, max_tokens=a.gen_tokens,
                              reserve_s=a.reserve_gen * 60)
        jl_write(raw, f"{a.out}/raw_traces.jsonl")
        traces = prepare(raw, min_sent=a.min_sent, keep_incorrect=a.keep_incorrect)
        ids = sorted({t["id"] for t in traces if t["correct"]})
        random.Random(SEED).shuffle(ids)
        route_ids = set(ids[: int(len(ids) * a.route_frac)])
        for t in traces:
            t["role"] = "incorrect" if not t["correct"] else ("route" if t["id"] in route_ids else "eval")
        log(f"prepared {len(traces)} traces ({len(route_ids)} route problems)")
    eval_idx = [i for i, t in enumerate(traces) if t.get("role", "eval") == "eval"]
    spans = make_spans([traces[i] for i in eval_idx], ks=tuple(a.ks), per_trace=a.per_trace, min_sent=a.min_sent)
    for s in spans:
        s["trace"] = eval_idx[s["trace"]]
    random.Random(SEED).shuffle(spans)
    spans = spans[: a.max_spans]
    log(f"{len(spans)} spans")
    if a.forced:
        from common import make_preanswer_spans, run_forced
        fs = make_preanswer_spans([traces[i] for i in eval_idx])
        for s in fs:
            s["trace"] = eval_idx[s["trace"]]
        fs = run_forced(llm, traces, fs, N=a.skip_N or 4)
        jl_write(fs, f"{a.out}/spans_forced.jsonl")
        log(f"forced: {len(fs)} spans, {clock.used_min():.1f} min")
    if a.skip_N > 0:
        spans = run_skips(llm, traces, spans, a.model, N=a.skip_N, max_tokens=a.cont_tokens, clock=clock,
                          reserve_s=a.reserve_skip * 60)
    jl_write(traces, f"{a.out}/traces.jsonl")
    jl_write(spans, f"{a.out}/spans.jsonl")
    log(f"gen done: {len(traces)} traces, {len(spans)} scored spans, {clock.used_min():.1f} min")


def cmd_feat(a):
    clock = Clock(a.budget)
    traces = jl_read(f"{a.traces_dir}/traces.jsonl")
    spans = jl_read(f"{a.traces_dir}/{a.spans}") if os.path.exists(f"{a.traces_dir}/{a.spans}") else []
    tok, model = load_hf(a.model)
    L = model.config.num_hidden_layers
    layers = sorted({mid_layer(model)} | {int(round(f * L)) for f in a.extra_layers})
    log(f"layers {layers} of {L}")
    need_dtr = {s["trace"] for s in spans}
    states, settle, ids_, idx_ = {}, {}, {}, {}
    for ti, t in enumerate(traces):
        if clock.left() < a.reserve * 60:
            log(f"feat: budget stop at trace {ti}")
            break
        prompt = t["prompt"] if a.prompt_from_trace else None
        if prompt is None:
            from common import chat_prefix
            prompt = chat_prefix(tok, t["question"], a.model)
        r = trace_states(model, tok, prompt, t["sents"], layers, want_dtr=(a.dtr and ti in need_dtr))
        if r is None:
            continue
        states[ti] = r["states"]
        ids_[ti], idx_[ti] = r["ids"], r["idx"]
        if "settle_frac" in r:
            settle[ti] = r["settle_frac"]
    log(f"states for {len(states)} traces, {clock.used_min():.1f} min")
    del model
    import torch
    torch.cuda.empty_cache()
    bits = {}
    if a.surprisal and a.model in BASE_OF:
        _, base = load_hf(BASE_OF[a.model])
        for ti in need_dtr:
            if ti in ids_ and clock.left() > a.reserve * 30:
                bits[ti] = token_nll_bits(base, ids_[ti])
        del base
        torch.cuda.empty_cache()
    np.savez_compressed(f"{a.out}/states.npz", **{f"{ti}_{l}": states[ti][l].astype(np.float16)
                                                  for ti in states for l in layers})
    lay = mid_layer_from(layers, L)
    route_traces = [ti for ti in states if traces[ti].get("role") == "route"]
    if a.route_from:
        import pickle
        route = pickle.load(open(a.route_from, "rb"))
    else:
        route = fit_route([states[ti][lay] for ti in route_traces])
        import pickle
        pickle.dump(route, open(f"{a.out}/route_L{lay}.pkl", "wb"))
    rows = []
    for s in spans:
        ti = s["trace"]
        if ti not in states:
            continue
        f = span_features(states[ti][lay], s, route, len(traces[ti]["sents"]), base_bits=bits.get(ti),
                          settle=settle.get(ti), idx=idx_[ti])
        rows.append({**s, **f, "src": traces[ti].get("src"), "trace_source": traces[ti].get("source", "self")})
    jl_write(rows, f"{a.out}/{a.features}")
    dump({"layers": layers, "mid": lay, "n_states": len(states), "n_route": len(route_traces), "n_rows": len(rows),
          "minutes": clock.used_min()}, f"{a.out}/feat_meta.json")
    log(f"feat done: {len(rows)} span rows")


def mid_layer_from(layers, L):
    return min(layers, key=lambda l: abs(l - round(0.5 * L)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--budget", type=float, default=35)
    g.add_argument("--n-gsm", type=int, default=400)
    g.add_argument("--n-math", type=int, default=200)
    g.add_argument("--max-level", type=int, default=3)
    g.add_argument("--gen-tokens", type=int, default=3000)
    g.add_argument("--cont-tokens", type=int, default=1536)
    g.add_argument("--max-len", type=int, default=6144)
    g.add_argument("--mem", type=float, default=0.85)
    g.add_argument("--route-frac", type=float, default=0.4)
    g.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    g.add_argument("--per-trace", type=int, default=4)
    g.add_argument("--max-spans", type=int, default=1200)
    g.add_argument("--skip-N", type=int, default=4)
    g.add_argument("--reserve-gen", type=float, default=20)
    g.add_argument("--reserve-skip", type=float, default=1)
    g.add_argument("--traces-from", default=None)
    g.add_argument("--min-sent", type=int, default=10)
    g.add_argument("--forced", type=int, default=0)
    g.add_argument("--keep-incorrect", type=int, default=0)
    f = sub.add_parser("feat")
    f.add_argument("--model", required=True)
    f.add_argument("--traces-dir", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--budget", type=float, default=20)
    f.add_argument("--reserve", type=float, default=2)
    f.add_argument("--extra-layers", type=float, nargs="*", default=[])
    f.add_argument("--dtr", type=int, default=1)
    f.add_argument("--surprisal", type=int, default=1)
    f.add_argument("--prompt-from-trace", type=int, default=1)
    f.add_argument("--route-from", default=None)
    f.add_argument("--spans", default="spans.jsonl")
    f.add_argument("--features", default="features.jsonl")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"gen": cmd_gen, "feat": cmd_feat}[a.cmd](a)
