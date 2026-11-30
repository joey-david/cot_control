"""Two stages shared by E3/E5/E6/E7/E8/E10.

  gen  : vLLM. Generate thinking traces, keep correct+finished ones, split into sentences, choose deletion
         spans on the eval half, resample skip and no-deletion control continuations.
  feat : HF. Boundary states for every trace, route stats fit on the route half, span features.

Separate processes so vLLM's memory is gone before HF loads.
"""

# READING GUIDE: the two stages of the skip experiment, run as separate processes so vLLM's GPU
# memory is released before the HuggingFace model loads.
#   python skip_stage.py gen  --model qwen3-4b --out DIR   sample traces, choose spans, run the skip
#   + control continuations (needs vLLM; writes traces.jsonl, spans.jsonl)
#   python skip_stage.py feat --model qwen3-4b --traces-dir DIR --out DIR   compute hidden states,
#   the route, and each span's features (writes features.jsonl)
# Terms are defined in common.py's reading guide.
import argparse
import os
import random

import numpy as np

from common import (BASE_OF, Clock, dump, fit_route, generate_traces, jl_read, jl_write, load_gsm8k, load_hf,
                    load_math500, log, make_llm, make_spans, mid_layer, run_skips, span_features, split_sentences,
                    step_type, token_nll_bits, trace_states, SEED)


# Keep finished, correct traces that have 10-160 sentences; split them into sentences and label each
# sentence's step type.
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


# Stage 1 (vLLM). Output: traces.jsonl and spans.jsonl, where every span has skip_rate and
# ctrl_rate.
def cmd_gen(a):
    # Time budget in minutes.
    clock = Clock(a.budget)
    from transformers import AutoTokenizer
    from common import MODELS
    tok = AutoTokenizer.from_pretrained(MODELS[a.model])
    # Start the generation engine.
    llm = make_llm(a.model, mem=a.mem, max_len=a.max_len)
    # Option: reuse traces produced by another model/source (used to test 'own vs foreign traces').
    if a.traces_from:
        traces = jl_read(a.traces_from)  # already prepared traces from another source (E5/E7)
        log(f"loaded {len(traces)} external traces")
    else:
        # Problem set: GSM8K plus MATH-500 questions, shuffled.
        probs = load_gsm8k("test", a.n_gsm) + load_math500(a.n_math, max_level=a.max_level)
        random.Random(SEED).shuffle(probs)
        # Sample one thinking trace per problem.
        raw = generate_traces(llm, tok, a.model, probs, clock, max_tokens=a.gen_tokens,
                              reserve_s=a.reserve_gen * 60)
        jl_write(raw, f"{a.out}/raw_traces.jsonl")
        # Keep usable traces.
        traces = prepare(raw, min_sent=a.min_sent, keep_incorrect=a.keep_incorrect)
        ids = sorted({t["id"] for t in traces if t["correct"]})
        random.Random(SEED).shuffle(ids)
        # Split correct problems: 40% become the 'route' set (used only to fit the route), the rest
        # the 'eval' set (used for skip tests). Keeping them apart prevents the route from having
        # seen the spans it is scored on.
        route_ids = set(ids[: int(len(ids) * a.route_frac)])
        for t in traces:
            t["role"] = "incorrect" if not t["correct"] else ("route" if t["id"] in route_ids else "eval")
        log(f"prepared {len(traces)} traces ({len(route_ids)} route problems)")
    # Positions of the evaluation traces.
    eval_idx = [i for i, t in enumerate(traces) if t.get("role", "eval") == "eval"]
    # Choose random deletion spans in the evaluation traces.
    spans = make_spans([traces[i] for i in eval_idx], ks=tuple(a.ks), per_trace=a.per_trace, min_sent=a.min_sent)
    for s in spans:
        s["trace"] = eval_idx[s["trace"]]
    random.Random(SEED).shuffle(spans)
    spans = spans[: a.max_spans]
    log(f"{len(spans)} spans")
    # Optional forced-answer variant (delete sentences before the first mention of the answer).
    if a.forced:
        from common import make_preanswer_spans, run_forced
        fs = make_preanswer_spans([traces[i] for i in eval_idx])
        for s in fs:
            s["trace"] = eval_idx[s["trace"]]
        fs = run_forced(llm, traces, fs, N=a.skip_N or 4)
        jl_write(fs, f"{a.out}/spans_forced.jsonl")
        log(f"forced: {len(fs)} spans, {clock.used_min():.1f} min")
    # Run the skip and control continuations N times each.
    if a.skip_N > 0:
        spans = run_skips(llm, traces, spans, a.model, N=a.skip_N, max_tokens=a.cont_tokens, clock=clock,
                          reserve_s=a.reserve_skip * 60)
    jl_write(traces, f"{a.out}/traces.jsonl")
    jl_write(spans, f"{a.out}/spans.jsonl")
    log(f"gen done: {len(traces)} traces, {len(spans)} scored spans, {clock.used_min():.1f} min")


# Stage 2 (HF). Output: states.npz, route pickle, features.jsonl.
def cmd_feat(a):
    clock = Clock(a.budget)
    traces = jl_read(f"{a.traces_dir}/traces.jsonl")
    spans = jl_read(f"{a.traces_dir}/{a.spans}") if os.path.exists(f"{a.traces_dir}/{a.spans}") else []
    tok, model = load_hf(a.model)
    L = model.config.num_hidden_layers
    # Mid layer, plus optional extra layers given as fractions of depth.
    layers = sorted({mid_layer(model)} | {int(round(f * L)) for f in a.extra_layers})
    log(f"layers {layers} of {L}")
    # Only traces that have a span need the extra deep-thinking features.
    need_dtr = {s["trace"] for s in spans}
    states, settle, ids_, idx_ = {}, {}, {}, {}
    # One forward pass per trace to collect hidden states at sentence ends.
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
    # Base-model surprisal: how many bits each span costs the model BEFORE RL.
    bits = {}
    if a.surprisal and a.model in BASE_OF:
        _, base = load_hf(BASE_OF[a.model])
        for ti in need_dtr:
            if ti in ids_ and clock.left() > a.reserve * 30:
                bits[ti] = token_nll_bits(base, ids_[ti])
        del base
        torch.cuda.empty_cache()
    # Save the states (float16 saves disk space).
    np.savez_compressed(f"{a.out}/states.npz", **{f"{ti}_{l}": states[ti][l].astype(np.float16)
                                                  for ti in states for l in layers})
    # The layer used for the route and features.
    lay = mid_layer_from(layers, L)
    # Traces marked 'route': the only ones used to fit the route.
    route_traces = [ti for ti in states if traces[ti].get("role") == "route"]
    if a.route_from:
        import pickle
        route = pickle.load(open(a.route_from, "rb"))
    else:
        # Fit the route (or load one fitted earlier).
        route = fit_route([states[ti][lay] for ti in route_traces])
        import pickle
        pickle.dump(route, open(f"{a.out}/route_L{lay}.pkl", "wb"))
    # One feature row per span, joined with its skip and control results.
    rows = []
    for s in spans:
        ti = s["trace"]
        if ti not in states:
            continue
        # Compute off-route, curvature, PHi, surprisal, deep-thinking ratio and token count for the
        # span.
        f = span_features(states[ti][lay], s, route, len(traces[ti]["sents"]), base_bits=bits.get(ti),
                          settle=settle.get(ti), idx=idx_[ti])
        rows.append({**s, **f, "src": traces[ti].get("src"), "trace_source": traces[ti].get("source", "self")})
    jl_write(rows, f"{a.out}/{a.features}")
    dump({"layers": layers, "mid": lay, "n_states": len(states), "n_route": len(route_traces), "n_rows": len(rows),
          "minutes": clock.used_min()}, f"{a.out}/feat_meta.json")
    log(f"feat done: {len(rows)} span rows")


# Choose the extracted layer closest to the middle.
def mid_layer_from(layers, L):
    return min(layers, key=lambda l: abs(l - round(0.5 * L)))


if __name__ == "__main__":
    # Command line. `gen` and `feat` are sub-commands, each with its own options (budget, number of
    # problems, span lengths ks, samples per skip N...).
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
