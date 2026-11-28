"""E11 re-anchoring in agentic trajectories (Qwen3-4B, synthetic multi-hop lookup + calculator tools).

rollout : vLLM agent loop, two harnesses: `keep` (earlier thinking stays in context) and `drop` (earlier
          thinking blocks removed). Saves, per turn, the exact context and the generated text.
analyze : HF states at thinking-sentence boundaries of every turn; route (K=16) + PHi fit on the keep
          harness of half the tasks; per-update off-route energy and PHi vs tokens since the last tool
          observation. Prediction: a sawtooth (rising within a turn, dropping after each observation),
          stronger re-anchoring in the drop harness.
"""
import json
import random
import re
import sys

import numpy as np

from common import (MODELS, Clock, dump, extract_answer, fit_route, jl_read, jl_write, log, same, split_sentences,
                    thinking_of)

MODEL = __import__("os").environ.get("E11_MODEL", "qwen3-4b")
SYL = ["ka", "ri", "mo", "ten", "vu", "sel", "dra", "pen", "lo", "zan", "qui", "bor", "fen", "ma", "ti", "rux"]


def world(seed=0, n_p=60, n_c=20, n_city=15):
    rng = random.Random(seed)
    name = lambda k: "".join(rng.choice(SYL) for _ in range(k)).capitalize()
    cities = {name(2) + "ville": {"population": rng.randint(20, 900) * 1000, "country": name(2) + "ia"} for _ in range(n_city)}
    people = {name(2) + " " + name(2): {} for _ in range(n_p)}
    comps = {name(2) + " Corp": {"founded": rng.randint(1900, 2015), "hq_city": rng.choice(list(cities))} for _ in range(n_c)}
    for p in people.values():
        p.update({"age": rng.randint(22, 70), "employer": rng.choice(list(comps)), "birth_city": rng.choice(list(cities))})
    for c in comps.values():
        c["ceo"] = rng.choice(list(people))
    kb = {**{k: v for k, v in cities.items()}, **people, **comps}
    return kb, list(people), list(comps)


def tasks(kb, people, comps, n, seed=1):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = i % 4
        P, P2, C = rng.choice(people), rng.choice(people), rng.choice(comps)
        if t == 0:
            q = f"What is the population of the city where the company that employs {P} is headquartered?"
            a = kb[kb[kb[P]["employer"]]["hq_city"]]["population"]
        elif t == 1:
            q = f"How many years older is the CEO of {C} than {P}? (Negative if younger.)"
            a = kb[kb[C]["ceo"]]["age"] - kb[P]["age"]
        elif t == 2:
            q = f"What is the sum of the founding years of the employers of {P} and {P2}?"
            a = kb[kb[P]["employer"]]["founded"] + kb[kb[P2]["employer"]]["founded"]
        else:
            q = f"In which country was the CEO of the company that employs {P} born?"
            a = kb[kb[kb[kb[P]["employer"]]["ceo"]]["birth_city"]]["country"]
        out.append({"id": f"agent-{i}", "type": t, "question": q + " Use the tools; give the final answer in \\boxed{}.",
                    "answer": str(a)})
    return out


TOOLS = [
    {"type": "function", "function": {"name": "lookup", "description": "Look up one attribute of an entity (person, company or city) in the database. Person attributes: age, employer, birth_city. Company attributes: founded, hq_city, ceo. City attributes: population, country.",
                                      "parameters": {"type": "object", "properties": {"entity": {"type": "string"}, "attribute": {"type": "string"}}, "required": ["entity", "attribute"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
                                      "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]


def call_tool(kb, txt):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.S)
    if not m:
        return None
    try:
        c = json.loads(m.group(1))
        args = c.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        if c.get("name") == "lookup":
            e, at = str(args.get("entity", "")).strip(), str(args.get("attribute", "")).strip().lower()
            v = kb.get(e, {}).get(at)
            return json.dumps({"result": v} if v is not None else {"error": f"unknown entity or attribute: {e}.{at}"})
        if c.get("name") == "calculator":
            ex = str(args.get("expression", ""))
            if re.fullmatch(r"[\d\s+\-*/().]+", ex):
                return json.dumps({"result": eval(ex)})
            return json.dumps({"error": "invalid expression"})
    except Exception as e:  # malformed call
        return json.dumps({"error": f"malformed tool call: {type(e).__name__}"})
    return json.dumps({"error": "unknown tool"})


TURN_TAIL = "<|im_end|>\n<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"


def rollout(out, budget, n_tasks=int(__import__("os").environ.get("E11_TASKS", 240)), max_turns=8):
    clock = Clock(budget)
    from transformers import AutoTokenizer
    from common import make_llm, sp
    tok = AutoTokenizer.from_pretrained(MODELS[MODEL])
    llm = make_llm(MODEL, mem=0.85, max_len=16384)
    kb, people, comps = world()
    T = tasks(kb, people, comps, n_tasks)
    rec = []
    for harness in __import__("os").environ.get("E11_HARNESS", "keep,drop").split(","):
        st = [{"task": t, "harness": harness, "ctx": tok.apply_chat_template([{"role": "user", "content": t["question"]}],
                                                                            tools=TOOLS, tokenize=False,
                                                                            add_generation_prompt=True, enable_thinking=True),
               "turns": [], "done": False} for t in T]
        for turn in range(max_turns):
            act = [s for s in st if not s["done"]]
            if not act or clock.left() < 60 * (12 if harness == "keep" else 2):
                break
            res = llm.generate([s["ctx"] for s in act], sp(n=1, max_tokens=1500, stop=["</tool_call>"]), use_tqdm=False)
            for s, r in zip(act, res):
                o = r.outputs[0]
                txt = o.text + ("</tool_call>" if o.stop_reason == "</tool_call>" else "")
                s["turns"].append({"ctx": s["ctx"], "gen": txt})
                obs = call_tool(kb, txt)
                if obs is None:
                    s["done"] = True
                    s["pred"] = extract_answer("</think>" + txt.split("</think>")[-1])
                    continue
                s["turns"][-1]["obs"] = obs
                kept = txt if harness == "keep" else re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S)
                s["ctx"] = s["ctx"] + kept + TURN_TAIL.format(obs)
            log(f"{harness} turn {turn}: {sum(s['done'] for s in st)}/{len(st)} done, {clock.used_min():.1f} min")
        for s in st:
            s["correct"] = same(s.get("pred"), s["task"]["answer"])
            del s["ctx"]
            rec.append(s)
        log(f"{harness}: acc {np.mean([s['correct'] for s in st]):.3f}, mean turns {np.mean([len(s['turns']) for s in st]):.2f}")
    jl_write(rec, f"{out}/rollouts.jsonl")


def analyze(out, budget):
    import torch
    from common import boundary_index, load_hf
    clock = Clock(budget)
    rec = jl_read(f"{out}/rollouts.jsonl")
    tok, model = load_hf(MODEL)
    lay = model.config.num_hidden_layers // 2
    seqs = []  # per (episode, turn): states [n+1, d], token positions
    for ei, e in enumerate(rec):
        for ti, t in enumerate(e["turns"]):
            if clock.left() < 180:
                break
            g = t["gen"]
            if not g.startswith("<think>"):
                continue
            th, _ = thinking_of(g)
            if not th:
                continue
            s = split_sentences(th)
            if len(s) < 2:
                continue
            ids, idx, _, _ = boundary_index(tok, t["ctx"] + "<think>\n", s)
            if len(ids) > 14000:
                continue
            with torch.no_grad():
                h = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states[lay][0]
            seqs.append({"ep": ei, "turn": ti, "harness": e["harness"], "task": e["task"]["id"],
                         "st": h[idx].float().cpu().numpy(), "tok_since_obs": np.array(idx) - idx[0]})
    log(f"{len(seqs)} turn sequences, {clock.used_min():.1f} min")
    ids_ = sorted({s["task"] for s in seqs})
    random.Random(0).shuffle(ids_)
    fit_ids = set(ids_[: len(ids_) // 2])
    route = fit_route([s["st"] for s in seqs if s["task"] in fit_ids and s["harness"] == "keep"])
    from scipy.stats import spearmanr
    res = {"acc": {}, "turns": {}, "n_turn_seqs": len(seqs)}
    for h in ["keep", "drop"]:
        es = [e for e in rec if e["harness"] == h]
        res["acc"][h] = float(np.mean([e["correct"] for e in es]))
        res["turns"][h] = float(np.mean([len(e["turns"]) for e in es]))
        S = [s for s in seqs if s["harness"] == h and s["task"] not in fit_ids]
        rows = []
        for s in S:
            st = s["st"].astype(np.float64)
            for j in range(1, len(st)):
                rows.append((s["ep"], s["turn"], j, s["tok_since_obs"][j], route.off_route(st[j] - st[j - 1]),
                             route.phi_err(st[j - 1], st[j]),
                             1 - np.dot(st[j], st[0]) / (np.linalg.norm(st[j]) * np.linalg.norm(st[0]) + 1e-9)))
        if not rows:
            continue
        R = np.array(rows, float)
        r = {"n_updates": len(R)}
        for c, name in [(4, "off_route"), (5, "phi"), (6, "drift_from_obs")]:
            # within-turn: de-mean metric per turn, correlate with tokens since observation
            key = R[:, 0] * 100 + R[:, 1]
            dm = R[:, c].copy()
            for kk in np.unique(key):
                m = key == kk
                dm[m] -= dm[m].mean()
            r[f"{name}_within_turn_spearman"] = float(spearmanr(R[:, 3], dm).correlation)
            # reset at observation: first update of turn t+1 minus last update of turn t, same episode
            jumps = []
            for ep in np.unique(R[:, 0]):
                me = R[:, 0] == ep
                for tt in np.unique(R[me, 1]):
                    a = R[me & (R[:, 1] == tt)]
                    b = R[me & (R[:, 1] == tt + 1)]
                    if len(a) and len(b):
                        jumps.append(b[b[:, 2].argmin(), c] - a[a[:, 2].argmax(), c])
            r[f"{name}_reset_at_obs"] = float(np.mean(jumps)) if jumps else None
            r[f"{name}_reset_n"] = len(jumps)
            # binned profile over tokens since observation
            bins = [0, 50, 100, 200, 400, 800, 1600, 10 ** 6]
            r[f"{name}_profile"] = [float(R[(R[:, 3] >= a) & (R[:, 3] < b), c].mean()) if ((R[:, 3] >= a) & (R[:, 3] < b)).any() else None
                                    for a, b in zip(bins[:-1], bins[1:])]
        res[h] = r
    dump(res, f"{out}/report.json")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"rollout": rollout, "analyze": analyze}[sys.argv[1]](sys.argv[2], float(sys.argv[3]))
