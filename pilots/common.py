"""Shared pieces for the latent-jump pilot experiments (E1-E11).

Fixed definitions (written before any result, per the menu's safeguard):
  * states: residual stream at the last token of each CoT sentence, layer = round(0.5 * n_layers)
    (hidden_states index; 0 = embeddings). h_0 = last prompt token (after "<think>\n").
  * update u_j = h_j - h_{j-1}.
  * route subspace: top-K (K=16) eigenvectors of the uncentered second moment of single-step
    updates, fit on a disjoint "route-fit" set of traces of the same model.
  * off-route energy of v: 1 - ||V_K^T v||^2 / ||v||^2.
  * curvature: angle (deg) between v and the mean single-step update of the same relative-position bin (10 bins).
  * PHi-like unpredictability: ridge map h_j -> h_{j+1} in a 256-d PCA of states, residual energy summed
    over the steps of a span, divided by the mean single-step residual energy.
  * base surprisal: summed bits of the span tokens under the matching -Base model.
  * DTR: fraction of span tokens whose logit-lens argmax settles (stays equal to the final argmax) only at
    or after 85% depth.
  * skip success: same final boxed answer as the original (correct) trace; a span "fails" when the
    skip success rate < 0.5 while the no-deletion control rate >= 0.5.
"""
import glob
import json
import math
import os
import random
import re
import time

import numpy as np

W = "/lustre/fswork/projects/rech/tff/uul94gf"
DS = "/lustre/fsmisc/dataset/HuggingFace_Models"
HFC = f"{W}/fineQComp/.hf_cache/hub"


def _snap(repo):
    s = sorted(glob.glob(f"{HFC}/models--{repo.replace('/', '--')}/snapshots/*/config.json"))
    return os.path.dirname(s[0]) if s else None


MODELS = {
    "qwen3-0.6b": f"{DS}/Qwen/Qwen3-0.6B",
    "qwen3-0.6b-base": f"{DS}/Qwen/Qwen3-0.6B-Base",
    "qwen3-1.7b": f"{DS}/Qwen/Qwen3-1.7B",
    "qwen3-1.7b-base": f"{DS}/Qwen/Qwen3-1.7B-Base",
    "qwen3-4b": f"{DS}/Qwen/Qwen3-4B",
    "qwen3-4b-base": f"{DS}/Qwen/Qwen3-4B-Base",
    "qwen3-8b": _snap("Qwen/Qwen3-8B"),
    "qwen3-8b-base": _snap("Qwen/Qwen3-8B-Base"),
    "qwen3-14b": f"{DS}/Qwen/Qwen3-14B",
    "llama3.1-8b": f"{DS}/meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-8b-base": f"{DS}/meta-llama/Llama-3.1-8B",
    "r1-qwen-1.5b": f"{DS}/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "llama3.2-1b": f"{DS}/meta-llama/Llama-3.2-1B-Instruct",
    "llama3.2-3b": f"{DS}/meta-llama/Llama-3.2-3B-Instruct",
    "qwen2.5-1.5b": f"{DS}/Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": f"{DS}/Qwen/Qwen2.5-3B-Instruct",
}
BASE_OF = {"qwen3-0.6b": "qwen3-0.6b-base", "qwen3-1.7b": "qwen3-1.7b-base", "qwen3-4b": "qwen3-4b-base",
           "qwen3-8b": "qwen3-8b-base", "llama3.1-8b": "llama3.1-8b-base"}

GSM_DIR = f"{HFC}/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main"
MATH500 = f"{HFC}/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
K_ROUTE = 16
SEED = 0


class Clock:
    """Compute budget, counted from process start. Stages poll left()."""

    def __init__(self, minutes=None):
        self.t0 = time.time()
        self.budget = 60 * float(minutes if minutes is not None else os.environ.get("PILOT_BUDGET_MIN", 55))

    def left(self):
        return self.budget - (time.time() - self.t0)

    def used_min(self):
        return (time.time() - self.t0) / 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def jl_write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def jl_read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- data
def load_gsm8k(split="test", n=None, seed=SEED):
    import pandas as pd
    df = pd.read_parquet(f"{GSM_DIR}/{split}-00000-of-00001.parquet")
    rows = [{"id": f"gsm-{split}-{i}", "question": q, "answer": a.split("####")[-1].strip().replace(",", ""),
             "solution": a.split("####")[0].strip(), "src": "gsm8k"} for i, (q, a) in enumerate(zip(df.question, df.answer))]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def load_math500(n=None, seed=SEED, max_level=5):
    rows = []
    for i, r in enumerate(jl_read(MATH500)):
        if int(r.get("level", 1)) <= max_level:
            rows.append({"id": f"math-{i}", "question": r["problem"], "answer": r["answer"], "solution": r["solution"],
                         "src": "math500", "level": r.get("level")})
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


# ---------------------------------------------------------------- answers
def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    d, k = 0, j
    while k < len(text):
        if text[k] == "{":
            d += 1
        elif text[k] == "}":
            d -= 1
            if d == 0:
                return text[j + 1:k]
        k += 1
    return None


def norm_ans(a):
    if a is None:
        return None
    a = str(a).strip()
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\(left|right|!|,|;|\s)", "", a)
    a = a.replace("$", "").replace(" ", "").replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    a = a.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    if re.fullmatch(r"-?[\d,]*\.?\d+", a):
        try:
            x = float(a.replace(",", ""))
            return str(int(x)) if x == int(x) else str(round(x, 6))
        except (ValueError, OverflowError):
            pass
    return a


def extract_answer(text):
    b = last_boxed(text)
    if b is None:
        tail = text.split("</think>")[-1]
        nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
        b = nums[-1] if nums and "</think>" in text else None
    return norm_ans(b)


def same(a, b):
    return a is not None and b is not None and norm_ans(a) == norm_ans(b)


# ---------------------------------------------------------------- CoT text
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\\(\[*-])|\n+")


def split_sentences(text, min_chars=8):
    """Sentences as substrings that concatenate back to `text` exactly (whitespace kept on the left piece)."""
    pieces, last = [], 0
    for m in _SPLIT.finditer(text):
        pieces.append(text[last:m.end()])
        last = m.end()
    if last < len(text):
        pieces.append(text[last:])
    out = []
    for p in pieces:  # merge tiny fragments into the previous sentence
        if out and len(p.strip()) < min_chars:
            out[-1] += p
        else:
            out.append(p)
    return [p for p in out if p.strip()] if out else [text]


STEP_TYPES = ["backtrack", "verify", "plan", "compute", "other"]


def step_type(s):
    t = s.strip().lower()
    if re.match(r"^(wait|hmm|but wait|actually|no,|oh|hold on|alternatively|but )", t):
        return "backtrack"
    if re.search(r"\b(check|verify|confirm|double-check|make sure|sanity)\b", t):
        return "verify"
    if re.match(r"^(let me|let's|first|so i need|i need to|next|now,? (i|we|let)|then i|the problem|we need|okay,? so|to find)", t):
        return "plan"
    if re.search(r"\d\s*[-+*/×=^]\s*\d|=\s*-?\d|\\frac|\\times", t):
        return "compute"
    return "other"


def thinking_of(text):
    """Split a generated completion into (thinking, after). Completion may or may not start with <think>."""
    t = text
    if "<think>" in t:
        t = t.split("<think>", 1)[1]
    if "</think>" not in t:
        return None, None
    th, after = t.split("</think>", 1)
    return th.lstrip("\n"), after


# ---------------------------------------------------------------- prompts
def is_qwen3(model_key):
    return model_key.startswith("qwen3")


def chat_prefix(tok, question, model_key, thinking=True):
    """Prompt string ending right where the model's reasoning text starts."""
    msgs = [{"role": "user", "content": question + SUFFIX}]
    if is_qwen3(model_key):
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return p + ("<think>\n" if thinking else "")
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if model_key.startswith("r1"):
        return p if p.rstrip().endswith("<think>") else p + "<think>\n"
    return p  # plain instruct model: reasoning = whole response


def close_think(model_key):
    return "</think>" if (is_qwen3(model_key) or model_key.startswith("r1")) else None


# ---------------------------------------------------------------- vLLM
def make_llm(model_key, mem=0.55, max_len=6144):
    from vllm import LLM
    return LLM(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=mem, max_model_len=max_len,
               enable_prefix_caching=True, seed=SEED, trust_remote_code=False)


def sp(n=1, temp=0.6, max_tokens=3000, seed=None, stop=None):
    from vllm import SamplingParams
    return SamplingParams(n=n, temperature=temp, top_p=0.95, top_k=20 if temp > 0 else -1, max_tokens=max_tokens,
                          seed=seed, stop=stop, skip_special_tokens=False)


def generate_traces(llm, tok, model_key, problems, clock, max_tokens=3000, reserve_s=1800, chunk=256, n=1, temp=0.6):
    """Thinking traces; keeps problems in order; stops starting new chunks when clock.left() < reserve_s."""
    out = []
    for c in range(0, len(problems), chunk):
        if clock.left() < reserve_s:
            log(f"gen: budget stop after {len(out)} problems")
            break
        batch = problems[c:c + chunk]
        prompts = [chat_prefix(tok, p["question"], model_key) for p in batch]
        res = llm.generate(prompts, sp(n=n, temp=temp, max_tokens=max_tokens), use_tqdm=False)
        for p, pr, r in zip(batch, prompts, res):
            for o in r.outputs:
                text = o.text
                if close_think(model_key):
                    th, after = thinking_of("<think>\n" + text if not text.startswith("<think>") else text)
                else:
                    th, after = text, text
                pred = extract_answer(text if close_think(model_key) is None else (after or ""))
                out.append({**p, "model": model_key, "prompt": pr, "completion": text, "thinking": th, "after": after,
                            "pred": pred, "correct": same(pred, p["answer"]), "n_tokens": len(o.token_ids),
                            "finished": o.finish_reason == "stop"})
        log(f"gen: {len(out)} traces, acc={np.mean([o['correct'] for o in out]):.3f}, {clock.used_min():.1f} min")
    return out


# ---------------------------------------------------------------- skip test
def make_spans(traces, ks=(1, 2, 4, 8), per_trace=4, min_sent=10, seed=SEED):
    rng = random.Random(seed)
    spans = []
    for ti, t in enumerate(traces):
        s = t["sents"]
        n = len(s)
        if n < min_sent:
            continue
        cand = [k for k in ks if n - k - 2 >= 2]
        for _ in range(per_trace):
            if not cand:
                break
            k = rng.choice(cand)
            i = rng.randint(1, n - k - 2)  # keep s[0:i], delete s[i:i+k], keep landing s[i+k]
            spans.append({"trace": ti, "i": i, "k": k})
    return spans


def make_preanswer_spans(traces, ks=(1, 2, 3, 4, 6, 8, 12, 16)):
    """Spans ending at the first sentence that states the final answer: delete the k sentences before it."""
    spans = []
    for ti, t in enumerate(traces):
        a_ = norm_ans(t["pred"])
        if not a_:
            continue
        hit = None
        pat = re.compile(r"(?<![\d.])" + re.escape(a_) + r"(?![\d])")
        n = len(t["sents"])
        for j, x in enumerate(t["sents"]):
            if j < 0.3 * n:
                continue
            xs = x.replace(",", "").replace(" ", "")
            if pat.search(xs) or (last_boxed(x) is not None and same(last_boxed(x), a_)):
                hit = j
                break
        if hit is None or hit < 2:
            continue
        for k in ks:
            if hit - k >= 1:
                spans.append({"trace": ti, "i": hit - k, "k": k, "anchor": hit, "mode": "forced"})
    return spans


FORCE_THINK = "\n</think>\n\nThe final answer is $\\boxed{"
FORCE_PLAIN = "\n\nThe final answer is $\\boxed{"
FORCE = FORCE_THINK


def force_suffix(model_key=None):
    return FORCE_PLAIN if (model_key and close_think(model_key) is None) else FORCE_THINK


def run_forced(llm, traces, spans, N=4):
    """Skip = prompt + s[:i] + forced answer; control = prompt + s[:anchor] + forced answer."""
    jobs = []
    for si, sp_ in enumerate(spans):
        t = traces[sp_["trace"]]
        suf = force_suffix(t.get("model"))
        jobs.append((si, "skip", t["prompt"] + "".join(t["sents"][:sp_["i"]]) + suf))
        jobs.append((si, "ctrl", t["prompt"] + "".join(t["sents"][:sp_["anchor"]]) + suf))
    res = llm.generate([j[2] for j in jobs], sp(n=N, max_tokens=40), use_tqdm=False)
    for (si, kind, _), r in zip(jobs, res):
        ref = traces[spans[si]["trace"]]["pred"]
        ok = [same(last_boxed("\\boxed{" + o.text), ref) for o in r.outputs]
        spans[si][f"{kind}_rate"] = float(np.mean(ok))
    return spans


def answer_of_continuation(text, model_key):
    if close_think(model_key) is None:
        return extract_answer(text)
    return extract_answer(text.split("</think>")[-1]) if "</think>" in text else None


def run_skips(llm, traces, spans, model_key, N=4, max_tokens=1536, clock=None, reserve_s=1200, chunk=512,
              with_control=True):
    """Fills span['skip_rate'], span['ctrl_rate']. Continuations stop at max_tokens (no answer = failure)."""
    jobs = []
    for si, sp_ in enumerate(spans):
        t = traces[sp_["trace"]]
        s, i, k = t["sents"], sp_["i"], sp_["k"]
        jobs.append((si, "skip", t["prompt"] + "".join(s[:i]) + s[i + k]))
        if with_control:
            jobs.append((si, "ctrl", t["prompt"] + "".join(s[:i + k + 1])))
    done = 0
    for c in range(0, len(jobs), chunk):
        if clock is not None and clock.left() < reserve_s:
            log(f"skips: budget stop at {c}/{len(jobs)} jobs")
            break
        part = jobs[c:c + chunk]
        res = llm.generate([j[2] for j in part], sp(n=N, max_tokens=max_tokens), use_tqdm=False)
        for (si, kind, _), r in zip(part, res):
            ref = traces[spans[si]["trace"]]["pred"]
            ok = [same(answer_of_continuation(o.text, model_key), ref) for o in r.outputs]
            spans[si][f"{kind}_rate"] = float(np.mean(ok))
        done = c + len(part)
        if clock is not None:
            log(f"skips: {done}/{len(jobs)} jobs, {clock.used_min():.1f} min")
    return [s for s in spans if "skip_rate" in s and (not with_control or "ctrl_rate" in s)]


# ---------------------------------------------------------------- HF states
def load_hf(model_key, dtype="bfloat16", device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    m = AutoModelForCausalLM.from_pretrained(MODELS[model_key], torch_dtype=getattr(torch, dtype), device_map=device,
                                             attn_implementation="sdpa")
    m.eval()
    return tok, m


def n_layers(model):
    return model.config.num_hidden_layers


def mid_layer(model):
    return int(round(0.5 * n_layers(model)))


def boundary_index(tok, prompt, sents):
    """Token index of the last token of the prompt and of each sentence. Returns (input_ids, idx list len n+1)."""
    text = prompt + "".join(sents)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ends = np.array([e for _, e in enc["offset_mapping"]])
    cuts = np.cumsum([len(prompt)] + [len(s) for s in sents])
    idx = []
    for c in cuts:
        j = int(np.searchsorted(ends, c, side="right") - 1)
        idx.append(max(j, 0))
    return enc["input_ids"], idx, ends, cuts


def trace_states(model, tok, prompt, sents, layers, want_dtr=False, max_tokens=7000):
    """Returns dict with 'states' {layer: [n+1, d] float32}, 'idx', 'ids', optionally per-token settle depth."""
    import torch
    ids, idx, ends, cuts = boundary_index(tok, prompt, sents)
    if len(ids) > max_tokens:
        return None
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        out = model(x, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    res = {"idx": idx, "ids": ids, "states": {l: hs[l][0, idx].float().cpu().numpy() for l in layers}}
    if want_dtr:
        L = len(hs) - 1
        final = out.logits[0].argmax(-1)
        settle = torch.full_like(final, 0)
        still = torch.ones_like(final, dtype=torch.bool)
        norm = model.model.norm
        head = model.lm_head
        lo = L // 2
        for l in range(L - 1, lo - 1, -1):  # walk down; settle = first layer from top where agreement breaks + 1
            arg = torch.cat([head(norm(hs[l][0, a:a + 1024])).argmax(-1) for a in range(0, len(ids), 1024)])
            agree = (arg == final) & still
            settle = torch.where(still & ~agree, torch.full_like(settle, l + 1), settle)
            still = agree
        settle = torch.where(still, torch.full_like(settle, lo), settle)
        res["settle_frac"] = (settle.float() / L).cpu().numpy()
    del out, hs
    return res


def token_nll_bits(model, ids):
    import torch
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        lp = torch.log_softmax(model(x, use_cache=False).logits[0, :-1].float(), -1)
    nll = -lp.gather(1, x[0, 1:, None])[:, 0] / math.log(2)
    return np.concatenate([[0.0], nll.cpu().numpy()])  # nll[t] = bits of token t given < t


# ---------------------------------------------------------------- route geometry
class Route:
    def __init__(self, updates, positions=None, k=K_ROUTE, n_bins=10, states=None, next_states=None, scale_dims=True):
        U_raw = np.asarray(updates, np.float64)
        # Per-dim RMS scaling suppresses massive-activation dims while staying linear for k-step sums.
        self.dim_scale = (np.sqrt((U_raw ** 2).mean(0)) + 1e-6) if scale_dims else np.ones(U_raw.shape[1], np.float64)
        U = U_raw / self.dim_scale
        self.scale = np.sqrt((U ** 2).sum(1).mean())
        self.mean = U.mean(0)
        Uc = U - self.mean
        M = Uc.T @ Uc / len(Uc)
        ev, evec = np.linalg.eigh(M)
        o = np.argsort(ev)[::-1]
        self.ev, self.evec = np.clip(ev[o], 0.0, None), evec[:, o]
        self.k = k
        self.V = self.evec[:, :k]
        self.bin_mean = None
        if positions is not None:
            pos = np.asarray(positions)
            b = np.minimum((pos * n_bins).astype(int), n_bins - 1)
            self.bin_mean = np.stack([U[b == j].mean(0) if (b == j).any() else self.mean for j in range(n_bins)])
            self.n_bins = n_bins
        cum = np.cumsum(self.ev) / (self.ev.sum() + 1e-12)
        self.r90 = int(np.searchsorted(cum, 0.9) + 1)
        self.phi = None
        if states is not None:
            S, T = np.asarray(states, np.float64), np.asarray(next_states, np.float64)
            self.smu = S.mean(0)
            self.ssd = S.std(0) + 1e-6
            Sn, Tn = (S - self.smu) / self.ssd, (T - self.smu) / self.ssd
            _, _, vt = np.linalg.svd(Sn, full_matrices=False)
            self.P = vt[:256].T
            A, B = Sn @ self.P, Tn @ self.P
            lam = 1e-2 * np.trace(A.T @ A) / A.shape[1]
            self.phi = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
            self.phi_res = ((A @ self.phi - B) ** 2).sum(1).mean()
        offs = np.array([self.off_route(u) for u in U_raw[:5000]])
        self.off_mu, self.off_sd = offs.mean(), offs.std() + 1e-9

    def _norm(self, v, k_steps=1):
        vs = np.asarray(v, np.float64) / self.dim_scale
        return vs - k_steps * self.mean

    def off_route(self, v, k_steps=1):
        vc = self._norm(v, k_steps=k_steps)
        n = (vc ** 2).sum()
        return float(1 - ((self.V.T @ vc) ** 2).sum() / n) if n > 0 else 0.0

    def off_route_energy(self, v, k_steps=1):
        """Magnitude-preserving off-route energy, normalized by mean single-step energy."""
        vc = self._norm(v, k_steps=k_steps)
        perp = max(0.0, (vc ** 2).sum() - ((self.V.T @ vc) ** 2).sum())
        return float(perp / (self.scale ** 2 + 1e-12))

    def off_route_z(self, v, k_steps=1):
        return (self.off_route(v, k_steps=k_steps) - self.off_mu) / self.off_sd

    def curvature(self, v, pos=None):
        vs = np.asarray(v, np.float64) / self.dim_scale
        ref = self.mean if (pos is None or self.bin_mean is None) else self.bin_mean[min(int(pos * self.n_bins), self.n_bins - 1)]
        c = np.dot(vs, ref) / (np.linalg.norm(vs) * np.linalg.norm(ref) + 1e-12)
        return float(np.degrees(np.arccos(np.clip(c, -1, 1))))

    def tail_share(self, v, r=None, k_steps=1):
        r = r or self.r90
        p = (self.evec.T @ self._norm(v, k_steps=k_steps)) ** 2
        return float(p[r:].sum() / (p.sum() + 1e-12))

    def expected_tail(self, r=None):
        r = r or self.r90
        return float(self.ev[r:].sum() / (self.ev.sum() + 1e-12))

    def phi_err(self, h_prev, h_next):
        a = ((np.asarray(h_prev, np.float64) - self.smu) / self.ssd) @ self.P
        b = ((np.asarray(h_next, np.float64) - self.smu) / self.ssd) @ self.P
        return float(((a @ self.phi - b) ** 2).sum() / self.phi_res)


def updates_of(states):
    return np.diff(states, axis=0)


def fit_route(state_list, k=K_ROUTE):
    U, P, S, T = [], [], [], []
    for st in state_list:
        u = updates_of(st)
        n = len(u)
        U.append(u)
        P.append((np.arange(n) + 0.5) / n)
        S.append(st[:-1])
        T.append(st[1:])
    return Route(np.concatenate(U), np.concatenate(P), k=k, states=np.concatenate(S), next_states=np.concatenate(T))


def participation_ratio(X):
    X = np.asarray(X, np.float64)
    X = X - X.mean(0)
    ev = np.linalg.eigvalsh(X.T @ X / len(X))
    ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def twonn_id(X, n=4000, seed=SEED):
    """Facco et al. TwoNN intrinsic dimension."""
    import torch
    X = np.asarray(X, np.float32)
    if len(X) > n:
        X = X[np.random.default_rng(seed).choice(len(X), n, replace=False)]
    t = torch.tensor(X, device="cuda" if torch.cuda.is_available() else "cpu")
    d = torch.cdist(t, t)
    d.fill_diagonal_(float("inf"))
    r = torch.topk(d, 2, largest=False).values.cpu().numpy()
    mu = r[:, 1] / np.maximum(r[:, 0], 1e-12)
    mu = mu[np.isfinite(mu) & (mu > 1)]
    return float(len(mu) / np.log(mu).sum())


def span_features(st, sp_, route, n_sent, base_bits=None, settle=None, idx=None, deep_thr=0.85):
    """Features of deleting sentences i..i+k-1 (0-indexed), i.e. jump h_i -> h_{i+k}."""
    i, k = sp_["i"], sp_["k"]
    d = st[i + k] - st[i]
    steps = [st[j + 1] - st[j] for j in range(i, i + k)]
    phi_sum = float(sum(route.phi_err(st[j], st[j + 1]) for j in range(i, i + k)))
    f = {"k": k, "off_route": route.off_route(d, k_steps=k), "off_route_z": route.off_route_z(d, k_steps=k),
         "off_route_energy": route.off_route_energy(d, k_steps=k),
         "off_route_sum": float(sum(route.off_route_energy(u) for u in steps)),
         "off_route_steps": float(np.mean([route.off_route(u) for u in steps])),
         "curvature": route.curvature(d, (i + 0.5 * k) / n_sent),
         "phi": phi_sum, "phi_mean": phi_sum / max(k, 1),
         "tail_share": route.tail_share(d, k_steps=k),
         "tail_ratio": route.tail_share(d, k_steps=k) / route.expected_tail(),
         "jump_norm": float(np.linalg.norm(route._norm(d, k_steps=k)) / route.scale)}
    if idx is not None:
        a, b = idx[i] + 1, idx[i + k] + 1
        f["n_tokens"] = int(b - a)
        if base_bits is not None:
            f["surprisal"] = float(base_bits[a:b].sum())
            f["surprisal_per_tok"] = float(base_bits[a:b].mean()) if b > a else 0.0
        if settle is not None:
            f["dtr"] = float((settle[a:b] >= deep_thr).mean()) if b > a else 0.0
    return f


def cv_auroc(X, y, folds=5, seed=SEED, groups=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.asarray(X, float).reshape(len(y), -1), np.asarray(y, int)
    if y.sum() < folds or (1 - y).sum() < folds:
        return float("nan")
    if groups is not None:
        g = np.asarray(groups)
        if len(np.unique(g)) < folds:
            return float("nan")
        splits = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, g))
    else:
        splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    p = np.zeros(len(y))
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            return float("nan")
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def boot_ci(fn, n, B=300, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    vals = [v for v in vals if np.isfinite(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def threshold50(x, fail, n_boot=200):
    """x where P(fail) = 0.5 under a 1-d logistic fit; nan if slope <= 0."""
    from sklearn.linear_model import LogisticRegression
    x, fail = np.asarray(x, float), np.asarray(fail, int)
    if fail.sum() < 3 or (1 - fail).sum() < 3:
        return float("nan")
    clf = LogisticRegression(C=1e4, max_iter=5000).fit(x[:, None], fail)
    b0, b1 = clf.intercept_[0], clf.coef_[0, 0]
    return float(-b0 / b1) if b1 > 0 else float("nan")
