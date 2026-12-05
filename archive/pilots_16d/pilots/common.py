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

# READING GUIDE (added for a reader who knows programming but not PyTorch / vLLM)
# The CoT project asks: when a reasoning model writes a chain of thought, can some sentences be
# skipped, and can the model's internal geometry tell us which ones?
# Vocabulary:
#   trace          one reasoning attempt: the text between <think> and </think>, split into
#   sentences.
#   hidden state   the vector of numbers inside the model at one layer and one token. We read it at
#   the LAST token of each sentence, at the middle layer.
#   update u_j     how the state changes from sentence j-1 to sentence j (a vector difference).
#   route          the few directions (top-16 principal components) in which updates usually point.
#   Think of habitual paths through state space.
#   off-route energy  the fraction of a jump that points OUTSIDE those habitual directions. Big =
#   the jump is unusual for this model.
#   span, k        a run of k consecutive sentences we try to delete; the model must then continue
#   as if they were never written.
#   skip failure   deleting the span makes the final answer wrong (skip success rate < 0.5) while a
#   control with no deletion still works (>= 0.5).
#   AUROC          how well a number ranks failures above successes: 0.5 = coin flip, 1.0 = perfect.
#   vLLM           a fast text-generation engine (used for sampling thousands of continuations). HF
#   = HuggingFace transformers (used when we need hidden states).
#   bf16           16-bit numbers that halve memory; fine for inference.
# Pipeline: skip_stage.py gen (sample traces and skip tests with vLLM) -> skip_stage.py feat (hidden
# states + route features with HF) -> analyze_skip.py (which feature predicts failure?).
# This file holds everything those scripts share.
import glob
import json
import math
import os
import random
import re
import time

import numpy as np

# Cluster paths (Jean-Zay supercomputer): work directory, shared model store, local HuggingFace
# cache. They only exist on the cluster.
W = "/lustre/fswork/projects/rech/tff/uul94gf"
DS = "/lustre/fsmisc/dataset/HuggingFace_Models"
HFC = f"{W}/fineQComp/.hf_cache/hub"


# Find a model's folder inside the HuggingFace cache (the newest snapshot that has a config.json);
# None if not downloaded.
def _snap(repo):
    s = sorted(glob.glob(f"{HFC}/models--{repo.replace('/', '--')}/snapshots/*/config.json"))
    return os.path.dirname(s[0]) if s else None


# Short model name -> folder on disk. '-base' = the pre-RL base model of the same size; others are
# the instruct / reasoning versions.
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
# Which base model belongs to which reasoning model. Used to measure how surprising a text is to the
# model before RL.
BASE_OF = {"qwen3-0.6b": "qwen3-0.6b-base", "qwen3-1.7b": "qwen3-1.7b-base", "qwen3-4b": "qwen3-4b-base",
           "qwen3-8b": "qwen3-8b-base", "llama3.1-8b": "llama3.1-8b-base"}

# Local copies of the two math benchmarks: GSM8K (grade-school word problems) and MATH-500 (harder
# competition problems).
GSM_DIR = f"{HFC}/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main"
MATH500 = f"{HFC}/datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"

# Appended to every question: asks for step-by-step reasoning and a final answer in \boxed{...},
# which we can parse.
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
# Number of route directions kept (16).
K_ROUTE = 16
# Fixed seed for all random choices: results are reproducible.
SEED = 0


# A time budget for a cluster job. Stages ask `left()` and stop politely before the job's time
# limit.
class Clock:
    """Compute budget, counted from process start. Stages poll left()."""

    def __init__(self, minutes=None):
        self.t0 = time.time()
        self.budget = 60 * float(minutes if minutes is not None else os.environ.get("PILOT_BUDGET_MIN", 55))

    def left(self):
        return self.budget - (time.time() - self.t0)

    def used_min(self):
        return (time.time() - self.t0) / 60


# print with a timestamp, flushed immediately so it shows up in the Slurm log.
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Save a Python object as JSON; numpy numbers are converted by `default=` (`.item()` turns a numpy
# scalar into a plain number).
def dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# Write a list of dicts as .jsonl: one JSON object per line (easy to append to and stream).
def jl_write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# Read a .jsonl file back into a list of dicts.
def jl_read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- data
# Load GSM8K as dicts with id, question and the numeric answer (the text after '####'), shuffled
# with a fixed seed.
def load_gsm8k(split="test", n=None, seed=SEED):
    import pandas as pd
    df = pd.read_parquet(f"{GSM_DIR}/{split}-00000-of-00001.parquet")
    rows = [{"id": f"gsm-{split}-{i}", "question": q, "answer": a.split("####")[-1].strip().replace(",", ""),
             "solution": a.split("####")[0].strip(), "src": "gsm8k"} for i, (q, a) in enumerate(zip(df.question, df.answer))]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


# Load MATH-500; `max_level` keeps only problems up to a difficulty level (1-5).
def load_math500(n=None, seed=SEED, max_level=5):
    rows = []
    for i, r in enumerate(jl_read(MATH500)):
        if int(r.get("level", 1)) <= max_level:
            rows.append({"id": f"math-{i}", "question": r["problem"], "answer": r["answer"], "solution": r["solution"],
                         "src": "math500", "level": r.get("level")})
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


# ---------------------------------------------------------------- answers
# Return the text inside the LAST \boxed{...} of a string. Walks the characters counting nested
# braces so \boxed{\frac{1}{2}} is returned whole.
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


# Normalise an answer so equal answers compare equal: strip LaTeX wrappers, spaces, % and degree
# signs, and turn '3.0' into '3'.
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


# The model's final answer: the last \boxed{}, or failing that the last number after </think>.
def extract_answer(text):
    b = last_boxed(text)
    if b is None:
        tail = text.split("</think>")[-1]
        nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
        b = nums[-1] if nums and "</think>" in text else None
    return norm_ans(b)


# True only if both answers exist and match after normalisation.
def same(a, b):
    return a is not None and b is not None and norm_ans(a) == norm_ans(b)


# ---------------------------------------------------------------- CoT text
# Regular expression marking a sentence break: after . ! ? followed by space and a
# capital/digit/symbol, or at any newline.
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\\(\[*-])|\n+")


# Cut text into sentences so that joining them gives back the ORIGINAL text exactly (needed to
# rebuild prompts with sentences deleted).
# Sampling settings: temperature 0.6 (some randomness), top_p/top_k (only consider the most likely
# tokens), stop after max_tokens.
def split_sentences(text, min_chars=8):
    """Sentences as substrings that concatenate back to `text` exactly (whitespace kept on the left piece)."""
    # First cut at every sentence break.
    pieces, last = [], 0
    for m in _SPLIT.finditer(text):
        pieces.append(text[last:m.end()])
        last = m.end()
    if last < len(text):
        pieces.append(text[last:])
    out = []
    # Glue fragments shorter than min_chars onto the previous sentence.
    for p in pieces:  # merge tiny fragments into the previous sentence
        if out and len(p.strip()) < min_chars:
            out[-1] += p
        else:
            out.append(p)
    return [p for p in out if p.strip()] if out else [text]


# Rough categories of reasoning steps.
STEP_TYPES = ["backtrack", "verify", "plan", "compute", "other"]


# Label a sentence by simple pattern matching: backtrack ('wait', 'hmm'), verify, plan, compute
# (contains arithmetic) or other. Rough, but good enough for grouping.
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


# Split a generation into the part inside <think>...</think> and the answer after it; None if the
# thinking never closed.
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
# Qwen3 models have a built-in thinking mode switched on in the chat template.
def is_qwen3(model_key):
    return model_key.startswith("qwen3")


# The prompt text up to the exact point where the model starts reasoning. The chat template wraps
# the question in the model's expected dialogue format.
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


# The string that ends the reasoning for models that have one; None for plain instruct models.
def close_think(model_key):
    return "</think>" if (is_qwen3(model_key) or model_key.startswith("r1")) else None


# ---------------------------------------------------------------- vLLM
# Start a vLLM engine. `gpu_memory_utilization` = share of GPU memory it may use; prefix caching
# reuses work on shared prompt beginnings (our skip prompts share long prefixes).
def make_llm(model_key, mem=0.55, max_len=6144):
    from vllm import LLM
    return LLM(model=MODELS[model_key], dtype="bfloat16", gpu_memory_utilization=mem, max_model_len=max_len,
               enable_prefix_caching=True, seed=SEED, trust_remote_code=False)


def sp(n=1, temp=0.6, max_tokens=3000, seed=None, stop=None):
    from vllm import SamplingParams
    return SamplingParams(n=n, temperature=temp, top_p=0.95, top_k=20 if temp > 0 else -1, max_tokens=max_tokens,
                          seed=seed, stop=stop, skip_special_tokens=False)


# Sample one reasoning trace per problem in chunks, grade it against the true answer, and stop early
# if the time budget runs low.
def generate_traces(llm, tok, model_key, problems, clock, max_tokens=3000, reserve_s=1800, chunk=256, n=1, temp=0.6):
    """Thinking traces; keeps problems in order; stops starting new chunks when clock.left() < reserve_s."""
    # Each result is a dict holding the problem plus the model's completion, thinking text,
    # predicted answer, and a `correct` flag.
    out = []
    # Process 256 problems at a time.
    for c in range(0, len(problems), chunk):
        if clock.left() < reserve_s:
            log(f"gen: budget stop after {len(out)} problems")
            break
        batch = problems[c:c + chunk]
        # Build the prompts.
        prompts = [chat_prefix(tok, p["question"], model_key) for p in batch]
        # One batched call: the engine runs all prompts in parallel on the GPU.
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
# Choose which sentences to delete. For each trace pick `per_trace` random spans: a start i and a
# length k from {1,2,4,8}.
def make_spans(traces, ks=(1, 2, 4, 8), per_trace=4, min_sent=10, seed=SEED):
    # Local random generator with a fixed seed.
    rng = random.Random(seed)
    spans = []
    for ti, t in enumerate(traces):
        s = t["sents"]
        # Number of sentences in this trace.
        n = len(s)
        if n < min_sent:
            continue
        # Only lengths that leave at least 2 sentences before the span and 2 after it.
        cand = [k for k in ks if n - k - 2 >= 2]
        for _ in range(per_trace):
            if not cand:
                break
            k = rng.choice(cand)
            # Start sentence of the span; the sentences before it are kept, the next k are removed,
            # and the model continues from the sentence after the span (the 'landing' sentence).
            i = rng.randint(1, n - k - 2)  # keep s[0:i], delete s[i:i+k], keep landing s[i+k]
            spans.append({"trace": ti, "i": i, "k": k})
    return spans


# Spans that end at the first sentence stating the final answer: deleting the k sentences just
# before the answer is revealed.
def make_preanswer_spans(traces, ks=(1, 2, 3, 4, 6, 8, 12, 16)):
    """Spans ending at the first sentence that states the final answer: delete the k sentences before it."""
    spans = []
    for ti, t in enumerate(traces):
        a_ = norm_ans(t["pred"])
        if not a_:
            continue
        hit = None
        # Matches the answer as a whole number (not part of a longer number).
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


# Text appended to force the model to answer right away: close the thinking and write the boxed
# answer.
FORCE_THINK = "\n</think>\n\nThe final answer is $\\boxed{"
FORCE_PLAIN = "\n\nThe final answer is $\\boxed{"
FORCE = FORCE_THINK


# Pick the suffix that fits the model type.
def force_suffix(model_key=None):
    return FORCE_PLAIN if (model_key and close_think(model_key) is None) else FORCE_THINK


# Forced-answer test: after the prefix with the span deleted (skip) or kept (control), make the
# model answer immediately and check if it is right.
def run_forced(llm, traces, spans, N=4):
    """Skip = prompt + s[:i] + forced answer; control = prompt + s[:anchor] + forced answer."""
    # One job per (span, condition).
    jobs = []
    for si, sp_ in enumerate(spans):
        t = traces[sp_["trace"]]
        suf = force_suffix(t.get("model"))
        # Forced skip: the prompt plus the sentences before the span, then the forced answer suffix.
        jobs.append((si, "skip", t["prompt"] + "".join(t["sents"][:sp_["i"]]) + suf))
        # Forced control: everything up to the sentence that states the answer is kept.
        jobs.append((si, "ctrl", t["prompt"] + "".join(t["sents"][:sp_["anchor"]]) + suf))
    # Sample N=4 answers per job; 40 tokens is enough for a boxed answer.
    res = llm.generate([j[2] for j in jobs], sp(n=N, max_tokens=40), use_tqdm=False)
    for (si, kind, _), r in zip(jobs, res):
        ref = traces[spans[si]["trace"]]["pred"]
        ok = [same(last_boxed("\\boxed{" + o.text), ref) for o in r.outputs]
        spans[si][f"{kind}_rate"] = float(np.mean(ok))
    return spans


# Extract the answer from a continuation, for reasoning models only from the text after </think>.
def answer_of_continuation(text, model_key):
    if close_think(model_key) is None:
        return extract_answer(text)
    return extract_answer(text.split("</think>")[-1]) if "</think>" in text else None


# The skip test. For every span: SKIP = prompt + sentences before the span + the landing sentence
# (span removed), then let the model continue and check whether it still reaches the original
# answer. CONTROL = the same prompt with nothing removed.
def run_skips(llm, traces, spans, model_key, N=4, max_tokens=1536, clock=None, reserve_s=1200, chunk=512,
              with_control=True):
    """Fills span['skip_rate'], span['ctrl_rate']. Continuations stop at max_tokens (no answer = failure)."""
    # Job list: skip prompt and control prompt for each span.
    jobs = []
    for si, sp_ in enumerate(spans):
        t = traces[sp_["trace"]]
        s, i, k = t["sents"], sp_["i"], sp_["k"]
        # Skip prompt: s[:i] then s[i+k], i.e. sentences i..i+k-1 are gone.
        jobs.append((si, "skip", t["prompt"] + "".join(s[:i]) + s[i + k]))
        if with_control:
            # Control prompt: everything up to and including the span, nothing deleted.
            jobs.append((si, "ctrl", t["prompt"] + "".join(s[:i + k + 1])))
    done = 0
    # Run in chunks so the clock can stop us cleanly.
    for c in range(0, len(jobs), chunk):
        if clock is not None and clock.left() < reserve_s:
            log(f"skips: budget stop at {c}/{len(jobs)} jobs")
            break
        part = jobs[c:c + chunk]
        res = llm.generate([j[2] for j in part], sp(n=N, max_tokens=max_tokens), use_tqdm=False)
        for (si, kind, _), r in zip(part, res):
            ref = traces[spans[si]["trace"]]["pred"]
            # Each sampled continuation is correct if its answer equals the original trace's answer.
            ok = [same(answer_of_continuation(o.text, model_key), ref) for o in r.outputs]
            # Store the success rate over the N samples (e.g. 0.75).
            spans[si][f"{kind}_rate"] = float(np.mean(ok))
        done = c + len(part)
        if clock is not None:
            log(f"skips: {done}/{len(jobs)} jobs, {clock.used_min():.1f} min")
    # Keep only fully scored spans.
    return [s for s in spans if "skip_rate" in s and (not with_control or "ctrl_rate" in s)]


# ---------------------------------------------------------------- HF states
# Load a HuggingFace model on the GPU with the efficient attention implementation (`sdpa`);
# `m.eval()` turns off training-only behaviour such as dropout.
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


# The layer halfway through the network: our standard layer for reading hidden states.
def mid_layer(model):
    return int(round(0.5 * n_layers(model)))


# Find, for each sentence end, the position (token index) of its last token. The tokenizer reports
# each token's character span (offset mapping); we search for the token that covers each sentence's
# end character.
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


# One forward pass through the model over prompt + all sentences; return the hidden state at each
# sentence end for the requested layers.
def trace_states(model, tok, prompt, sents, layers, want_dtr=False, max_tokens=7000):
    """Returns dict with 'states' {layer: [n+1, d] float32}, 'idx', 'ids', optionally per-token settle depth."""
    import torch
    ids, idx, ends, cuts = boundary_index(tok, prompt, sents)
    if len(ids) > max_tokens:
        return None
    # Token ids as a tensor on the GPU.
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        # Run the model once and keep ALL layers' hidden states.
        out = model(x, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    # The states at the sentence-end tokens, converted to numpy.
    res = {"idx": idx, "ids": ids, "states": {l: hs[l][0, idx].float().cpu().numpy() for l in layers}}
    # Optional 'deep thinking ratio' feature: for each token, at which layer does the model's top
    # guess stop changing? We decode each layer's state through the output head (the 'logit lens')
    # and walk down from the top layer until the guess changes.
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


# How surprising is each token to a model: -log2 of its probability, in bits. Used with the BASE
# model to measure how unexpected a text is before RL.
def token_nll_bits(model, ids):
    import torch
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        lp = torch.log_softmax(model(x, use_cache=False).logits[0, :-1].float(), -1)
    nll = -lp.gather(1, x[0, 1:, None])[:, 0] / math.log(2)
    return np.concatenate([[0.0], nll.cpu().numpy()])  # nll[t] = bits of token t given < t


# ---------------------------------------------------------------- route geometry
# The 'route': principal directions of one model's sentence-to-sentence state updates, fit on a
# held-out set of traces. Provides several scores for how unusual a jump is.
class Route:
    def __init__(self, updates, positions=None, k=K_ROUTE, n_bins=10, states=None, next_states=None, scale_dims=True):
        # All single-step updates stacked into a matrix [number of updates, hidden size].
        U_raw = np.asarray(updates, np.float64)
        # Per-dim RMS scaling suppresses massive-activation dims while staying linear for k-step sums.
        # A few dimensions have huge values in every state ('massive activations'). Dividing each
        # dimension by its RMS stops them from dominating; scaling is linear, so a k-step jump still
        # equals the sum of k scaled steps.
        self.dim_scale = (np.sqrt((U_raw ** 2).mean(0)) + 1e-6) if scale_dims else np.ones(U_raw.shape[1], np.float64)
        # Scaled updates.
        U = U_raw / self.dim_scale
        # Typical length of one scaled update, used to normalise energies.
        self.scale = np.sqrt((U ** 2).sum(1).mean())
        # Average update (the model's average direction of travel).
        self.mean = U.mean(0)
        # Centre the updates.
        Uc = U - self.mean
        # Covariance-like matrix of the updates (hidden x hidden).
        M = Uc.T @ Uc / len(Uc)
        # Eigen-decomposition: eigenvectors are the principal directions, eigenvalues how much the
        # updates vary along each. `eigh` is for symmetric matrices.
        ev, evec = np.linalg.eigh(M)
        # Order from largest to smallest eigenvalue.
        o = np.argsort(ev)[::-1]
        # Sorted eigenvalues (negative rounding noise clipped to 0) and eigenvectors.
        self.ev, self.evec = np.clip(ev[o], 0.0, None), evec[:, o]
        self.k = k
        # The route: the top-k eigenvectors as columns.
        self.V = self.evec[:, :k]
        # Optional: the average update in each of 10 bins of relative position in the trace (early
        # vs late reasoning), used for the curvature feature.
        self.bin_mean = None
        if positions is not None:
            pos = np.asarray(positions)
            b = np.minimum((pos * n_bins).astype(int), n_bins - 1)
            self.bin_mean = np.stack([U[b == j].mean(0) if (b == j).any() else self.mean for j in range(n_bins)])
            self.n_bins = n_bins
        # Share of total variance covered by the first r directions.
        cum = np.cumsum(self.ev) / (self.ev.sum() + 1e-12)
        # How many directions are needed to cover 90% of the variance.
        self.r90 = int(np.searchsorted(cum, 0.9) + 1)
        # Optional 'PHi-like' predictor: how unpredictable is the next state from the current one?
        self.phi = None
        if states is not None:
            S, T = np.asarray(states, np.float64), np.asarray(next_states, np.float64)
            self.smu = S.mean(0)
            self.ssd = S.std(0) + 1e-6
            Sn, Tn = (S - self.smu) / self.ssd, (T - self.smu) / self.ssd
            # PCA by singular value decomposition: keep 256 directions.
            _, _, vt = np.linalg.svd(Sn, full_matrices=False)
            self.P = vt[:256].T
            A, B = Sn @ self.P, Tn @ self.P
            # Ridge penalty (a small stabiliser added when solving the linear regression).
            lam = 1e-2 * np.trace(A.T @ A) / A.shape[1]
            # Closed-form ridge regression: a linear map from the current state to the next one, in
            # 256-d.
            self.phi = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
            # Mean squared error of that map on the fit data; later errors are divided by it.
            self.phi_res = ((A @ self.phi - B) ** 2).sum(1).mean()
        # Off-route scores of 5,000 fit updates, to learn what 'normal' looks like (mean and SD for
        # z-scores).
        offs = np.array([self.off_route(u) for u in U_raw[:5000]])
        self.off_mu, self.off_sd = offs.mean(), offs.std() + 1e-9

    # Scale a jump by the per-dimension RMS and subtract the average jump (k_steps times for a
    # k-sentence jump).
    def _norm(self, v, k_steps=1):
        vs = np.asarray(v, np.float64) / self.dim_scale
        return vs - k_steps * self.mean

    # Off-route fraction = 1 - ||V^T v||^2 / ||v||^2: the share of the jump's squared length lying
    # outside the route subspace. 0 = fully on-route, 1 = entirely off.
    def off_route(self, v, k_steps=1):
        vc = self._norm(v, k_steps=k_steps)
        n = (vc ** 2).sum()
        return float(1 - ((self.V.T @ vc) ** 2).sum() / n) if n > 0 else 0.0

    # Like off_route but in absolute units (squared length outside the route, relative to a typical
    # single step), so bigger jumps score higher.
    def off_route_energy(self, v, k_steps=1):
        """Magnitude-preserving off-route energy, normalized by mean single-step energy."""
        vc = self._norm(v, k_steps=k_steps)
        perp = max(0.0, (vc ** 2).sum() - ((self.V.T @ vc) ** 2).sum())
        return float(perp / (self.scale ** 2 + 1e-12))

    # Off-route fraction as a z-score against the fit updates.
    def off_route_z(self, v, k_steps=1):
        return (self.off_route(v, k_steps=k_steps) - self.off_mu) / self.off_sd

    # Angle in degrees between the jump and the average update at that point of the trace. 90 deg =
    # unrelated to the usual direction.
    def curvature(self, v, pos=None):
        vs = np.asarray(v, np.float64) / self.dim_scale
        ref = self.mean if (pos is None or self.bin_mean is None) else self.bin_mean[min(int(pos * self.n_bins), self.n_bins - 1)]
        c = np.dot(vs, ref) / (np.linalg.norm(vs) * np.linalg.norm(ref) + 1e-12)
        return float(np.degrees(np.arccos(np.clip(c, -1, 1))))

    # Share of the jump's energy in the LOW-variance directions (beyond the first r).
    def tail_share(self, v, r=None, k_steps=1):
        r = r or self.r90
        p = (self.evec.T @ self._norm(v, k_steps=k_steps)) ** 2
        return float(p[r:].sum() / (p.sum() + 1e-12))

    # What tail share random updates would have: the variance share of those directions.
    def expected_tail(self, r=None):
        r = r or self.r90
        return float(self.ev[r:].sum() / (self.ev.sum() + 1e-12))

    # Prediction error of the state->next-state map for a given pair of states, relative to its fit
    # error.
    def phi_err(self, h_prev, h_next):
        a = ((np.asarray(h_prev, np.float64) - self.smu) / self.ssd) @ self.P
        b = ((np.asarray(h_next, np.float64) - self.smu) / self.ssd) @ self.P
        return float(((a @ self.phi - b) ** 2).sum() / self.phi_res)


# Differences between consecutive states: u_j = h_j - h_{j-1}.
def updates_of(states):
    return np.diff(states, axis=0)


# Fit a Route from a list of traces' states: stack all updates, their relative positions (0 to 1
# within a trace), and the state pairs.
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


# Effective number of directions a point cloud uses: (sum of eigenvalues)^2 / sum of squares. 1 = a
# single line, d = fills all dimensions equally.
def participation_ratio(X):
    X = np.asarray(X, np.float64)
    X = X - X.mean(0)
    ev = np.linalg.eigvalsh(X.T @ X / len(X))
    ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


# TwoNN intrinsic dimension: from the ratio of each point's two nearest-neighbour distances,
# estimate the dimension of the surface the points lie on.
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


# All numbers describing one candidate skip: the jump from the state before the span (h_i) to the
# state after it (h_{i+k}), as a single jump and as the sum of its k single steps; plus token count,
# base-model surprisal and deep-thinking ratio. analyze_skip.py asks which of these predicts
# failure.
def span_features(st, sp_, route, n_sent, base_bits=None, settle=None, idx=None, deep_thr=0.85):
    """Features of deleting sentences i..i+k-1 (0-indexed), i.e. jump h_i -> h_{i+k}."""
    i, k = sp_["i"], sp_["k"]
    # The whole jump.
    d = st[i + k] - st[i]
    # The k single steps it replaces.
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


# Cross-validated AUROC: fit a logistic regression on part of the data, score the rest, repeat over
# 5 folds, and compute AUROC over all held-out predictions. Folds are grouped by trace so spans from
# one trace are never in both train and test.
def cv_auroc(X, y, folds=5, seed=SEED, groups=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.asarray(X, float).reshape(len(y), -1), np.asarray(y, int)
    # Need at least `folds` examples of each class.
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
        # Standardise the features (mean 0, SD 1), then logistic regression.
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


# Bootstrap 95% interval: recompute the statistic on 300 random resamples and take the 2.5th and
# 97.5th percentiles.
def boot_ci(fn, n, B=300, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(B)]
    vals = [v for v in vals if np.isfinite(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


# The feature value at which a one-feature logistic regression gives a 50% failure probability (a
# 'threshold'); NaN if the feature does not predict failure.
def threshold50(x, fail, n_boot=200):
    """x where P(fail) = 0.5 under a 1-d logistic fit; nan if slope <= 0."""
    from sklearn.linear_model import LogisticRegression
    x, fail = np.asarray(x, float), np.asarray(fail, int)
    if fail.sum() < 3 or (1 - fail).sum() < 3:
        return float("nan")
    clf = LogisticRegression(C=1e4, max_iter=5000).fit(x[:, None], fail)
    b0, b1 = clf.intercept_[0], clf.coef_[0, 0]
    return float(-b0 / b1) if b1 > 0 else float("nan")
