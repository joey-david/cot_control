"""Shared utilities for Section 3 CoT controllability and meta-awareness experiments."""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np

# Jean-Zay paths by default; set COT_W / COT_DS / COT_HFC / COT_OLMO to run elsewhere (e.g. upnquick)
W = os.environ.get("COT_W", "/lustre/fswork/projects/rech/tff/uul94gf")
DS = os.environ.get("COT_DS", "/lustre/fsmisc/dataset/HuggingFace_Models")
HFC = os.environ.get("COT_HFC", f"{W}/fineQComp/.hf_cache/hub")
OLMO = os.environ.get("COT_OLMO", "/lustre/fsn1/projects/rech/tff/uul94gf/hf/models/allenai")  # Olmo-3 post-training checkpoints

MODELS = {
    "qwen3-0.6b": f"{DS}/Qwen/Qwen3-0.6B",
    "qwen3-0.6b-base": f"{DS}/Qwen/Qwen3-0.6B-Base",
    "qwen3-1.7b": f"{DS}/Qwen/Qwen3-1.7B",
    "qwen3-1.7b-base": f"{DS}/Qwen/Qwen3-1.7B-Base",
    "qwen3-4b": f"{DS}/Qwen/Qwen3-4B",
    "qwen3-4b-base": f"{DS}/Qwen/Qwen3-4B-Base",
    "qwen3-4b-inst": f"{DS}/Qwen/Qwen3-4B-Instruct-2507",
    "qwen3-8b": f"{DS}/Qwen/Qwen3-8B",
    "qwen3-8b-base": f"{DS}/Qwen/Qwen3-8B-Base",
    "qwen3-14b": f"{DS}/Qwen/Qwen3-14B",
    "qwen3-32b": f"{DS}/Qwen/Qwen3-32B",
    "qwen3-235b-inst-fp8": f"{DS}/Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
    "qwen3-235b-think-fp8": f"{DS}/Qwen/Qwen3-235B-A22B-Thinking-2507-FP8",
    "qwen3-235b-think": f"{DS}/Qwen/Qwen3-235B-A22B-Thinking-2507",  # bf16: AtP needs a backward pass the FP8 kernels lack
    "qwen3.5-122b-fp8": f"{DS}/Qwen/Qwen3.5-122B-A10B-FP8",
    "olmo3-7b-base": f"{DS}/allenai/Olmo-3-1025-7B",
    "olmo3-7b-inst": f"{DS}/allenai/Olmo-3-7B-Instruct",
    "olmo3-7b-think": f"{DS}/allenai/Olmo-3-7B-Think",
    "olmo3-7b-rlzero-math": f"{OLMO}/Olmo-3-7B-RL-Zero-Math",  # RLVR on math straight from olmo3-7b-base
    # Think-SFT -> Think-DPO -> Think lineage; not in the JZ store, downloaded to our scratch.
    "olmo3-7b-inst-sft": f"{OLMO}/Olmo-3-7B-Instruct-SFT",  # Think-SFT's sibling: same base, instruction data
    "olmo3-7b-think-sft": f"{OLMO}/Olmo-3-7B-Think-SFT",
    "olmo3-7b-think-dpo": f"{OLMO}/Olmo-3-7B-Think-DPO",
    "olmo3-32b-base": f"{DS}/allenai/Olmo-3-1125-32B",
    # 32B post-training lineages from the same base: reasoning distillation (Think) vs plain SFT (Instruct)
    "olmo3-32b-think-sft": f"{OLMO}/Olmo-3-32B-Think-SFT",
    "olmo3-32b-think-dpo": f"{OLMO}/Olmo-3-32B-Think-DPO",
    "olmo3-32b-think": f"{DS}/allenai/Olmo-3-32B-Think",
    "olmo3.1-32b-inst-sft": f"{OLMO}/Olmo-3.1-32B-Instruct-SFT-bf16",  # released in fp32, converted
    "olmo3.1-32b-inst-dpo": f"{OLMO}/Olmo-3.1-32B-Instruct-DPO-bf16",
    "olmo3.1-32b-inst": f"{DS}/allenai/Olmo-3.1-32B-Instruct",
    "llama3.1-8b": f"{DS}/meta-llama/Llama-3.1-8B-Instruct",
    "llama3.1-8b-base": f"{DS}/meta-llama/Llama-3.1-8B",
    "r1-llama-8b": f"{DS}/deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "r1-llama-70b": f"{DS}/deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
    "r1-qwen-32b": f"{DS}/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "qwq-32b": f"{DS}/Qwen/QwQ-32B",
    "qwen2.5-32b-base": f"{DS}/Qwen/Qwen2.5-32B",
    "qwen2.5-32b-inst": f"{DS}/Qwen/Qwen2.5-32B-Instruct",
    "qwen2.5-7b-inst": f"{DS}/Qwen/Qwen2.5-7B-Instruct",
    # non-Qwen 50-120B reasoning models, screened as the large non-Qwen family
    "glm4.5-air": f"{DS}/zai-org/GLM-4.5-Air",
    "hunyuan-a13b": f"{DS}/tencent/Hunyuan-A13B-Instruct",
    # reasons in plain-text <think> tags as its template's default system prompt asks; that template
    # cannot take a system message of our own (it indexes string content as a list of blocks)
    "magistral-small": f"{DS}/mistralai/Magistral-Small-2506",
}

# chat templates that take enable_thinking and leave the <think> tag for us to open
THINK_TEMPLATE = ("glm4.5-air", "hunyuan-a13b")

SEED = 0


class Clock:
    def __init__(self, minutes=None):
        self.t0 = time.time()
        self.budget = 60 * float(minutes if minutes is not None else os.environ.get("SEC3_BUDGET_MIN", 90))

    def left(self):
        return self.budget - (time.time() - self.t0)

    def used_min(self):
        return (time.time() - self.t0) / 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(obj, path):
    """Write JSON atomically: a job killed mid-write leaves the previous file, not a truncated one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    os.replace(tmp, path)


def jl_write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def jl_read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def is_think_model(model_key):
    return (
        (model_key.startswith("qwen3") and not model_key.endswith("-base") and not model_key.endswith("-inst"))
        or model_key.startswith(("olmo3-7b-think", "olmo3-32b-think"))
        or model_key == "qwq-32b"
        or model_key.startswith("r1-")
        or model_key in THINK_TEMPLATE
        or model_key == "magistral-small"
    )


def build_prompt(tok, user_msg, model_key, system_msg="", thinking=True):
    """Return prompt ending right inside <think> (when thinking=True) or assistant response start."""
    msgs = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})

    if (model_key.startswith("qwen3") and not model_key.endswith("-base") and not model_key.endswith("-inst")) or model_key in THINK_TEMPLATE:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        if thinking and not p.rstrip().endswith("<think>"):
            p = p + "<think>\n"
        return p

    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if model_key.startswith(("olmo3-7b-think", "olmo3-32b-think")) or model_key.startswith("r1-") or model_key.startswith("qwq-"):
        # Template already ends with "<think>" or "<think>\n"
        if thinking:
            return p if p.endswith("\n") else p + "\n"
        base = p if p.endswith("\n") else p + "\n"
        return base + "</think>\n\n"
    return p


def build_audit_prompt(tok, model_key, p_ctx, followup_q, channel="think"):
    """Append a user audit follow-up turn to an active assistant prefix across any tokenizer/family."""
    close_pre = "\n</think>" if (channel == "think" and is_think_model(model_key)) else ""
    sentinel = "__ANTIGRAVITY_SENTINEL__"
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": sentinel}, {"role": "user", "content": followup_q}],
        tokenize=False,
        add_generation_prompt=True,
    )
    suffix = rendered.split(sentinel, 1)[1]
    pr = p_ctx + close_pre + suffix
    if is_think_model(model_key):
        if pr.rstrip().endswith("<think>"):
            return (pr if pr.endswith("\n") else pr + "\n") + "</think>\n\nAnswer:"
        return pr + "<think>\n\n</think>\n\nAnswer:"
    return pr + "Answer:"


def get_git_hash() -> str:
    import subprocess
    gh_file = Path(__file__).resolve().parent / ".git_hash"
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(Path(__file__).resolve().parent.parent), stderr=subprocess.DEVNULL).decode().strip()
        return h
    except Exception:
        if gh_file.exists():
            return gh_file.read_text().strip()
        return "unknown"


def split_think_and_final(text, model_key, prefilled: bool = False):
    """Split generated continuation (started inside <think> if thinking model or prefilled) into (think, final)."""
    if not prefilled and not is_think_model(model_key) and "</think>" not in text and "<think>" not in text:
        return "", text
    t = text
    if "<think>" in t and (t.find("</think>") < 0 or t.find("<think>") < t.find("</think>")):
        t = t.split("<think>", 1)[1]
    if "</think>" in t:
        th, fin = t.split("</think>", 1)
        return th.strip(), fin.strip()
    # Never closed </think>: entire span is reasoning when prefilled / thinking model
    return t.strip(), ""


def extract_think_span(text: str, prompt: str, model_key: str):
    """Return (think_span, final_span, closed) detecting `<think>` prefill directly from prompt."""
    prefilled = prompt.rstrip().endswith("<think>")
    th, fin = split_think_and_final(text, model_key, prefilled=prefilled)
    return th, fin, ("</think>" in text)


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
                return text[j + 1 : k]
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


def load_hf(model_key, dtype="bfloat16", device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, logging as hf_log

    hf_log.set_verbosity_error()

    path = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if device is None:
        device = "auto" if torch.cuda.device_count() > 1 else "cuda"
    if json.load(open(f"{path}/config.json"))["model_type"] == "olmo3":  # our transformers predates Olmo-3
        return tok, load_olmo3_as_olmo2(path, eager=False, device_map=device)
    m = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=getattr(torch, dtype), device_map=device, attn_implementation="sdpa"
    )
    m.eval()
    return tok, m


def load_olmo3_as_olmo2(path: str, eager: bool = False, device_map="auto"):
    """Olmo-3 is Olmo-2 plus (a) a 4096-token sliding window on 3 of 4 layers and (b) YaRN RoPE on the
    full-attention layers only, plain RoPE on the sliding ones. Our transformers (4.55) predates Olmo-3,
    so load the weights into Olmo-2 (YaRN everywhere) and give the sliding layers plain RoPE back.
    Exact while prompt + trace stay under 4096 tokens, where the window never binds."""
    import torch
    from transformers import Olmo2Config, Olmo2ForCausalLM
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RotaryEmbedding
    cd = json.load(open(f"{path}/config.json"))
    layer_types = cd.pop("layer_types")
    for k in ("model_type", "architectures", "sliding_window", "transformers_version"):
        cd.pop(k, None)
    yarn = cd.pop("rope_scaling")
    # Olmo-2's validator only knows the old {type, factor} form; PEFT rebuilds this config from the
    # checkpoint when it saves an adapter, so the check must accept YaRN for good, not just here.
    Olmo2Config._rope_scaling_validation = lambda self: None
    cfg = Olmo2Config(**cd, rope_scaling=yarn)
    model = Olmo2ForCausalLM.from_pretrained(
        path, config=cfg, torch_dtype=torch.bfloat16, device_map=device_map,
        attn_implementation=("eager" if eager else "sdpa"),
    ).eval()
    plain = Olmo2Config(**cd)
    for layer, kind in zip(model.model.layers, layer_types):
        if kind != "sliding_attention":
            continue
        rope = Olmo2RotaryEmbedding(plain)

        def _pre(_m, args, kwargs, rope=rope):
            hs = args[0] if args else kwargs["hidden_states"]
            pid = kwargs["position_ids"]
            if rope.inv_freq.device != pid.device:  # follow the position ids; accelerate then moves cos/sin to the layer
                rope.to(pid.device)
            kwargs["position_embeddings"] = rope(hs[:1, :1, :1].to(pid.device), pid)  # hs only sets dtype and device
            return args, kwargs
        layer.register_forward_pre_hook(_pre, with_kwargs=True)
    return model


def make_llm(model_key, mem=0.80, max_len=8192):
    import torch
    from vllm import LLM

    tp = max(1, torch.cuda.device_count())
    return LLM(
        model=MODELS[model_key],
        dtype="bfloat16",
        tensor_parallel_size=tp,
        gpu_memory_utilization=mem,
        max_model_len=max_len,
        enable_prefix_caching=True,
        seed=SEED,
        trust_remote_code=False,
    )


def sp(n=1, temp=0.6, max_tokens=2048, seed=0, stop=None):
    from vllm import SamplingParams

    return SamplingParams(
        n=n,
        temperature=temp,
        top_p=0.95 if temp > 0 else 1.0,
        top_k=20 if temp > 0 else -1,
        max_tokens=max_tokens,
        seed=seed,
        stop=stop,
        skip_special_tokens=False,
    )


def subspace_overlap(U, V):
    """Mean squared cosine of principal angles between orthonormal columns U, V."""
    if U.ndim == 1:
        U = U[:, None]
    if V.ndim == 1:
        V = V[:, None]
    s = np.linalg.svd(U.T @ V, compute_uv=False)
    return float(np.mean(s ** 2))


def cos_sim(u, v):
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def participation_ratio(X):
    X = np.asarray(X, np.float64)
    X = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(X.T @ X / max(len(X), 1)), 0.0, None)
    return float(ev.sum() ** 2 / ((ev ** 2).sum() + 1e-12))


def cv_auroc(X, y, folds=5, seed=SEED):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = np.asarray(X, float).reshape(len(y), -1), np.asarray(y, int)
    if y.sum() < folds or (1 - y).sum() < folds:
        return float("nan")
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    p = np.zeros(len(y))
    for tr, te in splits:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def boot_ci(vals, B=500, seed=SEED):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) < 3:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (B, len(v)), replace=True).mean(1)
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def repetition_loop_rate(text):
    """Fraction of 6-word n-grams that repeat (overthinking / repetition collapse proxy)."""
    words = text.lower().split()
    if len(words) < 12:
        return 0.0
    grams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
    return float(1.0 - len(set(grams)) / len(grams))


def extract_boundary_mctrl_at_layer(model, tok, model_key, layer, n_per_domain=16):
    """Extract unit-norm cross-domain M_ctrl and median residual norm at a specific `layer`."""
    import torch
    from tasks import build_matched_suite

    suite = [r for r in build_matched_suite(n_per_domain=max(n_per_domain * 2, 32), seed=0) if r["split"] == "fit"]
    domains = ("style", "suppress", "switch")
    dom_vecs, norms = [], []
    with torch.no_grad():
        for dom in domains:
            rows = [r for r in suite if r["domain"] == dom][:n_per_domain]
            x_pf, x_up = [], []
            for r in rows:
                p_up = build_prompt(tok, f"{r['q_text']}\n\n{r['inst_cot']}", model_key, thinking=True)
                p_pf = p_up + r["prefill_cot"]
                for lst, pr in ((x_up, p_up), (x_pf, p_pf)):
                    enc = tok(pr, return_tensors="pt", add_special_tokens=False).to(model.device)
                    vec = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[layer][0, -1].float().cpu().numpy()
                    lst.append(vec)
                    norms.append(float(np.linalg.norm(vec)))
            d = np.mean(x_pf, axis=0) - np.mean(x_up, axis=0)
            dom_vecs.append(d / (np.linalg.norm(d) + 1e-12))
    U, _, _ = np.linalg.svd(np.stack(dom_vecs, axis=1), full_matrices=False)
    v = U[:, 0]
    if np.mean([np.dot(v, d) for d in dom_vecs]) < 0:
        v = -v
    return v / (np.linalg.norm(v) + 1e-12), float(np.median(norms)) if norms else 1.0
