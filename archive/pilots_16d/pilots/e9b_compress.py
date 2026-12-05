"""E9b: does the compression *method* (RL vs SFT) or the *data* (short traces) decide whether routes survive?

One run = (model, arm, seed). Non-thinking step-by-step GSM8K. Arms:
  sft_trunc : SFT on the base model's own correct traces, progressively front-truncated (Deng-style)  [pilot arm]
  sft_full  : same SFT recipe on the same traces at full length (controls for "SFT" per se)
  sft_short : SFT on the base model's shortest correct sample of 4 (natural, untruncated short traces)
  sft_rl    : SFT on the rl_len model's own (short) correct outputs (same data as RL produced, SFT method)
  rl_len    : GRPO with length penalty (budget B = 0.5 x base median correct length)            [pilot arm]
  rl_nolen  : GRPO, correctness reward only (controls for "RL" per se)
Checkpoints at evenly spaced training times. At each: test acc/length; on a fixed probe set of base texts, per
layer (L/4, L/2, 3L/4): update-subspace overlap with base (mean cos^2 of top-16 principal angles), base-subspace
energy capture of the model's updates, linear CKA of states; token KL(base || model) on the probe texts; relative
weight distance. This allows route change to be compared at matched KL / matched compression.
"""

# READING GUIDE: the compression experiment (E9b). Does the METHOD used to shorten a model's
# reasoning (reinforcement learning vs supervised fine-tuning) or the DATA (short traces)
# decide whether its internal route survives? One run = (model, arm, seed). The docstring lists the
# arms: sft_trunc, sft_full, sft_short, sft_rl, rl_len, rl_nolen.
# Vocabulary: SFT = supervised fine-tuning (imitate given texts); GRPO = a reinforcement-learning
# method that samples several answers per question, scores them (here: correct, minus a penalty
# for length), and pushes the model toward the better-than-average ones; KL(base || model) = how far
# the trained model's next-token distribution has drifted from the base model;
# subspace overlap = how much two sets of principal directions coincide (1 = same, 0 = unrelated);
# CKA = a similarity score between two sets of representations.
# At each checkpoint we log accuracy, answer length, KL to base, and route overlap, so route change
# can be compared at EQUAL KL or equal compression. The 'same-text' controls run the BASE model on
# the
# trained model's own outputs, to tell route change caused by different TEXT from change in the
# weights.
# Needs 1-2 GPUs. With two, the trainable fp32 model sits on cuda:0 and the frozen reference +
# generation copy on cuda:1.
import json
import math
import os
import random
import sys

import numpy as np
import torch

from common import (SUFFIX, Clock, boundary_index, dump, extract_answer, jl_read, jl_write, load_gsm8k, load_hf,
                    load_math500, log, same, split_sentences)

# Size of the route subspace (principal directions kept).
K = 16


# Build chat-formatted prompts for a list of questions.
def prompts(tok, qs, thinking=False):
    return [tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking) for q in qs]


@torch.no_grad()
def generate(model, tok, ps, max_new=512, bs=128, sample=False, n=1, temp=1.0, return_ids=False):
    tok.padding_side = "left"
    outs = []
    eos = {tok.eos_token_id} | set(getattr(model.generation_config, "eos_token_id", []) or [])
    eos = {e for e in eos if e is not None}
    for b in range(0, len(ps), bs):
        enc = tok(ps[b:b + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(do_sample=True, temperature=temp, top_p=1.0, top_k=0) if sample else dict(do_sample=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            g = model.generate(**enc, max_new_tokens=max_new, num_return_sequences=n, pad_token_id=tok.pad_token_id,
                               eos_token_id=list(eos), **kw)
        L = enc["input_ids"].shape[1]
        for row in g[:, L:].tolist():
            cut = next((i for i, t in enumerate(row) if t in eos), None)
            ids = row[:cut + 1] if cut is not None else row
            txt = tok.decode(ids, skip_special_tokens=True)
            outs.append((txt, len(ids), ids) if return_ids else (txt, len(ids)))
    return outs


# True if the text's boxed answer equals the true answer.
def correct(t, a):
    return same(extract_answer("</think>" + t), a)


# Generate answers for the test problems and report accuracy, mean/median length, and the share of
# answers within the length budget B.
def evaluate(model, tok, probs, ps, B, max_new=512):
    # Sample 8 answers per question (temperature sampling).
    outs = generate(model, tok, ps, max_new=max_new)
    ok = [correct(t, p["answer"]) for (t, _), p in zip(outs, probs)]
    ln = np.array([l for _, l in outs])
    return {"acc": float(np.mean(ok)), "mean_len": float(ln.mean()), "median_len": float(np.median(ln)),
            "frac_within_B": float(np.mean(ln <= B)), "acc_within_B": float(np.mean([o and l <= B for o, l in zip(ok, ln)]))}, outs, ok


# Run the model over a fixed set of texts and collect sentence-end hidden states at several layers;
# optionally also the token-level KL against a reference model (average over tokens of the sum p_ref
# * (log p_ref - log p_model)).
@torch.no_grad()
def probe_pass(model, tok, items, layers, ref=None):
    """States at sentence boundaries for each layer; optional token KL(ref || model) on response tokens."""
    # Collected states, per layer.
    S = {l: [] for l in layers}
    kl_sum, kl_n = 0.0, 0
    for p, resp in items:
        s = split_sentences(resp)
        ids, idx, _, _ = boundary_index(tok, p, s)
        x = torch.tensor([ids], device=model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x, output_hidden_states=True)
        for l in layers:
            S[l].append(o.hidden_states[l][0, idx].float().cpu().numpy())
        if ref is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = ref(x.to(ref.device)).logits[0, idx[0]:-1].float().to(model.device)
            m = o.logits[0, idx[0]:-1].float()
            lr, lm = torch.log_softmax(r, -1), torch.log_softmax(m, -1)
            kl_sum += float((lr.exp() * (lr - lm)).sum())
            kl_n += r.shape[0]
    return S, (kl_sum / max(kl_n, 1) if ref is not None else None)


# The top-k principal directions of a set of updates (via SVD), after optional per-dimension
# scaling.
def subspace(U, k=K, dim_scale=None):
    U = np.asarray(U, np.float64)
    if dim_scale is not None:
        U = U / dim_scale
    Uc = U - U.mean(0)
    _, _, vt = np.linalg.svd(Uc, full_matrices=False)
    return vt[:k].T


# Mean squared cosine of the principal angles between two subspaces (singular values of A^T B
# squared): 1 = identical subspaces, about k/d for random ones.
def overlap(A, B):
    return float(np.mean(np.linalg.svd(A.T @ B, compute_uv=False) ** 2))


# Share of a set of updates' energy that lies inside the subspace V.
def capture(V, U, dim_scale=None):
    U = np.asarray(U, np.float64)
    if dim_scale is not None:
        U = U / dim_scale
    Uc = U - U.mean(0)
    return float(((Uc @ V) ** 2).sum() / ((Uc ** 2).sum() + 1e-12))


# Linear CKA similarity between two sets of states. Computed from d x d products so it cannot
# overflow.
def cka(X, Y):
    """Linear CKA in float64 using d x d Gram products (immune to N x N float32 overflow)."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    denom = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(hsic / (denom + 1e-12))


# Single-step updates (differences of consecutive states) of all traces, stacked.
def ups(states):
    return np.concatenate([np.diff(s, axis=0) for s in states])


# Relative distance of the trained weights from the reference: sqrt(sum of squared differences / sum
# of squared reference weights).
def weight_dist(model, ref):
    num = den = 0.0
    for (_, a), (_, b) in zip(model.named_parameters(), ref.named_parameters()):
        bb = b.detach().float().to(a.device)
        num += float(((a.detach().float() - bb) ** 2).sum())
        den += float((bb ** 2).sum())
    return math.sqrt(num / den)


# Copy weights from the training model into the generation copy.
def sync(dst, src):
    with torch.no_grad():
        for a, b in zip(dst.parameters(), src.parameters()):
            a.copy_(b)


# Run n SFT steps on (prompt, response) pairs, cycling through the data with a persistent cursor.
def sft_steps(model, tok, ex, opt, bs, n_steps, state):
    """Run n_steps SFT steps on examples ex [(prompt, response)], cycling with a persistent cursor."""
    # Switch to training mode.
    model.train()
    tok.padding_side = "right"
    for _ in range(n_steps):
        if state["cur"] + bs > len(ex):
            random.Random(state["ep"]).shuffle(ex)
            state["cur"], state["ep"] = 0, state["ep"] + 1
        batch = ex[state["cur"]: state["cur"] + bs]
        state["cur"] += bs
        opt.zero_grad(set_to_none=True)
        mbs = 16 if sum(p.numel() for p in model.parameters()) < 1e9 else 4
        for a in range(0, len(batch), mbs):
            mb = batch[a:a + mbs]
            enc = tok([p + r + tok.eos_token for p, r in mb], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
            # Training targets = the input ids, but with prompt tokens and padding set to -100,
            # which the loss ignores: we only train on the response.
            labels = enc["input_ids"].clone()
            for q, (p, _) in enumerate(mb):
                labels[q, :len(tok(p, add_special_tokens=False)["input_ids"])] = -100
            labels[enc["attention_mask"] == 0] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc, labels=labels).loss
            # Gradient accumulation: split the batch into micro-batches, weighting each so the sum
            # equals the full-batch gradient.
            (loss * len(mb) / len(batch)).backward()
        # Cap the gradient's length at 1.0 for stability.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Update the weights (the optimizer is AdamW).
        opt.step()
        state["step"] += 1
        state["loss"] = float(loss)
    model.eval()


# One GRPO update: sample G=8 answers for each of P=32 questions, score each, compute advantages,
# take a gradient step.
def grpo_step(model, gen, tok, train, B, lam, rng, opt, P=32, G=8, max_new=400, thinking=False):
    # Random questions.
    batch = rng.sample(train, P)
    ps = prompts(tok, [p["question"] for p in batch], thinking=thinking)
    # Make the generation copy identical to the current model.
    sync(gen, model)
    outs = generate(gen, tok, ps, max_new=max_new, bs=P, sample=True, n=G, return_ids=True)
    # 1.0 if an answer is correct.
    acc = np.array([correct(t, batch[q // G]["answer"]) for q, (t, _, _) in enumerate(outs)], float)
    ln = np.array([l for _, l, _ in outs], float)
    # Reward = correctness minus lam times how much the answer exceeds the length budget B
    # (relative). lam=1 for rl_len, 0 for rl_nolen.
    R = (acc - lam * np.maximum(0.0, (ln - B) / B)).reshape(P, G)
    # Advantage: reward standardised within each question's group, so answers are compared with
    # their siblings.
    A = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)
    p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in ps]
    pad_id = tok.pad_token_id
    model.train()
    opt.zero_grad(set_to_none=True)
    mb = 4 if (thinking or sum(p.numel() for p in model.parameters()) >= 1e9) else 16
    for a in range(0, P * G, mb):
        sl = list(range(a, min(a + mb, P * G)))
        # Keep exact generated token IDs (including EOS) to avoid decode/retokenize drift and missing EOS grads.
        seqs = [p_ids[q // G] + outs[q][2] for q in sl]
        plens = [len(p_ids[q // G]) for q in sl]
        Lmax = max(len(s) for s in seqs)
        inp = torch.full((len(sl), Lmax), pad_id, dtype=torch.long, device=model.device)
        att = torch.zeros((len(sl), Lmax), dtype=torch.long, device=model.device)
        mask = torch.zeros((len(sl), Lmax), dtype=torch.float32, device=model.device)
        for j, (s, pl) in enumerate(zip(seqs, plens)):
            inp[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
            att[j, :len(s)] = 1
            mask[j, pl:len(s)] = 1.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1).gather(2, inp[:, 1:, None])[..., 0]
        m = mask[:, 1:]
        # Per-sequence mean log-prob removes the GRPO length-weighting bias across rollouts and microbatches.
        seq_lp = (lp * m).sum(1) / m.sum(1).clamp_min(1.0)
        adv = torch.tensor([A[q // G, q % G] for q in sl], device=model.device, dtype=torch.float32)
        # Policy-gradient loss: raise the probability of above-average answers, lower that of below-
        # average ones. seq_lp is the mean log-probability per token of the sequence (avoids a bias
        # toward long answers).
        loss = -(adv * seq_lp).sum() / (P * G)
        loss.backward()
        del logits, lp
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    model.eval()
    return {"R": float(R.mean()), "len": float(ln.mean()), "acc": float(acc.mean())}


# Run one (model, arm, seed): measure the base model, train in log-spaced chunks, and measure every
# checkpoint.
def main(out_dir, model_key, arm, seed, budget, n_ckpt=int(os.environ.get("E9_NCKPT", 6))):
    # Time budget.
    clock = Clock(budget)
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{arm}_s{seed}.json"
    arm_name = arm
    sft_lr = None
    if "@" in arm:  # e.g. sft_full@1e-6
        arm, sft_lr = arm.split("@")[0], float(arm.split("@")[1])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    split = torch.cuda.device_count() > 1  # 2 GPUs: trainable fp32 model on cuda:0; ref + bf16 generation copy on cuda:1
    dev_t, dev_a = ("cuda:0", "cuda:1") if split else ("cuda", "cuda")
    tok, ref = load_hf(model_key, dtype="bfloat16", device=dev_a)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    Lm = ref.config.num_hidden_layers
    layers = sorted({max(1, round(f * Lm)) for f in (0.25, 0.5, 0.75)})
    thinking = bool(int(os.environ.get("E9_THINKING", "0")))
    max_new = int(os.environ.get("E9_MAX_NEW", "1536" if thinking else "512"))
    # Test and train problems (GSM8K).
    test = load_gsm8k("test", int(os.environ.get("E9_NTEST", "300")), seed=3)
    train = load_gsm8k("train", int(os.environ.get("E9_NTRAIN", "2000")), seed=3)
    n_ood = int(os.environ.get("E9_OOD_MATH", "0"))
    ood = load_math500(n_ood, seed=7, max_level=5) if n_ood > 0 else []
    pood = prompts(tok, [p["question"] for p in ood], thinking=thinking) if ood else []
    ptest = prompts(tok, [p["question"] for p in test], thinking=thinking)
    r0, outs0, ok0 = evaluate(ref, tok, test, ptest, B=10 ** 9, max_new=max_new)
    if ood:
        ro0, _, _ = evaluate(ref, tok, ood, pood, B=10 ** 9, max_new=max_new)
        r0["ood_math_acc"], r0["ood_math_len"] = ro0["acc"], ro0["mean_len"]
    # Length budget = half the base model's median length on its correct answers.
    B = int(0.5 * np.median([l for (_, l), o in zip(outs0, ok0) if o]))
    log(f"{model_key} {arm} s{seed}: base acc {r0['acc']:.3f} len {r0['mean_len']:.0f} B={B}"
        + (f" ood_math={r0['ood_math_acc']:.3f}" if ood else "") + f" ({clock.used_min():.1f} min)")
    # 150 base-model texts (correct, at least 3 sentences) used as the FIXED probe set at every
    # checkpoint.
    probe = [(ptest[i], outs0[i][0]) for i in range(len(test)) if ok0[i] and len(split_sentences(outs0[i][0])) >= 3][:150]
    Sb, _ = probe_pass(ref, tok, probe, layers)
    # Per-dim RMS scaling suppresses massive-activation dims; keep both raw and scaled subspaces.
    # Base model's updates on the probe set: the reference geometry.
    Ubs = {l: ups(Sb[l]).astype(np.float64) for l in layers}
    dscale = {l: np.sqrt((Ubs[l] ** 2).mean(0)) + 1e-6 for l in layers}
    # Base route (scaled) and an unscaled one.
    Vb = {l: subspace(Ubs[l], dim_scale=dscale[l]) for l in layers}
    Vb_raw = {l: subspace(Ubs[l]) for l in layers}
    h = len(probe) // 2
    # Noise floor: overlap between routes fit on two halves of the SAME base data. A trained model
    # has to differ from base by more than this to count as a change.
    floor = {l: overlap(subspace(ups(Sb[l][:h]), dim_scale=dscale[l]),
                        subspace(ups(Sb[l][h:]), dim_scale=dscale[l])) for l in layers}
    own0 = [(ptest[i], outs0[i][0]) for i in range(len(test)) if len(split_sentences(outs0[i][0])) >= 3]
    So0, _ = probe_pass(ref, tok, own0, [layers[1]])
    Vown0 = subspace(ups(So0[layers[1]]), dim_scale=dscale[layers[1]])
    res = {"model": model_key, "arm": arm_name, "sft_lr": sft_lr, "seed": seed, "B": B, "layers": layers,
           "thinking": thinking, "base": r0, "floor_splithalf": floor, "n_probe": len(probe), "ckpts": []}

    # Set up the arm: build the SFT dataset, or the RL loop.
    # training data / setup
    ptrain = prompts(tok, [p["question"] for p in train], thinking=thinking)
    model = load_hf(model_key, dtype="float32", device=dev_t)[1]
    if sum(p.numel() for p in model.parameters()) >= 1e9:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # set True only when generating
    # SFT arms differ only in their data: own full traces (sft_full), progressively front-truncated
    # traces (sft_trunc), the shortest of 4 samples (sft_short), or the outputs RL produced (sft_rl,
    # which tests whether the DATA alone explains RL's result).
    if arm.startswith("sft"):
        if arm in ("sft_trunc", "sft_full"):
            tr = generate(ref, tok, ptrain, max_new=max_new)
            data = [(ptrain[i], split_sentences(t)) for i, (t, _) in enumerate(tr)
                    if correct(t, train[i]["answer"]) and len(split_sentences(t)) >= 4]
        elif arm == "sft_short":
            tr = generate(ref, tok, ptrain, max_new=max_new, sample=True, n=4, temp=0.8, bs=64)
            data = []
            for i in range(len(train)):
                c = [(l, t) for t, l in tr[4 * i: 4 * i + 4] if correct(t, train[i]["answer"])]
                if c:
                    data.append((ptrain[i], split_sentences(min(c)[1])))
        elif arm == "sft_iter_short":
            data = []  # populated iteratively per round from current model
        else:  # sft_rl
            src = jl_read(f"{out_dir}/rl_len_s{seed}_trainouts.jsonl")
            data = [(ptrain[r["i"]], split_sentences(r["text"])) for r in src if r["correct"]]
        if data:
            lens = [len(tok("".join(s), add_special_tokens=False)["input_ids"]) for _, s in data]
            res["sft_data"] = {"n": len(data), "mean_len": float(np.mean(lens))}
            log(f"sft data n={len(data)} mean len {np.mean(lens):.0f} ({clock.used_min():.1f} min)")
        opt = torch.optim.AdamW(model.parameters(), lr=sft_lr or (3e-6 if arm == "sft_iter_short" else 1e-5),
                                weight_decay=0.01, foreach=not split)
        st = {"cur": 10 ** 9, "ep": seed * 1000, "step": 0, "loss": None}
    else:
        gen = load_hf(model_key, dtype="bfloat16", device=dev_a)[1]
        opt = torch.optim.AdamW(model.parameters(), lr=sft_lr or 2e-6, weight_decay=0.0, foreach=not split)
        rng = random.Random(seed)
        lam = 1.0 if arm == "rl_len" else 0.0
        hist = []
    log(f"setup done ({clock.used_min():.1f} min)")

    if split and arm.startswith("sft"):
        gen = load_hf(model_key, dtype="bfloat16", device=dev_a)[1]

    # Evaluate one checkpoint: accuracy and length, route overlap per layer, CKA, KL to base, weight
    # distance, and the same-text controls.
    def measure(t_train, extra):
        if split:
            sync(gen, model)
        else:
            model.config.use_cache = True
        r, outs, ok = evaluate(gen if split else model, tok, test, ptest, B, max_new=max_new)
        if ood:
            ro, _, _ = evaluate(gen if split else model, tok, ood, pood, B, max_new=max_new)
            r["ood_math_acc"], r["ood_math_len"] = ro["acc"], ro["mean_len"]
        if not split and sum(p.numel() for p in model.parameters()) >= 1e9:
            model.config.use_cache = False
        S, kl = probe_pass(model, tok, probe, layers, ref=ref)
        per = {}
        for l in layers:
            U = ups(S[l])
            per[l] = {"overlap": overlap(Vb[l], subspace(U, dim_scale=dscale[l])),
                      "overlap_raw": overlap(Vb_raw[l], subspace(U)),
                      "capture": capture(Vb[l], U, dim_scale=dscale[l]),
                      "capture_base": capture(Vb[l], Ubs[l], dim_scale=dscale[l]),
                      "cka_states": cka(np.concatenate(S[l]), np.concatenate(Sb[l])),
                      "cka_updates": cka(U, Ubs[l])}
        own = [(ptest[i], outs[i][0]) for i in range(len(test)) if len(split_sentences(outs[i][0])) >= 3]
        So, _ = probe_pass(model, tok, own, [layers[1]])
        Uo = ups(So[layers[1]])
        # Same-text control: pass the trained model's own outputs through the BASE model too. If the
        # base model, reading those texts, shows the same route change, the change comes from the
        # text, not from altered weights.
        # Control: run base `ref` on the trained model's own outputs to separate length shift from route drift.
        So_ref, _ = probe_pass(ref, tok, own, [layers[1]])
        Uo_ref = ups(So_ref[layers[1]])
        Vo = subspace(Uo, dim_scale=dscale[layers[1]])
        Vo_ref = subspace(Uo_ref, dim_scale=dscale[layers[1]])
        r.update({"t_train_min": t_train, "kl_probe": kl, "wdist": weight_dist(model, ref), "layers": per,
                  "own_overlap_mid": overlap(Vown0, Vo),
                  "own_vs_base_same_text_mid": overlap(Vo_ref, Vo),
                  "base_on_own_overlap_mid": overlap(Vown0, Vo_ref),
                  "own_capture_mid": capture(Vown0, Uo, dim_scale=dscale[layers[1]]),
                  "n_sent_mean": float(np.mean([len(split_sentences(t)) for t, _ in outs])), **extra})
        res["ckpts"].append(r)
        dump(res, out)
        torch.cuda.empty_cache()
        lm = per[layers[1]]
        log(f"ckpt t={t_train:.1f} acc {r['acc']:.3f} len {r['mean_len']:.0f} kl {kl:.4f} wd {r['wdist']:.2e} "
            f"ovl {lm['overlap']:.3f} cap {lm['capture']:.3f}/{lm['capture_base']:.3f} cka {lm['cka_states']:.3f} "
            f"own {r['own_overlap_mid']:.3f} ({clock.used_min():.1f} min)")
        return outs

    # Measure the base model once (checkpoint at training time 0).
    tm = clock.used_min()
    measure(0.0, {})
    cost = clock.used_min() - tm
    reserve = 4 + (6 if arm == "rl_len" else 0)
    train_min = max(5.0, (clock.left() / 60 - reserve - n_ckpt * cost * 1.15))
    # Cap SFT epochs (default 3) and log-space checkpoints so early compression (0.8/0.6/0.45) is actually sampled.
    sft_epochs = float(os.environ.get("E9_SFT_EPOCHS", "3.0"))
    if arm == "sft_iter_short":
        n_rounds = int(os.environ.get("E9_ITER_ROUNDS", "3"))
        n_pool = int(os.environ.get("E9_ITER_POOL", "600"))
        n_bo = int(os.environ.get("E9_ITER_N", "8"))
        ep_per_r = float(os.environ.get("E9_ITER_EPOCHS", "2.0"))
        t_tr = 0.0
        for rd in range(n_rounds):
            if clock.left() < 240:
                break
            t0 = clock.used_min()
            if split:
                sync(gen, model)
            else:
                model.config.use_cache = True
            bs_iter = 8 if sum(p.numel() for p in model.parameters()) >= 1e9 else 32
            tr = generate(gen if split else model, tok, ptrain[:n_pool], max_new=max_new, sample=True, n=n_bo, temp=0.8, bs=bs_iter)
            if not split and sum(p.numel() for p in model.parameters()) >= 1e9:
                model.config.use_cache = False
            ex = []
            for i in range(n_pool):
                cand = [(l, t) for t, l in tr[n_bo * i: n_bo * i + n_bo] if correct(t, train[i]["answer"])]
                if cand:
                    ex.append((ptrain[i], min(cand)[1]))
            log(f"iter_short round {rd + 1}/{n_rounds}: n={len(ex)} mean_len={np.mean([len(tok(t, add_special_tokens=False)['input_ids']) for _, t in ex]):.0f}")
            st["cur"] = 10 ** 9
            n_st = max(2, int(round(ep_per_r * len(ex) / 16)))
            for half in (n_st // 2, n_st - n_st // 2):
                if half > 0:
                    sft_steps(model, tok, ex, opt, 16, half, st)
                    t_tr += clock.used_min() - t0
                    t0 = clock.used_min()
                    measure(t_tr, {"step": st["step"], "loss": st["loss"], "round": rd + 1, "n_ex": len(ex)})
        res["done"] = True
        dump(res, out)
        return
    sft_total_steps = max(n_ckpt, int(round(sft_epochs * len(data) / 16))) if arm.startswith("sft") else None
    # Checkpoint times, log-spaced from 1% to 100% of training, so early compression is sampled
    # densely.
    fracs = np.geomspace(0.01, 1.0, n_ckpt)
    log(f"ckpt cost {cost:.1f} min, training {train_min:.1f} min in {n_ckpt} log-spaced chunks"
        + (f", sft_steps={sft_total_steps}" if sft_total_steps else ""))
    t_tr = 0.0
    prev_f = 0.0
    # Train until the next checkpoint, then measure.
    for c, f_end in enumerate(fracs):
        t0 = clock.used_min()
        chunk_min = train_min * (f_end - prev_f)
        if arm.startswith("sft"):
            target_step = max(st["step"] + 1, int(round(f_end * sft_total_steps)))
            while st["step"] < target_step and clock.used_min() - t0 < chunk_min:
                if arm == "sft_trunc":
                    frac = [0.17, 0.33, 0.5][min(2, int(3 * st["step"] / max(sft_total_steps, 1)))]
                    if st.get("frac") != frac:
                        st["frac"] = frac
                        st["ex"] = [(p, "".join(s[int(math.ceil(frac * (len(s) - 1))):])) for p, s in data]
                        st["cur"] = 10 ** 9
                    ex = st["ex"]
                else:
                    if "ex" not in st:
                        st["ex"] = [(p, "".join(s)) for p, s in data]
                    ex = st["ex"]
                sft_steps(model, tok, ex, opt, 16, min(10, target_step - st["step"]), st)
            extra = {"step": st["step"], "loss": st["loss"], "epochs": st["ep"] - seed * 1000}
        else:
            while clock.used_min() - t0 < chunk_min:
                hist.append(grpo_step(model, gen, tok, train, B, lam, rng, opt,
                                      max_new=min(max_new, 1024 if thinking else 400), thinking=thinking))
                if len(hist) % 10 == 0:
                    hh = hist[-10:]
                    log(f"grpo {len(hist)} R {np.mean([x['R'] for x in hh]):.3f} len {np.mean([x['len'] for x in hh]):.0f} "
                        f"acc {np.mean([x['acc'] for x in hh]):.3f}")
            extra = {"step": len(hist)}
            res["hist"] = hist
        prev_f = f_end
        t_tr += clock.used_min() - t0
        measure(t_tr, extra)
    # Save the RL model's training outputs so the sft_rl arm can imitate them.
    if arm == "rl_len":
        if split:
            sync(gen, model)
        else:
            model.config.use_cache = True
        tr = generate(gen if split else model, tok, ptrain, max_new=max_new)
        jl_write([{"i": i, "text": t, "len": l, "correct": bool(correct(t, train[i]["answer"]))} for i, (t, l) in enumerate(tr)],
                 f"{out_dir}/{arm_name}_s{seed}_trainouts.jsonl")
        log(f"saved rl train outputs ({clock.used_min():.1f} min)")
    res["done"] = True
    dump(res, out)


# Arguments: output dir, model key, arm, seed, time budget (minutes).
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))
