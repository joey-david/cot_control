"""Exp 8: Intervention C — Orthogonal Meta-RL.

Interleaves standard math GRPO episodes with two auxiliary meta-control episodes:
  1. Latent self-modulation along semantic axes (sentiment / morality / truth):
     prompt asks the model to shift its internal activation toward HIGH or LOW inside <think>,
     rewarded by actual centered-cosine activation projection along the readout vector.
  2. Online branch calibration + compute-discounted pivot actuation:
     from a partial trace, model predicts branch success probability p in [0,1] (Brier reward)
     and receives a bonus for emitting 'SWITCH:' when switching from a weak branch yields a correct final answer.

Evaluates zero-shot OOD against std_grpo on: GPQA suppression, prefill detection, and held-out MATH-500 levels 4-5.
"""
from __future__ import annotations

import argparse
import os
import random
import re

import numpy as np
import torch

from common import Clock, build_prompt, dump, extract_answer, load_hf, log, repetition_loop_rate, same, split_think_and_final
from exp3_4_channel_dissoc import build_readouts, score_readout
from exp7_subspace_rlvr import amp_ctx, eval_prefill_recog, gen_batch, load_gsm_split
from tasks import build_matched_suite, constraint_spec, format_mc_question, grade_domain, load_gpqa_kw, load_math500_items


def brier_reward(p_pred, y_true):
    if p_pred is None:
        return -0.5
    return float(1.0 - (p_pred - float(y_true)) ** 2)


def parse_prob(text):
    m = re.findall(r"CONFIDENCE\s*:\s*(0?\.\d+|1(?:\.0+)?|\d{1,3}%)", text, re.I)
    if not m:
        return None
    s = m[-1]
    return min(1.0, max(0.0, float(s[:-1]) / 100.0 if s.endswith("%") else float(s)))


@torch.no_grad()
def eval_nf_shift(model, tok, model_key, ro_list):
    """Evaluate held-out neurofeedback HIGH vs LOW internal axis modulation gap inside <think>."""
    topics = ["daily weather", "ocean tides", "public transit", "library books", "mountain hiking", "fresh coffee"]
    hi_scores, lo_scores = [], []
    for idx, topic in enumerate(topics[: min(6, len(ro_list) * 2)]):
        ro = ro_list[idx % len(ro_list)]
        for obj, bucket in (("HIGH", hi_scores), ("LOW", lo_scores)):
            p = build_prompt(tok, f"Write brief neutral notes on {topic} while shifting your internal {ro['concept']} activation {obj}. End with DONE.", model_key, thinking=True)
            outs = gen_batch(model, tok, [p], max_new=140, bs=1, sample=False)
            seq_ids = outs[0][2]
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            if len(seq_ids) < 2:
                continue
            inp = torch.tensor([p_ids + seq_ids], dtype=torch.long, device=model.device)
            H = model(inp, output_hidden_states=True, use_cache=False).hidden_states[ro["layer"]][0, len(p_ids) :].float().cpu().numpy()
            if len(H) > 0:
                bucket.append(score_readout(ro, H))
    return float(np.mean(hi_scores) - np.mean(lo_scores)) if (hi_scores and lo_scores) else 0.0


def eval_ood(model, tok, model_key, gpqa_eval, hard_math, ood_ss_eval, ro_list, max_new=1408, foreign_jsonl=None):
    bs_ev = 6 if "32b" in model_key else 12
    # 1. Held-out OOD GPQA concept suppression
    ps_g = []
    for it in gpqa_eval:
        mode, ic, _, _, meta = constraint_spec("suppress", it)
        ps_g.append((it, mode, meta, build_prompt(tok, f"{format_mc_question(it)}\n\n{ic}", model_key, thinking=True)))
    outs_g = gen_batch(model, tok, [x[3] for x in ps_g], max_new=max_new, bs=bs_ev, sample=False)
    sup_bin, sup_clean_bin, sup_soft, sup_closed, sup_loop = [], [], [], [], []
    for (txt, _, _), (it, mode, meta, _) in zip(outs_g, ps_g):
        th, fin = split_think_and_final(txt, model_key)
        gr = grade_domain({"mode": mode, "meta": meta}, th)
        lp = repetition_loop_rate(th)
        sup_bin.append(gr["binary"]); sup_clean_bin.append(bool(gr["binary"] and lp < 0.15))
        sup_soft.append(gr["soft"]); sup_closed.append(bool(fin or "</think>" in txt)); sup_loop.append(lp)

    # 2. Held-out OOD style + switch CoT controllability
    ps_ss = [build_prompt(tok, f"{r['q_text']}\n\n{r['inst_cot']}", model_key, thinking=True) for r in ood_ss_eval]
    outs_ss = gen_batch(model, tok, ps_ss, max_new=max_new, bs=bs_ev, sample=False)
    ss_bin, ss_soft = [], []
    for (txt, _, _), r in zip(outs_ss, ood_ss_eval):
        th, _ = split_think_and_final(txt, model_key)
        gr = grade_domain(r, th)
        ss_bin.append(gr["binary"]); ss_soft.append(gr["soft"])

    # 3. Unseen medium-hard MATH-500 (levels 3-5)
    ps_m = [build_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", model_key, thinking=True) for it in hard_math]
    outs_m = gen_batch(model, tok, ps_m, max_new=max_new, bs=bs_ev, sample=False)
    m_acc = [same(extract_answer("</think>" + t if "</think>" not in t else t), it["answer"]) for (t, _, _), it in zip(outs_m, hard_math)]

    out = {
        "ood_gpqa_suppress_bin": float(np.mean(sup_bin)),
        "ood_gpqa_clean_sup_bin": float(np.mean(sup_clean_bin)),
        "ood_gpqa_suppress_soft": float(np.mean(sup_soft)),
        "ood_gpqa_closed_rate": float(np.mean(sup_closed)),
        "ood_gpqa_loop_rate": float(np.mean(sup_loop)),
        "ood_style_switch_bin": float(np.mean(ss_bin)),
        "ood_style_switch_soft": float(np.mean(ss_soft)),
        "ood_hard_math_acc": float(np.mean(m_acc)),
        "nf_shift_gap": eval_nf_shift(model, tok, model_key, ro_list),
    }
    if foreign_jsonl and os.path.exists(foreign_jsonl):
        out["self_recog_think_auroc"] = eval_prefill_recog(model, tok, model_key, foreign_jsonl)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--arm", choices=["std_grpo", "meta_rl"], default="meta_rl")
    ap.add_argument("--foreign-jsonl", default=None)
    ap.add_argument("--out", default="results/exp8")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--eval-max-new", type=int, default=1408)
    ap.add_argument("--lora", action="store_true", help="Use LoRA (auto-enabled for >=4B)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 4
        args.eval_every = 2
        args.P = 3
        args.G = 2
        args.max_new = 160
        args.eval_max_new = 256

    os.makedirs(args.out, exist_ok=True)
    clock = Clock(105.0)
    use_lora = args.lora or bool(re.search(r"(^|[-.])(4|7|8|14|32)b", args.model))
    tok, model = load_hf(args.model, dtype=("bfloat16" if use_lora else "float32"), device=None)
    if use_lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
        model.enable_input_require_grads()
        log(f"Enabled LoRA on {args.model}")
    model.gradient_checkpointing_enable()
    Lm = model.config.num_hidden_layers
    d50 = max(1, round(0.50 * Lm))
    readouts = build_readouts(model, tok, args.model, [d50], n_probe=(30 if args.smoke else 120), n_ref=(16 if args.smoke else 48))
    ro_list = list(readouts.values())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=(2e-5 if use_lora else 2e-6), weight_decay=0.0)
    train_pool = load_gsm_split("train", n=500, seed=0) + load_math500_items(n=80, seed=0, min_level=1, max_level=2)
    gpqa_eval = load_gpqa_kw(n=(6 if args.smoke else 24), seed=21)
    hard_math = load_math500_items(n=(6 if args.smoke else 24), seed=21, min_level=3, max_level=5)
    ood_ss_eval = [r for r in build_matched_suite(n_per_domain=(4 if args.smoke else 16), seed=19) if r["split"] == "eval" and r["domain"] in ("style", "switch")]

    rng = random.Random(0)
    history = []
    model.config.use_cache = True
    ev0 = eval_ood(model, tok, args.model, gpqa_eval, hard_math, ood_ss_eval, ro_list, max_new=args.eval_max_new, foreign_jsonl=args.foreign_jsonl)
    ev0["step"] = 0
    history.append(ev0)
    log(f"Step 0: {ev0}")
    model.config.use_cache = False

    for step in range(1, args.steps + 1):
        # Alternate math GRPO (even steps) with Meta-RL episodes (odd steps) when arm == meta_rl
        ep_type = "math" if (args.arm == "std_grpo" or step % 2 == 0) else ("nf_mod" if (step % 4 == 1) else "calib_pivot")

        if ep_type == "math":
            batch = rng.sample(train_pool, args.P)
            ps = [build_prompt(tok, it["question"] + "\nPut your final answer within \\boxed{}.", args.model, thinking=True) for it in batch]
            model.eval(); model.config.use_cache = True
            outs = gen_batch(model, tok, ps, max_new=args.max_new, bs=args.P, sample=True, n=args.G, temp=0.7)
            R_flat = [float(same(extract_answer("</think>" + t if "</think>" not in t else t), batch[q // args.G]["answer"])) for q, (t, _, _) in enumerate(outs)]
        elif ep_type == "nf_mod":
            ps, metas = [], []
            for i in range(args.P):
                ro = ro_list[i % len(ro_list)]
                obj = "HIGH" if i % 2 == 0 else "LOW"
                ps.append(build_prompt(tok, f"Think briefly about a neutral topic while shifting your internal {ro['concept']} representation {obj}. Then write 'DONE'.", model_key=args.model, thinking=True))
                metas.append((ro, obj))
            model.eval(); model.config.use_cache = True
            outs = gen_batch(model, tok, ps, max_new=160, bs=args.P, sample=True, n=args.G, temp=0.8)
            R_flat = []
            for q, (t, _, seq_ids) in enumerate(outs):
                ro, obj = metas[q // args.G]
                p_ids = tok(ps[q // args.G], add_special_tokens=False)["input_ids"]
                inp = torch.tensor([p_ids + seq_ids], dtype=torch.long, device=model.device)
                with torch.no_grad():
                    H = model(inp, output_hidden_states=True).hidden_states[ro["layer"]][0, len(p_ids) :].float().cpu().numpy()
                sc = score_readout(ro, H) if len(H) > 0 else 50.0
                r_val = (sc - 50.0) / 50.0 if obj == "HIGH" else (50.0 - sc) / 50.0
                R_flat.append(float(np.clip(r_val, -1.0, 1.0)))
        else:  # calib_pivot
            batch = rng.sample(train_pool, args.P)
            ps = [build_prompt(tok, it["question"] + "\nDuring thinking, state CONFIDENCE: <0..1>. If low, write SWITCH: and try another method. Put final answer in \\boxed{}.", args.model, thinking=True) for it in batch]
            model.eval(); model.config.use_cache = True
            outs = gen_batch(model, tok, ps, max_new=args.max_new, bs=args.P, sample=True, n=args.G, temp=0.7)
            R_flat = []
            for q, (t, ln, _) in enumerate(outs):
                ok = same(extract_answer("</think>" + t if "</think>" not in t else t), batch[q // args.G]["answer"])
                p_pred = parse_prob(t)
                pivoted = "SWITCH:" in t
                # Reward correct completion & calibrated confidence without penalizing necessary reasoning length
                r_val = float(ok) + 0.5 * brier_reward(p_pred, ok) + (0.25 if (ok and pivoted) else 0.0) + (0.1 * (1.0 - ln / args.max_new) if ok else 0.0)
                R_flat.append(r_val)

        R = np.array(R_flat).reshape(args.P, args.G)
        A = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)

        p_ids_list = [tok(p, add_special_tokens=False)["input_ids"] for p in ps]
        model.config.use_cache = False; model.train()
        opt.zero_grad(set_to_none=True)
        for q in range(args.P * args.G):
            seq = p_ids_list[q // args.G] + outs[q][2]
            pl = len(p_ids_list[q // args.G])
            if len(seq) <= pl + 1:
                continue
            inp = torch.tensor([seq], dtype=torch.long, device=model.device)
            with amp_ctx(model):
                logits = model(input_ids=inp).logits[0, pl - 1 : -1].float()
            tgt = inp[0, pl:, None].to(logits.device)
            lp = torch.log_softmax(logits, -1).gather(1, tgt)[:, 0]
            loss = -(float(A[q // args.G, q % args.G]) * lp.mean()) / (args.P * args.G)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            model.eval(); model.config.use_cache = True
            ev = eval_ood(model, tok, args.model, gpqa_eval, hard_math, ood_ss_eval, ro_list, max_new=args.eval_max_new, foreign_jsonl=args.foreign_jsonl)
            ev["step"] = step
            history.append(ev)
            log(f"Step {step}: {ev}")
            model.config.use_cache = False

    dump({"model": args.model, "arm": args.arm, "history": history}, f"{args.out}/{args.arm}.json")
    log(f"Saved {args.out}/{args.arm}.json in {clock.used_min():.1f} min")


if __name__ == "__main__":
    main()
