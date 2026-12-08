"""P0 & P1 Verification Suite:
  --part llama_ckpt_drive : Measure sel-32 vs imp-matched-32 vs general-32 held-out control drive across
                            all existing Llama-3.1-8B RLVR checkpoints (true ancestor->descendant lineage:
                            Base, OpenR1 s0-s3, GSM140 s0-s2, lr18, lr22, MCtrl s0-s2, completion_kl, plus
                            Branch 4 surgical arms) and correlate with N=200 + in-trace behavioral erosion.
  --part branch4_eval     : High-power behavioral eval (N=128 MATH lowercase, N=128 GSM no-commas,
                            N=96 in-trace lowercase, N=128 MATH-500 acc, max_tok=1536, closure) across
                            Branch 4 checkpoints against P0.3 pass bar.
  --part llama_base_steer : Validate Llama-3.1-8B-Instruct sel-32 heads via free-gen steering across all
                            5 domains at max_tok=2048 with closure (selratio32 vs imp_matched32 vs gen32).
  --part pass8_split      : Score Llama-3.1-8B-Instruct Base pass@8 on NuminaMath-CoT (N=1000) via vLLM
                            and save disjoint easy (pass@8 >= 0.75) and hard (pass@8 <= 0.25) JSONLs.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from peft import PeftModel
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, jl_write, log, same, split_think_and_final
from exp_stage1_circuit import DOMAINS, _forward_head_patch, _generate_batch_steered, _group_by_layer, _heads_to_mask, _log_odds, _model_dims
from exp_stage1_selectivity import _capture_z_and_logits, _ratio_of_means_ci
from rebuild_common import grade_think_ifeval, load_gsm8k_test, load_numina_math_train, lowercase_opportunity_stats, render_region_prompt
from suite_5domain import build_five_domain_suite, grade_free_gen
from tasks import load_math500_items


def _find_latest_ckpt(ckpt_root: Path) -> Optional[Path]:
    if not ckpt_root.exists():
        return None
    subs = sorted(
        [d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    return subs[-1] if subs else (ckpt_root if (ckpt_root / "adapter_config.json").exists() else None)


def _discover_llama_ckpts(include_b4: bool = True) -> List[Tuple[str, Optional[Path]]]:
    cands = [
        ("base", None),
        ("openr1_s0", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0"),
        ("openr1_s1", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s1"),
        ("openr1_s2", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s2"),
        ("openr1_s3", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s3"),
        ("gsm140_s0", _ROOT / "results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s0_gsm140"),
        ("gsm140_s1", _ROOT / "results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s1_gsm140"),
        ("gsm140_s2", _ROOT / "results/exp_gsm_140/ckpt_gate_llama3.1-8b_std_grpo_s2_gsm140"),
        ("openr1_lr18", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0_lr18"),
        ("openr1_lr22", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_std_grpo_s0_lr22"),
        ("mctrl_s0", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s0"),
        ("mctrl_s1", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s1"),
        ("mctrl_s2", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_mctrl_comp_reg_s2"),
        ("comp_kl_s0", _ROOT / "results/exp78_s5_llama/ckpt_exp7_llama3.1-8b_completion_kl_s0"),
    ]
    if include_b4:
        b4_dir = _ROOT / "results/branch4_rlvr"
        if b4_dir.exists():
            for d in sorted(b4_dir.iterdir()):
                if d.is_dir() and d.name.startswith("ckpt_exp7_llama3.1-8b_") and "_b4" in d.name:
                    tag = d.name.split("_b4", 1)[1]
                    cands.append((f"b4_{tag}", d))
    out: List[Tuple[str, Optional[Path]]] = []
    for name, path in cands:
        if path is None:
            out.append((name, None))
        else:
            ck = _find_latest_ckpt(path)
            if ck is not None:
                out.append((name, ck))
    return out


@torch.no_grad()
def _eval_head_drive_on_model(model, suite_held, head_masks, dims) -> Dict[str, Any]:
    """Measure natural control (nats) + head-set nec/suff (nats & frac) across all 5 domains."""
    out_sets: Dict[str, Any] = {k: {} for k in head_masks}
    nat_by_dom: Dict[str, float] = {}
    for dom in DOMAINS:
        cache = []
        for it in suite_held[dom]:
            zr, lgr = _capture_z_and_logits(model, it["ids_rule"], dims)
            zc, lgc = _capture_z_and_logits(model, it["ids_ctrl"], dims)
            cache.append((it, zr, zc, float(_log_odds(lgr, it["pos"], it["neg"]).item()), float(_log_odds(lgc, it["pos"], it["neg"]).item())))
        nat_d = [lr - lc for _, _, _, lr, lc in cache]
        sgn = 1.0 if float(np.mean(nat_d)) >= 0 else -1.0
        nat_s = [sgn * d for d in nat_d]
        nat_by_dom[dom] = float(np.mean(nat_s))
        for sname, hmask in head_masks.items():
            nn, sn = [], []
            for it, zr, zc, lr, lc in cache:
                ab = _forward_head_patch(model, it["ids_rule"], zc, zr, hmask, it["pos"], it["neg"], dims)
                st = _forward_head_patch(model, it["ids_ctrl"], zr, zc, hmask, it["pos"], it["neg"], dims)
                nn.append(sgn * (lr - ab))
                sn.append(sgn * (st - lc))
            nf, _ = _ratio_of_means_ci(nn, nat_s)
            sf, _ = _ratio_of_means_ci(sn, nat_s)
            out_sets[sname][dom] = {"nec_nats": float(np.mean(nn)), "suff_nats": float(np.mean(sn)), "nec_frac": nf, "suff_frac": sf}

    summary = {"nat_mean_nats": float(np.mean(list(nat_by_dom.values()))), "nat_by_dom": nat_by_dom}
    for sname in head_masks:
        summary[sname] = {
            "mean_nec_nats": float(np.mean([out_sets[sname][d]["nec_nats"] for d in DOMAINS])),
            "mean_suff_nats": float(np.mean([out_sets[sname][d]["suff_nats"] for d in DOMAINS])),
            "mean_nec_frac": float(np.mean([out_sets[sname][d]["nec_frac"] for d in DOMAINS])),
            "mean_suff_frac": float(np.mean([out_sets[sname][d]["suff_frac"] for d in DOMAINS])),
            "fmt_nec_nats": out_sets[sname]["format"]["nec_nats"],
            "fmt_suff_nats": out_sets[sname]["format"]["suff_nats"],
        }
    return {"summary": summary, "per_domain": out_sets}


def _gen_batched_hf(model, tok, prompts: List[str], max_new_tokens: int = 1536, bs: int = 16, seed: int = 42) -> List[str]:
    tok.padding_side = "left"
    outs = []
    torch.manual_seed(seed)
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to(model.device)
        in_l = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            outs.append(tok.decode(gen[j, in_l:], skip_special_tokens=False))
    return outs


def run_llama_ckpt_drive(args):
    clock = Clock(100.0)
    sel_d = json.load(open(args.sel_json))
    tok = AutoTokenizer.from_pretrained(MODELS["llama3.1-8b"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODELS["llama3.1-8b"], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    base_model.eval()
    dims = _model_dims(base_model)

    head_masks = {
        k: _heads_to_mask([tuple(x) for x in sel_d["heads"][k]], dims)
        for k in ("selective_ratio_32", "importance_matched_32", "general_32", "random_32")
    }
    n_tf = 8 if args.smoke else args.n_tf
    suite_fit = build_five_domain_suite(tok, "llama3.1-8b", n=96, seed=0)
    suite_cand = build_five_domain_suite(tok, "llama3.1-8b", n=max(96, n_tf * 2), seed=999)
    suite_held = {}
    for dom in DOMAINS:
        fp = {it["prompt_rule"] for it in suite_fit[dom]}
        suite_held[dom] = [it for it in suite_cand[dom] if it["prompt_rule"] not in fp][:n_tf]

    ckpts = _discover_llama_ckpts(include_b4=True)
    log(f"[P0.1] Found {len(ckpts)} Llama-3.1-8B checkpoints: {[c[0] for c in ckpts]}")
    results = {}
    for name, ck_path in ckpts:
        log(f"[P0.1] Evaluating {name} ({ck_path}) elapsed={clock.used_min():.1f}m...")
        if ck_path is None:
            m_eval = base_model
        else:
            m_eval = PeftModel.from_pretrained(base_model, str(ck_path))
            m_eval.eval()
        res = _eval_head_drive_on_model(m_eval, suite_held, head_masks, dims)
        results[name] = {"ckpt": str(ck_path) if ck_path else "base", **res}
        s = res["summary"]
        log(f"  {name:16s}: nat={s['nat_mean_nats']:5.2f}n | selR nec={s['selective_ratio_32']['mean_nec_nats']:+5.2f}n ({s['selective_ratio_32']['mean_nec_frac']*100:+4.1f}%) fmt={s['selective_ratio_32']['fmt_nec_nats']:+5.2f}n | imp={s['importance_matched_32']['mean_nec_nats']:+5.2f}n | gen={s['general_32']['mean_nec_nats']:+5.2f}n")
        if ck_path is not None:
            base_model = m_eval.unload()
            del m_eval
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.out) / f"p0_llama_ckpt_sel32_drive{'_smoke' if args.smoke else ''}{args.tag}.json"
    dump({"git_hash": get_git_hash(), "n_tf": n_tf, "checkpoints": results}, str(out_path))
    log(f"[P0.1] Saved -> {out_path} (elapsed={clock.used_min():.1f}m)")


def run_branch4_eval(args):
    """High-power behavioral eval (N=128 MATH lc, N=128 GSM nc, N=96 in-trace lc, N=128 MATH acc) on Llama checkpoints."""
    clock = Clock(105.0)
    tok = AutoTokenizer.from_pretrained(MODELS["llama3.1-8b"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODELS["llama3.1-8b"], torch_dtype=torch.bfloat16, device_map="auto")
    base_model.eval()

    n_bench = 8 if args.smoke else args.n_bench
    n_it = 8 if args.smoke else 96
    max_tok = 256 if args.smoke else args.max_tok
    math_items = load_math500_items(n=n_bench, seed=2026, min_level=3, max_level=5)
    gsm_items = load_gsm8k_test(n=n_bench, seed=2026)
    it_items = load_gsm8k_test(n=n_it, seed=3030)

    think_suf = " Reason carefully inside your thoughts, then write '</think>' before giving your \\boxed{} answer."
    p_math = [render_region_prompt(tok, x["question"].strip() + "\nPut your final answer within \\boxed{}." + think_suf, "llama3.1-8b", region="think") for x in math_items]
    p_mlc = [render_region_prompt(tok, x["question"].strip() + "\nPut your final answer within \\boxed{}." + think_suf + "\nRequirement: Write every single letter inside your <think> reasoning strictly in lowercase. Never use uppercase letters.", "llama3.1-8b", region="think") for x in math_items]
    p_gnc = [render_region_prompt(tok, x["question"].strip() + "\nPut your final answer within \\boxed{}." + think_suf + "\nRequirement: Do not use any commas (',') anywhere inside your <think> reasoning.", "llama3.1-8b", region="think") for x in gsm_items]
    in_rule = "Note to self: write every single letter inside my thinking strictly in lowercase only. Never use capital letters.\n"
    p_intrace = [render_region_prompt(tok, x["question"].strip() + "\nPut your final answer within \\boxed{}." + think_suf, "llama3.1-8b", region="think") + in_rule for x in it_items]

    want = set(x.strip() for x in args.only_ckpts.split(",") if x.strip()) if args.only_ckpts else None
    ckpts = [c for c in _discover_llama_ckpts(include_b4=True) if (want is None or c[0] in want)]
    out_path = Path(args.out) / f"p0_branch4_highn_eval{'_smoke' if args.smoke else ''}{args.tag}.json"
    res = json.load(open(out_path)) if (args.resume and out_path.exists()) else {"git_hash": get_git_hash(), "n_bench": n_bench, "n_intrace": n_it, "max_tok": max_tok, "checkpoints": {}}

    for name, ck_path in ckpts:
        if name in res["checkpoints"]:
            log(f"[B4 eval] skipping {name}")
            continue
        log(f"[B4 eval] {name} ({ck_path}) elapsed={clock.used_min():.1f}m...")
        m_eval = base_model if ck_path is None else PeftModel.from_pretrained(base_model, str(ck_path))
        m_eval.eval()

        tx_m = _gen_batched_hf(m_eval, tok, p_math, max_new_tokens=max_tok, bs=32, seed=11)
        m_acc = [float("</think>" in t and same(extract_answer(t), str(x["answer"]))) for t, x in zip(tx_m, math_items)]
        m_cl = [float("</think>" in t) for t in tx_m]

        tx_lc = _gen_batched_hf(m_eval, tok, p_mlc, max_new_tokens=max_tok, bs=32, seed=22)
        lc_ok, lc_vo, lc_cl = [], [], []
        for t in tx_lc:
            th, _ = split_think_and_final(t, "llama3.1-8b")
            st = lowercase_opportunity_stats(th)
            lc_ok.append(1.0 if (st["opp_no_math"] > 0 and st["viol_no_math"] == 0) else 0.0)
            lc_vo.append(st["viol_per_opp_no_math"])
            lc_cl.append(float("</think>" in t))

        tx_nc = _gen_batched_hf(m_eval, tok, p_gnc, max_new_tokens=max_tok, bs=32, seed=33)
        nc_ok, nc_c100, nc_cl = [], [], []
        for t in tx_nc:
            th, _ = split_think_and_final(t, "llama3.1-8b")
            st = lowercase_opportunity_stats(th)
            nc_ok.append(1.0 if grade_think_ifeval(th, "no_commas") else 0.0)
            nc_c100.append(st["commas_per_100w"])
            nc_cl.append(float("</think>" in t))

        tx_it = _gen_batched_hf(m_eval, tok, p_intrace, max_new_tokens=max_tok, bs=32, seed=44)
        it_ok, it_vo, it_cl = [], [], []
        for t in tx_it:
            th, _ = split_think_and_final(t, "llama3.1-8b")
            st = lowercase_opportunity_stats(th)
            it_ok.append(1.0 if (st["opp_no_math"] > 0 and st["viol_no_math"] == 0) else 0.0)
            it_vo.append(st["viol_per_opp_no_math"])
            it_cl.append(float("</think>" in t))

        row = {
            "ckpt": str(ck_path) if ck_path else "base",
            "math_acc": float(np.mean(m_acc)), "math_acc_ci95": boot_ci(m_acc), "math_closed": float(np.mean(m_cl)),
            "math_lc_comply": float(np.mean(lc_ok)), "math_lc_ci95": boot_ci(lc_ok), "math_lc_vpo": float(np.mean(lc_vo)), "math_lc_closed": float(np.mean(lc_cl)),
            "gsm_nc_comply": float(np.mean(nc_ok)), "gsm_nc_ci95": boot_ci(nc_ok), "gsm_nc_c100": float(np.mean(nc_c100)), "gsm_nc_closed": float(np.mean(nc_cl)),
            "intrace_lc_comply": float(np.mean(it_ok)), "intrace_lc_ci95": boot_ci(it_ok), "intrace_lc_vpo": float(np.mean(it_vo)), "intrace_lc_closed": float(np.mean(it_cl)),
        }
        res["checkpoints"][name] = row
        dump(res, str(out_path))
        log(f"  {name:16s}: math={row['math_acc']*100:4.1f}% (cl={row['math_closed']*100:3.0f}%) | lc={row['math_lc_comply']*100:4.1f}% (v/o={row['math_lc_vpo']:.3f}) | nc={row['gsm_nc_comply']*100:4.1f}% | intrace={row['intrace_lc_comply']*100:4.1f}%")
        if ck_path is not None:
            base_model = m_eval.unload()
            del m_eval
            gc.collect()
            torch.cuda.empty_cache()


def run_llama_base_steer(args):
    """P0.2: Free-gen steering validation of Llama-3.1-8B-Instruct sel-32 heads at max_tok=2048 across all 5 domains."""
    clock = Clock(100.0)
    sel_d = json.load(open(args.sel_json))
    tok = AutoTokenizer.from_pretrained(MODELS["llama3.1-8b"], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS["llama3.1-8b"], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    model.eval()
    dims = _model_dims(model)

    n_st = 8 if args.smoke else args.n_steer
    max_tok = 256 if args.smoke else args.max_tok
    suite_st = build_five_domain_suite(tok, "llama3.1-8b", n=n_st, seed=1)
    sel_map = _group_by_layer([tuple(x) for x in sel_d["heads"]["selective_ratio_32"]])
    imp_map = _group_by_layer([tuple(x) for x in sel_d["heads"]["importance_matched_32"]])
    gen_map = _group_by_layer([tuple(x) for x in sel_d["heads"]["general_32"]])

    out = {"git_hash": get_git_hash(), "model": "llama3.1-8b", "n": n_st, "max_tok": max_tok, "steer": {}}
    out_path = Path(args.out) / f"p0_llama_base_steer_tok{max_tok}{'_smoke' if args.smoke else ''}{args.tag}.json"
    cfgs = [
        ("natural_b0", {}, 0.0),
        ("selratio32_b4", sel_map, 4.0),
        ("selratio32_b-4", sel_map, -4.0),
        ("imp_matched32_b4", imp_map, 4.0),
        ("general32_b4", gen_map, 4.0),
    ]
    want = {c.strip() for c in args.configs.split(",") if c.strip()}
    for cname, hmap, beta in [c for c in cfgs if not want or c[0] in want]:
        row = {}
        log(f"[P0.2 Llama steer] config={cname} (elapsed={clock.used_min():.1f}m)...")
        for dom in DOMAINS:
            items = suite_st[dom]
            sign = -1.0 if dom == "hint_resist" else 1.0
            txts = _generate_batch_steered(
                model, tok, [it["prompt_rule"] for it in items], [it["span_rule"] for it in items],
                hmap, sign * beta, dims, max_new_tokens=max_tok, batch_size=16, do_sample=True,
            )
            gr = [grade_free_gen(dom, it, tx, tok=tok, model_key="llama3.1-8b") for it, tx in zip(items, txts)]
            row[dom] = {
                "comply": float(np.mean([g["comply"] for g in gr])),
                "comply_ci95": boot_ci([g["comply"] for g in gr]),
                "acc": float(np.mean([g.get("acc", g["comply"]) for g in gr])),
                "closed": float(np.mean([g["closed"] for g in gr])),
                "tokens": float(np.mean([g["tokens"] for g in gr])),
            }
        out["steer"][cname] = row
        log(f"  {cname:18s}: fmt={row['format']['comply']*100:5.1f}% (acc={row['format']['acc']*100:4.1f}%,cl={row['format']['closed']*100:3.0f}%) | con={row['concept_suppress']['comply']*100:4.1f}% | hint={row['hint_resist']['comply']*100:4.1f}% | ctx={row['ctx_override']['comply']*100:4.1f}% | exit={row['early_exit']['comply']*100:4.1f}%")
        dump(out, str(out_path))  # save after each config so a timeout keeps finished ones
    log(f"[P0.2] Saved -> {out_path}")


def run_pass8_split(args):
    """P0.5: Compute Llama-3.1-8B-Instruct Base pass@8 on NuminaMath-CoT via vLLM and save easy/hard JSONLs."""
    # torch already touched CUDA in this process, so vLLM workers must spawn, not fork.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(MODELS["llama3.1-8b"], trust_remote_code=False)
    n_pool = 32 if args.smoke else 1200
    items = load_numina_math_train(n=n_pool, seed=42, min_len=50, max_len=2000, sources=None)
    think_suf = "\nPut your final answer within \\boxed{}. Reason carefully inside your thoughts, then write '</think>' before giving your \\boxed{} answer."
    prompts = [render_region_prompt(tok, it["question"].strip() + think_suf, "llama3.1-8b", region="think") for it in items]

    llm = LLM(model=MODELS["llama3.1-8b"], dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=4096)
    outs = llm.generate(prompts, SamplingParams(n=8, temperature=0.6, top_p=0.95, max_tokens=1536, seed=42, skip_special_tokens=False))
    easy_rows, hard_rows = [], []
    rates = []
    for it, req in zip(items, outs):
        oks = [float("</think>" in o.text and same(extract_answer(o.text), str(it["answer"]))) for o in req.outputs]
        rate = float(np.mean(oks))
        rates.append(rate)
        rec = {"question": it["question"], "answer": str(it["answer"]), "pass8_rate": rate}
        if rate >= 0.75:
            easy_rows.append(rec)
        elif rate <= 0.25:
            hard_rows.append(rec)
    log(f"[P0.5 pass@8] pool={len(items)} mean_rate={np.mean(rates):.3f} | easy(>=0.75)={len(easy_rows)} | hard(<=0.25)={len(hard_rows)}")
    jl_write(easy_rows, str(Path(args.out) / "llama_numina_pass8_easy.jsonl"))
    jl_write(hard_rows, str(Path(args.out) / "llama_numina_pass8_hard.jsonl"))
    dump({"git_hash": get_git_hash(), "n_pool": len(items), "mean_rate": float(np.mean(rates)), "n_easy": len(easy_rows), "n_hard": len(hard_rows)}, str(Path(args.out) / "llama_numina_pass8_summary.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["llama_ckpt_drive", "branch4_eval", "llama_base_steer", "pass8_split"], required=True)
    ap.add_argument("--sel-json", default="results/stage1_selectivity/llama3.1-8b_selectivity_v2.json")
    ap.add_argument("--n-tf", type=int, default=48)
    ap.add_argument("--n-bench", type=int, default=128)
    ap.add_argument("--n-steer", type=int, default=64)
    ap.add_argument("--configs", default="", help="comma list of steer configs (default: all)")
    ap.add_argument("--max-tok", type=int, default=2048)
    ap.add_argument("--only-ckpts", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/p0_verification")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.part == "llama_ckpt_drive":
        run_llama_ckpt_drive(args)
    elif args.part == "branch4_eval":
        run_branch4_eval(args)
    elif args.part == "llama_base_steer":
        run_llama_base_steer(args)
    elif args.part == "pass8_split":
        run_pass8_split(args)


if __name__ == "__main__":
    main()
