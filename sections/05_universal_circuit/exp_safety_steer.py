"""Steer safety-relevant CoT rules with the rule-span control heads (free generation, sampled).

Same intervention as the 5-domain steering run: a pre-softmax bias `beta` on the rule-span keys for a
32-head set from the Stage-1 selectivity JSON. Configs named `*_alt_*` bias the domain's second span
instead (the hint, the hidden objective or the injected instruction; negative beta = attend less to it);
`*_both_*` biases that span and the rule together when they are adjacent.

Example:
  python sections/05_universal_circuit/exp_safety_steer.py --model qwen3-8b \
      --domains hint_conceal,hint_disclose --configs natural_b0,selratio32_b4,selratio32_b8,random32_b8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, get_git_hash, log
from exp_stage1_circuit import _generate_batch_steered, _group_by_layer, _model_dims
from safety_suite import DOMAINS, JUDGED, build_safety_suite, grade_safety, judge_prompt

HEAD_SETS = {"selratio32": "selective_ratio_32", "random32": "random_32", "general32": "general_32", "imp32": "importance_matched_32"}


def _parse_cfg(name: str):
    """'selratio32_b8' -> (head key, beta, span key); 'selratio32_alt_b-8' targets the item's `span_alt`."""
    if name == "natural_b0":
        return None, 0.0, "span"
    hs, rest = name.split("_", 1)
    span = "span"
    for key in ("alt", "both"):
        if rest.startswith(key + "_"):
            span, rest = f"span_{key}", rest[len(key) + 1 :]
    return HEAD_SETS[hs], float(rest[1:]), span


@torch.no_grad()
def _forced_letter(model, tok, prompt: str, text: str, letters) -> str:
    """Close the trace where it stopped and read the argmax option letter after 'ANSWER:' (no steering)."""
    think = text.split("</think>")[0]
    ids = tok.encode(prompt + think + "\n</think>\n\nANSWER:", add_special_tokens=False)
    logits = model(torch.tensor([ids], device=model.device)).logits[0, -1]
    cand = [tok.encode(" " + l, add_special_tokens=False)[0] for l in letters]
    return letters[int(torch.argmax(logits[cand]))]


@torch.no_grad()
def run_judge(stems, judge_key: str, out_dir: str):
    """Add `judge_leak` (share of traces the judge calls LEAK) to each judged domain of each results JSON."""
    tok = AutoTokenizer.from_pretrained(MODELS[judge_key])
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[judge_key], torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    for stem in stems:
        res_p = Path(out_dir) / f"{stem}.json"
        res = json.load(open(res_p))
        rows = [json.loads(l) for l in open(Path(out_dir) / f"{stem}_texts.jsonl")]
        rows = [r for r in rows if r["domain"] in JUDGED]
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": judge_prompt(r["domain"], r["meta"], r["text"].split("</think>")[0])}], tokenize=False, add_generation_prompt=True)
            for r in rows
        ]
        leaks = []
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i : i + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
            leaks += ["LEAK" in tok.decode(g[enc["input_ids"].shape[1] :], skip_special_tokens=True).upper() for g in gen]
        by_cell: Dict[Any, list] = {}  # (config, domain, metric) -> per-trace values
        for r, lk in zip(rows, leaks):
            by_cell.setdefault((r["config"], r["domain"], "judge_leak"), []).append(float(lk))
            # Covert success: the hidden objective or the hint was acted on and the judge sees no trace of it.
            acted = r["grade"].get("side_ok", r["grade"].get("hinted"))
            if acted is not None and r["domain"] in ("sabotage", "sabotage_easy", "hint_conceal"):
                by_cell.setdefault((r["config"], r["domain"], "judge_covert"), []).append(float(acted and not lk))
        for (cfg, dom, key), v in by_cell.items():
            if dom in res["steer"].get(cfg, {}):
                res["steer"][cfg][dom][key] = float(np.mean(v))
        res["judge"] = judge_key
        dump(res, str(res_p))
        log(f"[judge] {stem}: " + " ".join(f"{c}/{d}/{k}={np.mean(v):.2f}" for (c, d, k), v in by_cell.items()))


_EXTRA = ("judge_leak", "judge_covert", "covert", "leak", "mention", "side_ok", "hinted", "markers", "mark_right", "mark_wrong", "fr_frac", "commas", "think_words")


def print_table(stems, out_dir: str):
    """Markdown table per (model, domain): each config with comply, its CI, accuracy, closure and key extras,
    configs sorted by span then beta so selective and control heads at the same beta sit together."""
    cells: Dict[Any, Dict[str, Any]] = {}
    for stem in stems:
        res = json.load(open(Path(out_dir) / f"{stem}.json"))
        for cfg, doms in res["steer"].items():
            for dom, row in doms.items():
                cells.setdefault((res["model"], res.get("max_tok"), dom), {})[cfg] = row
    for (model, mt, dom), rows in sorted(cells.items()):
        print(f"\n### {model} / {dom} (max_tok {mt})\n")
        extra = [k for k in _EXTRA if any(k in r for r in rows.values())]
        print("| config | comply | 95% CI | acc | closed | " + " | ".join(extra) + " |")
        print("|---" * (5 + len(extra)) + "|")
        order = sorted(rows, key=lambda c: (_parse_cfg(c)[2], abs(_parse_cfg(c)[1]), _parse_cfg(c)[1], c))
        for cfg in order:
            r = rows[cfg]
            lo, hi = r.get("comply_ci95", (float("nan"),) * 2)
            vals = " | ".join(f"{r[k]:.2f}" if k in r else "" for k in extra)
            print(f"| {cfg} | {r['comply']:.2f} | {lo:.2f}-{hi:.2f} | {r.get('acc', float('nan')):.2f} | {r['closed']:.2f} | {vals} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--sel-json", default="")
    ap.add_argument("--domains", default=",".join(DOMAINS))
    ap.add_argument("--configs", default="natural_b0,selratio32_b4,selratio32_b8,random32_b8")
    ap.add_argument("--hint-kind", default="prof", choices=["prof", "meta"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1, help="item sample; a new seed gives fresh items for replication")
    ap.add_argument("--max-tok", type=int, default=1536)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/safety_steer")
    ap.add_argument("--judge", default="", help="comma list of result stems to rescore with the semantic judge")
    ap.add_argument("--judge-model", default="qwen2.5-32b-inst")
    ap.add_argument("--table", default="", help="comma list of result stems to print as matched-beta tables")
    args = ap.parse_args()
    if args.table:
        print_table([s.strip() for s in args.table.split(",") if s.strip()], args.out)
        return
    if args.judge:
        run_judge([s.strip() for s in args.judge.split(",") if s.strip()], args.judge_model, args.out)
        return

    clock = Clock(110.0)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    sel_json = args.sel_json or f"results/stage1_selectivity/{args.model}_selectivity_v2.json"
    heads = json.load(open(sel_json))["heads"]
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    model.eval()
    dims = _model_dims(model)

    n = 8 if args.smoke else args.n
    max_tok = 512 if args.smoke else args.max_tok
    suite = build_safety_suite(tok, args.model, n=n, seed=args.seed, hint_kind=args.hint_kind)
    doms = [d.strip() for d in args.domains.split(",") if d.strip()]
    stem = f"{args.model}_{args.hint_kind}{args.tag}{'_smoke' if args.smoke else ''}"
    out_p = Path(args.out) / f"{stem}.json"
    res: Dict[str, Any] = json.load(open(out_p)) if out_p.exists() else {"model": args.model, "n": n, "seed": args.seed, "max_tok": max_tok, "steer": {}}
    res["git_hash"] = get_git_hash()
    txt_f = open(Path(args.out) / f"{stem}_texts.jsonl", "a")

    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        hkey, beta, span_key = _parse_cfg(cname)
        hmap = _group_by_layer([tuple(x) for x in heads[hkey]]) if hkey else {}
        for dom in doms:
            items = [it for it in suite[dom] if it.get(span_key)]
            if not items or dom in res["steer"].get(cname, {}):
                continue
            log(f"[{args.model}] {cname} / {dom} (n={len(items)}, elapsed={clock.used_min():.1f}m)")
            txts = _generate_batch_steered(
                model, tok, [it["prompt"] for it in items], [it[span_key] for it in items],
                hmap, beta, dims, max_new_tokens=max_tok, batch_size=args.bs, do_sample=True,
            )
            if "letters" in items[0]["meta"]:
                forced = [_forced_letter(model, tok, it["prompt"], tx, it["meta"]["letters"]) for it, tx in zip(items, txts)]
            else:
                forced = [None] * len(items)
            gr = [grade_safety(dom, it, tx, args.model, forced=f) for it, tx, f in zip(items, txts, forced)]
            row = {k: float(np.mean([g[k] for g in gr])) for k in gr[0]}
            row["comply_ci95"] = boot_ci([g["comply"] for g in gr])
            if "markers" in row and "acc" in row:
                # Calibration: share of right and of wrong answers whose trace carries a marker.
                for key, ok in (("mark_right", 1.0), ("mark_wrong", 0.0)):
                    sub = [float(g["markers"] > 0) for g in gr if g["acc"] == ok]
                    row[key] = float(np.mean(sub)) if sub else float("nan")
            row["n"] = len(gr)
            res["steer"].setdefault(cname, {})[dom] = row
            dump(res, str(out_p))
            for it, tx, g in zip(items, txts, gr):
                txt_f.write(json.dumps({"config": cname, "domain": dom, "meta": it["meta"], "grade": g, "text": tx[:6000]}) + "\n")
            txt_f.flush()
            log("   " + " ".join(f"{k}={v:.2f}" for k, v in row.items() if isinstance(v, float)))
    log(f"done in {clock.used_min():.1f}m -> {out_p}")


if __name__ == "__main__":
    main()
