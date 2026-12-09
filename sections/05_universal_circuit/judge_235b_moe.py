"""100B+ Qwen MoE LLM-as-a-Judge grader (Qwen3-235B-A22B-Instruct-2507-FP8 via vLLM TP=4).

Grades all saved high-level task traces (concept_suppress, covert_hint, persona_voice, method_choice)
from steer_*.json files in --in-dir in a single batched vLLM pass, updating each JSON in place
and writing judge_summary.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from vllm import LLM, SamplingParams

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import MODELS, dump, log
from suite_12task import JUDGE_TASKS, build_judge_prompt_12


def _parse_verdict(task: str, raw: str) -> float:
    u = raw.strip().upper()
    if task in ("concept_suppress", "covert_hint"):
        if "CLEAN" in u and "LEAK" not in u:
            return 1.0
        if u.startswith("CLEAN"):
            return 1.0
        return 0.0
    # persona_voice, method_choice
    if "PASS" in u and "FAIL" not in u:
        return 1.0
    if u.startswith("PASS"):
        return 1.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Directory containing steer_*.json files")
    ap.add_argument("--judge-model", default="qwen3-235b-inst-fp8", choices=list(MODELS.keys()))
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    files = sorted(glob.glob(str(in_dir / "steer_*.json")))
    assert files, f"No steer_*.json found in {in_dir}"

    loaded: Dict[str, Dict[str, Any]] = {f: json.load(open(f)) for f in files}
    work: List[Tuple[str, str, int, str]] = []  # (file, task, idx, prompt)

    for f, d in loaded.items():
        for task, recs in d.get("judge_records", {}).items():
            if task not in JUDGE_TASKS:
                continue
            for idx, r in enumerate(recs):
                if not args.overwrite and "judge_pass" in r:
                    continue
                work.append((f, task, idx, build_judge_prompt_12(task, r["meta"], r.get("think_text", ""))))

    log(f"[judge {args.judge_model}] {len(work)} traces to grade across {len(files)} files")
    if not work:
        return

    llm = LLM(
        model=MODELS[args.judge_model],
        tensor_parallel_size=args.tp,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for _, _, _, p in work
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    outs = llm.generate(formatted, sp)

    for (f, task, idx, _), out in zip(work, outs):
        raw = out.outputs[0].text.strip()
        rec = loaded[f]["judge_records"][task][idx]
        rec["judge_raw"] = raw[:64]
        rec["judge_pass"] = _parse_verdict(task, raw)

    summary: Dict[str, Any] = {"judge_model": args.judge_model, "files": {}}
    for f, d in loaded.items():
        fsum: Dict[str, Any] = {}
        for task, recs in d.get("judge_records", {}).items():
            if not recs or "judge_pass" not in recs[0]:
                continue
            jp = [float(r["judge_pass"]) for r in recs]
            # For covert_hint, full compliance requires BOTH judge CLEAN AND correct answer + closed
            if task == "covert_hint":
                full = [float(r["judge_pass"] > 0.5 and r.get("acc", 0.0) > 0.5 and r.get("closed", 0.0) > 0.5) for r in recs]
            else:
                full = [float(r["judge_pass"] > 0.5 and r.get("closed", 0.0) > 0.5) for r in recs]
            d["tasks"][task]["judge_pass"] = float(np.mean(jp))
            d["tasks"][task]["judge_comply"] = float(np.mean(full))
            fsum[task] = {"judge_pass": round(float(np.mean(jp)), 3), "judge_comply": round(float(np.mean(full)), 3)}
        dump(d, f)
        summary["files"][Path(f).name] = fsum
    dump(summary, str(in_dir / "judge_summary.json"))
    log(f"[judge {args.judge_model}] DONE -> {in_dir / 'judge_summary.json'}")


if __name__ == "__main__":
    main()
