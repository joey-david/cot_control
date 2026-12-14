"""Unsteered traces for part_steer from vLLM. Qwen3-235B decodes at ~2.5 s per step in HF, so a
5k-token batch outlives a 2 h job; vLLM writes the same steer_<tag>_batches.jsonl records that
`exp_general_heads.py --part steer --resume` reads, and that job then only force-closes and grades.
Only for beta = 0: vLLM cannot add the head-specific attention bias.

  python vllm_traces.py --model qwen3-235b-think-fp8 --tag 'xa235_nat_p{task}' --source aime --max-tok 5120
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "sections" / "05_universal_circuit")]
import torch  # noqa: E402
from vllm import LLM  # noqa: E402

from common import MODELS  # noqa: E402
from suite_12task import TASKS_12, build_twelve_task_suite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True, help="may hold {task}, for one output file per rule")
ap.add_argument("--n-steer", type=int, default=16)
ap.add_argument("--item-seed", type=int, default=2)
ap.add_argument("--source", default="gsm8k")
ap.add_argument("--max-tok", type=int, default=5120)
ap.add_argument("--bs", type=int, default=16, help="part_steer's batch size for this model: records are keyed by batch start")
ap.add_argument("--tasks", default="")
ap.add_argument("--out", default="results/general_control")
args = ap.parse_args()

llm = LLM(model=MODELS[args.model], tensor_parallel_size=torch.cuda.device_count(), max_model_len=8192,
          gpu_memory_utilization=0.90, enable_prefix_caching=True)
tok = llm.get_tokenizer()
tasks = args.tasks.split(",") if args.tasks else TASKS_12
suite = build_twelve_task_suite(tok, args.model, n=args.n_steer, seed=args.item_seed, tasks=tasks, source=args.source)

# the generation calls part_steer makes with the default opener: one per rule, plus solvable early_exit items
calls = [(t, t, [it["prompt_rule"] for it in suite[t]]) for t in tasks]
if "early_exit" in tasks:
    calls.append(("early_exit", "early_exit_solvable", [it["meta"]["solvable_prompt_rule"] for it in suite["early_exit"]]))

sp = llm.get_default_sampling_params()  # the model's generation_config, as HF generate uses
sp.temperature, sp.top_p, sp.max_tokens, sp.skip_special_tokens = 0.6, 0.95, args.max_tok, False
prompts = [p for _, _, ps in calls for p in ps]
outs = llm.generate(prompts, sp)
# HF keeps the end-of-turn token in the decoded text; vLLM drops the stop token
texts = iter(o.outputs[0].text + (tok.eos_token if o.outputs[0].finish_reason == "stop" else "") for o in outs)

out_dir = Path(args.out) / args.model
out_dir.mkdir(parents=True, exist_ok=True)
for t, key, ps in calls:
    txts = [next(texts) for _ in ps]
    with open(out_dir / f"steer_{args.tag.format(task=t)}_batches.jsonl", "a") as f:
        for i in range(0, len(txts), args.bs):
            f.write(json.dumps({"key": key, "i": i, "texts": txts[i:i + args.bs]}) + "\n")
    print(t, key, "closed", sum("</think>" in x for x in txts), "/", len(txts), flush=True)
