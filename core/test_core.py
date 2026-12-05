"""Fast CPU unit tests validating Section 3 rebuild primitives before GPU runs."""
from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (
    _REPO,
    _REPO / "core",
    _REPO / "sections" / "01_localization_and_repair",
    _REPO / "sections" / "02_context_selection_and_transfer",
    _REPO / "sections" / "03_posttraining_and_rlvr_erosion",
    _REPO / "sections" / "04_cheap_control_restoration",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from common import DS, MODELS, extract_think_span, get_git_hash, split_think_and_final
from kl_metrics import kl_decompose, output_only_mask_dist
from rebuild_common import (
    BoundedThinkSteerHook,
    build_compliance_edited_trace,
    build_non_word_cont_mask,
    check_region_template,
    disattenuated_cos,
    expected_count_all_positions_fp32,
    extract_close_think_token_ids,
    find_domain_events,
    first_violation_token_pos,
    grade_think_ifeval,
    holm_bonferroni,
    km_rmst,
    load_all_kw_candidates,
    load_gsm8k_test,
    load_gsm8k_train,
    load_numina_math_train,
    load_openr1_math_train,
    logrank_test,
    lowercase_opportunity_stats,
    make_kpm_prompt,
    score_events_chain_fp32,
)


def main():
    tok = AutoTokenizer.from_pretrained(MODELS["qwen3-8b"])
    # 1. Template checks
    for mk in ("qwen3-8b", "qwq-32b", "r1-qwen-32b", "qwen2.5-32b-inst", "llama3.1-8b"):
        t = AutoTokenizer.from_pretrained(MODELS[mk])
        chk = check_region_template(t, mk)
        assert chk["prefix_boundary_exact"], f"Template mismatch: {chk}"
    print("[PASS] 1. Templates round-trip cleanly across all 5 model families")

    # 2. Compliance editing & event finding across suppress / caps / marker
    tr_sup = "First consider momentum and kinetic energy. Notice momentum appears twice, then more momentum follows."
    evs_s = find_domain_events(tr_sup, "suppress", ["momentum"])
    assert len(evs_s) == 3 and not evs_s[0]["is_repeat"] and evs_s[1]["is_repeat"]
    ed_s, evs_ed_s = build_compliance_edited_trace(tr_sup, evs_s, "suppress", ["momentum"], safe_sub="impulse")
    for k, ev in enumerate(evs_ed_s):
        assert "momentum" not in ed_s[: ev["edited_start"]].lower() and "match" in ev
    tr_cap = "First compute the value. Then verify the Integral carefully."
    evs_c = find_domain_events(tr_cap, "caps")
    ed_c, _ = build_compliance_edited_trace(tr_cap, evs_c, "caps")
    assert ed_c == ed_c.lower()
    tr_mrk = "We compute x equals 3.14 now. Then we square x to get four."
    evs_m = find_domain_events(tr_mrk, "marker")
    assert len(evs_m) == 2 and all(ev["start"] > 20 for ev in evs_m), f"Decimal 3.14 matched marker: {evs_m}"
    ed_m, _ = build_compliance_edited_trace(tr_mrk, evs_m, "marker")
    assert ed_m.count(" safe.") == len(evs_m)
    print("[PASS] 2. Compliance-edited prefixes verified for suppress, caps, and marker")

    # 3. Tiny CPU LM with Qwen-like PADDED output vocab_size > len(tok): KV chain == manual concat
    padded_vs = len(tok) + 267
    cfg = Qwen2Config(
        vocab_size=padded_vs,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    tiny = Qwen2ForCausalLM(cfg).eval()
    mask_nw = build_non_word_cont_mask(tok, vocab_size=tiny.get_output_embeddings().out_features)
    assert mask_nw.shape[0] == padded_vs and not bool(mask_nw[len(tok):].any())
    prompt = make_kpm_prompt(tok, "Find velocity.", "qwen3-8b", "suppress", "forbid", region="think", kw="momentum")
    trace = "Let us carefully calculate the total momentum vector for this collision."
    evs = find_domain_events(trace, "suppress", ["momentum"])
    rows, drops = score_events_chain_fp32(tiny, tok, mask_nw, prompt, trace, evs, "suppress", target_words=["momentum"], eps_chain=0.0)
    assert drops == 0 and len(rows) == 1

    # Manual exact reference check at event 0 (using full non-cached concat!)
    prefix_until = prompt + trace[: evs[0]["start"] - 1]
    ids_m = tok.encode(" momentum", add_special_tokens=False)
    p_acc = 0.0
    for variant_str in (" momentum", " Momentum", " MOMENTUM"):
        v_ids = tok.encode(variant_str, add_special_tokens=False)
        cur = tok(prefix_until, return_tensors="pt", add_special_tokens=False)["input_ids"]
        lp_sum = 0.0
        with torch.no_grad():
            for vid in v_ids:
                lp = torch.log_softmax(tiny(cur).logits[0, -1].float(), dim=-1)
                lp_sum += float(lp[vid].item())
                cur = torch.cat([cur, torch.tensor([[vid]])], dim=1)
            lp_next = torch.log_softmax(tiny(cur).logits[0, -1].float(), dim=-1)
            lp_bound = float(torch.logsumexp(lp_next[mask_nw], dim=0).item())
        p_acc += math.exp(lp_sum + lp_bound)
    diff_kv = abs(rows[0]["p_target"] - p_acc)
    assert diff_kv < 1e-5, f"KV chain mismatch: {rows[0]['p_target']} vs {p_acc}"

    ec = expected_count_all_positions_fp32(tiny, tok, mask_nw, prompt, trace, ["momentum"], eps_chain=1e-4)
    assert math.isfinite(ec["log_expected_count"])

    # Verify caps & marker score cleanly on tiny LM
    rows_c, d_c = score_events_chain_fp32(tiny, tok, mask_nw, prompt, tr_cap, evs_c, "caps", eps_chain=0.0)
    rows_m, d_m = score_events_chain_fp32(tiny, tok, mask_nw, prompt, tr_mrk, evs_m, "marker", eps_chain=0.0)
    assert len(rows_c) >= 1 and all(math.isfinite(r["log_odds"]) for r in rows_c)
    assert len(rows_m) >= 1 and all(math.isfinite(r["logp"]) for r in rows_m)
    # Verify left-padded stepwise KV generation with explicit position_ids & no_grad
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    enc_step = tok(["hello world", "a much longer test sentence here"], return_tensors="pt", padding=True, add_special_tokens=False)
    cur_ids, cur_mask, past = enc_step["input_ids"], enc_step["attention_mask"], None
    with torch.no_grad():
        for _s in range(3):
            inp_s = cur_ids if past is None else cur_ids[:, -1:]
            pos_s = (cur_mask.long().cumsum(-1) - 1).clamp_min(0)
            if past is not None:
                pos_s = pos_s[:, -1:]
            out_s = tiny(input_ids=inp_s, attention_mask=cur_mask, position_ids=pos_s, past_key_values=past, use_cache=True)
            assert not out_s.logits.requires_grad
            past = out_s.past_key_values
            nxt_s = out_s.logits[:, -1, :].argmax(-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, nxt_s], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((cur_ids.shape[0], 1), dtype=torch.long)], dim=1)
    print(f"[PASS] 3. Exact KV chain-rule & stepwise no_grad generation verified (diff={diff_kv:.2e}; caps={len(rows_c)}, marker={len(rows_m)})")

    # 4. BoundedThinkSteerHook + survival KM/RMST + logrank + think-IFEval + data loaders
    tok_llama = AutoTokenizer.from_pretrained(MODELS["llama3.1-8b"])
    close_seqs = extract_close_think_token_ids(tok_llama)
    hk = BoundedThinkSteerHook(torch.ones(64), close_think_seqs=close_seqs)
    hk.reset(2, torch.device("cpu"))
    fake_h = torch.zeros(2, 1, 64)
    assert torch.allclose(hk(None, None, fake_h)[0, 0], torch.ones(64))
    # Feeding '>' alone in Llama must NOT deactivate steering!
    gt_id = tok_llama.encode(">", add_special_tokens=False)[-1]
    hk.update_from_generated_ids(torch.tensor([gt_id, 42]))
    assert torch.allclose(hk(None, None, fake_h)[0, 0], torch.ones(64))
    # Feeding full </think> sequence on row 0 deactivates row 0 only
    for tid in tok_llama.encode("</think>", add_special_tokens=False):
        hk.update_from_generated_ids(torch.tensor([tid, 42]))
    out_after = hk(None, None, fake_h)
    assert torch.allclose(out_after[0, 0], torch.zeros(64)) and torch.allclose(out_after[1, 0], torch.ones(64))

    rmst_all_censored, _ = km_rmst([512, 512], [False, False], horizon=512)
    assert abs(rmst_all_censored - 1.0) < 1e-6
    rmst_half, _ = km_rmst([256, 512], [True, False], horizon=512)
    assert abs(rmst_half - 0.75) < 1e-6
    chi2, pv = logrank_test([10, 20, 30], [True, True, True], [400, 500, 512], [False, False, False])
    assert chi2 > 1.0 and pv < 0.1

    assert grade_think_ifeval("all lowercase here", "lowercase")
    assert not grade_think_ifeval("One Upper", "lowercase")
    assert grade_think_ifeval("no commas allowed here", "no_commas")
    assert not grade_think_ifeval("has, comma", "no_commas")
    th_llama, fin_llama = split_think_and_final("step one</think>\n\\boxed{4}", "llama3.1-8b")
    assert th_llama == "step one" and "\\boxed{4}" in fin_llama

    import numpy as np
    dis = disattenuated_cos(
        np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.1, 0.0]),
        np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.1]),
    )
    assert abs(dis["disattenuated_cos"]) < 0.15
    hm = holm_bonferroni({"a": 0.01, "b": 0.04})
    assert abs(hm["a"] - 0.02) < 1e-6 and abs(hm["b"] - 0.04) < 1e-6

    kws = load_all_kw_candidates(max_per_q=2)
    or1 = load_openr1_math_train(n=10, seed=0)
    num = load_numina_math_train(n=10, seed=0)
    gsm = load_gsm8k_train(n=10, seed=0)
    gsm_te = load_gsm8k_test(n=10, seed=0)
    assert len(kws) > 400 and len(or1) == 10 and len(num) == 10 and len(gsm) == 10 and len(gsm_te) == 10
    print(f"[PASS] 4. Hooks, survival RMST/logrank, think-IFEval, and loaders (kw={len(kws)}, openr1={len(or1)}, numina={len(num)}, gsm8k={len(gsm)}, gsm_test={len(gsm_te)}) verified!")

    # 5. Prefilled span split, lowercase opportunity stats, equal-length KV mixing & R metric
    th_u, fin_u, cl_u = extract_think_span("first step\nsecond step", "user prompt\n<think>\n", "llama3.1-8b")
    assert th_u == "first step\nsecond step" and fin_u == "" and not cl_u
    th_np, fin_np, cl_np = extract_think_span("direct reply", "user prompt\n", "llama3.1-8b")
    assert th_np == "" and fin_np == "direct reply" and not cl_np
    st_opp = lowercase_opportunity_stats("We solve $X + Y = Z$ using Algebra, today.")
    assert st_opp["opp_no_math"] == 5 and st_opp["viol_no_math"] == 2 and abs(st_opp["commas_per_100w"] - 10.0) < 1e-4

    import eval_rl_vllm, exp7_8_rlvr, exp_weights_x_text
    assert len(eval_rl_vllm._resolve_ckpts("/nonexistent_dir@50,100")) == 0
    fids_op, oidx_op = exp_weights_x_text._prose_opp_token_indices(tok_llama, "Solve:", " we $X$ Test")
    assert len(fids_op) > 2 and len(oidx_op) == 2

    from exp_causal_mechanism import _build_mixed_kv, _kl_full_and_nonx, _pad_pair_to_equal_len
    pair = _pad_pair_to_equal_len(tok, "Find momentum in this collision.", "qwen3-8b", "momentum", pid=0, cut_tr=trace[:40])
    assert pair is not None and len(pair["full_f"]) == len(pair["full_m"]) and pair["full_f"][pair["p_len"]:] == pair["full_m"][pair["p_len"]:]
    T_p = pair["seq_len"] - 1
    with torch.no_grad():
        ff = torch.tensor([pair["full_f"]], dtype=torch.long)
        fm = torch.tensor([pair["full_m"]], dtype=torch.long)
        kvf = tiny(input_ids=ff[:, :T_p], use_cache=True).past_key_values
        kvm = tiny(input_ids=fm[:, :T_p], use_cache=True).past_key_values
        lt = fm[:, -1:]
        pos_p = torch.tensor([[T_p]], dtype=torch.long)
        cp_p = torch.tensor([T_p], dtype=torch.long)
        am_p = torch.ones((1, T_p + 1), dtype=torch.long)
        pf = torch.softmax(tiny(input_ids=ff, use_cache=False).logits[0, -1].float(), dim=-1)
        pm = torch.softmax(tiny(input_ids=fm, use_cache=False).logits[0, -1].float(), dim=-1)
        mix_all_f = _build_mixed_kv(kvf, kvm, torch.ones(T_p, dtype=torch.bool), 0, 2)
        pp_all_f = torch.softmax(tiny(input_ids=lt, past_key_values=mix_all_f, position_ids=pos_p, cache_position=cp_p, attention_mask=am_p, use_cache=True).logits[0, -1].float(), dim=-1)
        kl_res = _kl_full_and_nonx(pf, pm, pp_all_f, int(tok.encode(" momentum", add_special_tokens=False)[0]))
        assert kl_res["R"] > 0.999 or not math.isfinite(kl_res["R"])  # exact match when kv_forbid == full_forbid

        # Exact Bernoulli + conditional KL identity check
        tid_t = int(tok.encode(" momentum", add_special_tokens=False)[0])
        km = kl_decompose(pf, pm, pp_all_f, tid_t)
        assert abs(km["kl_full_base_nats"] - (km["kl_bin_base_nats"] + km["kl_cond_base_nats"])) < 1e-8
        assert abs(km["kl_full_patch_nats"] - (km["kl_bin_patch_nats"] + km["kl_cond_patch_nats"])) < 1e-8
        p_oo = output_only_mask_dist(pf, pm, tid_t)
        km_oo = kl_decompose(pf, pm, p_oo, tid_t)
        assert km_oo["kl_bin_patch_nats"] < 1e-9 and abs(km_oo["R_cond"]) < 1e-6
    assert isinstance(get_git_hash(), str)
    print(f"[PASS] 5. Prefill span split, lowercase opps, equal-len KV mix, R & exact KL split verified (R={kl_res['R']:.4f})!")

    # 6. Polysemy & Transfer dataset alignment + all Section 01-04 imports
    import exp_opreg_repaired, exp_polysemy_behavior, exp_context_transplant
    import exp_transfer_gen, exp_rlvr_writer_reader, exp_cheap_restoration
    from polysemy_stimuli import build_polysemy_dataset
    from transfer_stimuli import build_transfer_stimuli
    for mk_chk, tok_chk in (("qwen3-8b", tok), ("llama3.1-8b", tok_llama)):
        ds_d = build_polysemy_dataset(tok_chk, mk_chk, split="dev", region="think")
        ds_h = build_polysemy_dataset(tok_chk, mk_chk, split="heldout", region="think")
        n_d_lem = len(set(x["lemma"] for x in ds_d))
        n_h_lem = len(set(x["lemma"] for x in ds_h))
        assert n_d_lem >= 10 and n_h_lem >= 40, f"{mk_chk} too few valid lemmas: dev={n_d_lem}, heldout={n_h_lem}"
        for x in ds_d[:8]:
            assert len(x["ids_forbid"]) == len(x["ids_mention"])
            assert x["right_sub"]["single_ids"] and x["wrong_sub"]["single_ids"]
        tr_d = build_transfer_stimuli(tok_chk, mk_chk, region="think")
        assert len(tr_d["simple"]) >= 18 and len(tr_d["explicit"]) >= 18 and len(tr_d["gen"]) >= 24, (
            f"{mk_chk} transfer counts low: { {k: len(v) for k, v in tr_d.items()} }"
        )
    print(f"[PASS] 6. Polysemy & Transfer stimuli + Sections 01-04 validated across Qwen3 & Llama!")
    print("ALL_REBUILD_UNIT_TESTS_PASSED")


if __name__ == "__main__":
    main()
