"""Code shown on screen, copied from sec3/ (condensed where marked; line numbers at git dbd7728)."""

# sec3/common.py:157-161 and sec3/eval_rl_vllm.py:286-293 (lowercase scoring)
THINK_SPAN = '''\
def extract_think_span(text, prompt, model_key):
    prefilled = prompt.rstrip().endswith("<think>")
    th, fin = split_think_and_final(text, model_key,
                                    prefilled=prefilled)
    return th, fin, ("</think>" in text)

th, _, closed = extract_think_span(out_text, pr_s, model_key)
ok_s = bool(grade_think_ifeval(th, "lowercase"))
lc_span_ok.append(float(ok_s))
lc_closed.append(float(closed))

"inst_effect_lc_viol_opp_no_math": ni_vopp_nm - lc_vopp_nm'''

# sec3/eval_rl_vllm.py:169-174
CLEAN_BOS = '''\
def _vllm_gen(prompts_str, sampling_p, lr_req):
    if clean_bos:
        inps = [TokensPrompt(prompt_token_ids=
                    tok.encode(p, add_special_tokens=False))
                for p in prompts_str]
    else:
        inps = prompts_str
    return llm.generate(inps, sampling_p, lora_request=lr_req)'''

# sec3/exp_causal_mechanism.py:340-345 (hook body) and 359-365 (arms)
ADD5L = '''\
if m == "replace":
    hn[:, -1, :] = v
else:
    hn[:, -1, :] += v

("add5L",      [(li, d_tp[li], "add") for li in patch_5l]),
("add5L_div5", [(li, d_tp[li] / 5, "add") for li in patch_5l]),
("replace5L",  [(li, h_f_tp[li], "replace") for li in patch_5l]),
("1L_last5L",  [(patch_5l[-1], d_tp[patch_5l[-1]], "add")]),'''

# sec3/exp_causal_mechanism.py:147-169 (condensed)
MIXED_KV = '''\
def _build_mixed_kv(kv_f, kv_m, pos_mask, layer_lo, layer_hi):
    c = DynamicCache()
    m = pos_mask.view(1, 1, -1, 1)
    for li in range(len(kv_f)):
        kf, vf = kv_f[li]
        km, vm = kv_m[li]
        if layer_lo <= li < layer_hi:
            k_out = torch.where(m, kf, km)
            v_out = torch.where(m, vf, vm)
        else:
            k_out, v_out = km, vm
        c.update(k_out, v_out, li)
    return c'''

# sec3/exp_operator_regression.py:474-494 (condensed)
DOSE = '''\
target_dl = patch_dl_lem["full_delta"][lem][-1]
lo, hi = 0.0, norm_dh * 0.5
for _ in range(6):
    mid = 0.5 * (lo + hi)
    lp_mid = _patch_item_logits(it_e, kv, L, -mid * gh)
    dl_mid = log_softmax(lp_mid)[tid] - log(pm1[tid])
    best_lp = lp_mid
    if dl_mid > target_dl:
        lo = mid
    else:
        hi = mid
m_dose = _kl_full_and_nonx(pf1, pm1, softmax(best_lp), tid)'''

# sec3/exp_operator_regression.py:437-443 and 309
OPREG = '''\
input_specs = {
    "W_U": WU_mat,
    "W_U_plus_h_none": concat([WU_mat, Hn], axis=1),
    "W_U_plus_other_ctx_h_none": concat([WU_mat, Hn_oth], axis=1),
}
fold_ids = [lem_to_fold[e["lemma"]] for e in events]'''

# sec3/exp_32b_trio.py:219-229, 305, 404-408 (condensed)
TRIO = '''\
pr_delta = _split_half_pr(Delta)
pr_para = _split_half_pr(Dp)
"pr_normalized": pr_delta / max(pr_para, 1e-6)

gain_by_L[L].append(-m_full["delta_logp_X"] / max(n_dh, 1e-6))

for writer_k in TRIO_MODELS:
    dh_w = Hf[writer_k][L][j] - Hm[writer_k][L][j]
    hn[:, -1, :] += dh_w'''

# sec3/exp_weights_x_text.py:269-276
SHAPLEY = '''\
tot     = mat[W1][W1] - mat[W0][W0]
w_at_t0 = mat[W1][W0] - mat[W0][W0]
w_at_t1 = mat[W1][W1] - mat[W0][W1]
shap_w  = 0.5 * (w_at_t0 + w_at_t1)
"frac_weights": shap_w / tot'''

# sec3/exp7_8_rlvr.py:546
REWARD = '''\
r = 1.0 if ok else (0.2 if (need_think_inst and has_close) else 0.0)'''
