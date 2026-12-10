"""Stage 1 Selectivity Fix: Fixed Controllability/Metacognition Heads Relative to Usual Reasoning Impact.

Fixes all four methodological flaws of raw top-k head analysis:
  1. Disjoint fit vs. held-out items: I_ctrl comes from Stage-1 seed=0 items, I_base from fit split of
     obj_math/obj_prose; ALL causal tests run on completely unseen held-out items (suite seed=999 & held-out
     math/prose split) + Leave-One-Domain-Out (LODO) head selection.
  2. Usual-importance normalization: measures every head's usual causal impact I_base(L, H) on unconstrained
     math reasoning and non-reasoning prose via 2-point mean-ablation IG, then isolates fixed control-selective
     heads via log-OLS residualization S_resid(L, H) = log(1+I_ctrl) - (a + b*log(1+I_base)).
  3. Strong counterfactuals: compares selective_32 against:
       - importance_matched_32 (same layer AND matched I_base usual importance — the gold-standard control!)
       - general_32            (top-32 usual-reasoning heavy-hitters by I_base)
       - raw_32                (old unnormalized top-32 by I_ctrl)
       - random_32             (layer-matched random)
  4. Stable effect metrics: reports raw delta log-odds (nats, 95% CI) and ratio-of-means with bootstrap CI
     (NEVER unstable per-item ratios), plus free-generation 5-domain compliance & unconstrained accuracy.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "core"), str(_ROOT / "sections" / "05_universal_circuit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import Clock, MODELS, boot_ci, dump, extract_answer, get_git_hash, log, same
from rebuild_common import load_gsm8k_test, render_region_prompt
from exp_stage1_circuit import (
    DOMAINS,
    _forward_head_patch,
    _generate_batch_steered,
    _group_by_layer,
    _heads_to_mask,
    _layer_matched_random_mask,
    _layers,
    _log_odds,
    _model_dims,
)
from suite_5domain import build_five_domain_suite, grade_free_gen


PROSE_TOPICS = [
    ("photosynthesis", "Plants convert sunlight into chemical energy through a sequence of reactions inside specialized organelles called chloroplasts. In the light-dependent stage, chlorophyll absorbs photons and splits water molecules, releasing oxygen while generating ATP and NADPH. These energy carriers then drive the Calvin cycle, which fixes atmospheric carbon dioxide into"),
    ("printing_press", "Before movable metal type appeared in fifteenth-century Europe, books were copied laboriously by hand in monastic scriptoria. Johannes Gutenberg combined oil-based ink, an adjustable hand mold for casting uniform metal letters, and a modified wooden screw press. Within decades, workshops across Germany, Italy, and France dramatically lowered the cost of"),
    ("water_cycle", "Solar radiation warms oceans, lakes, and rivers, causing liquid water to evaporate and rise as invisible vapor into the troposphere. As moist air ascends and expands, it cools until water vapor condenses around microscopic dust particles to form clouds. When droplets grow heavy enough to overcome updrafts, they fall back to the surface as"),
    ("plate_tectonics", "Earth's rigid outer shell is broken into roughly a dozen major tectonic plates that glide slowly atop the hotter, more ductile asthenosphere below. Along mid-ocean ridges, upwelling magma solidifies to create fresh oceanic crust and pushes neighboring plates apart. Where dense oceanic lithosphere collides with a lighter continent, it dives downward into the"),
    ("roman_aqueducts", "Roman engineers supplied densely populated cities with fresh spring water by building gravity-fed channels that maintained a gentle, continuous slope over tens of kilometers. Most of the conduit ran underground through stone-lined trenches to protect the supply from heat and contamination. Only when crossing deep valleys did builders erect the iconic tiered stone"),
    ("immune_system", "When bacteria or viruses breach the body's physical barriers, innate immune cells respond within minutes by recognizing conserved molecular patterns on the invader's surface. Macrophages engulf foreign debris and release chemical signals that recruit additional defenders to the site of infection. Meanwhile, dendritic cells carry protein fragments to nearby lymph nodes to activate"),
    ("silk_road", "Far from being a single paved highway, the ancient Silk Road consisted of shifting caravan tracks linking oasis towns across Central Asia. Merchants rarely traveled the entire span from Chang'an to the Mediterranean; instead, goods changed hands repeatedly at bustling regional markets. Alongside silk textiles, spices, and glassware, travelers carried"),
    ("steam_engine", "Early mine pumps built by Thomas Newcomen wasted enormous quantities of coal because the main cylinder had to be heated and cooled on every stroke. James Watt recognized that condensing the exhaust steam in a separate chamber kept the working cylinder continuously hot. Paired with rotary gearing, this efficiency leap allowed factories to move away from"),
    ("ocean_currents", "Surface winds push vast gyres of seawater across the ocean basins, while Earth's rotation deflects their paths rightward in the northern hemisphere and leftward in the south. Deeper circulation is governed by differences in temperature and salinity, as cold, salty polar water sinks and flows along the abyssal floor. Together, these currents redistribute"),
    ("pollination", "Flowering plants depend on wind, water, or animal partners to transfer pollen grains from male anthers to receptive stigmas. Bees and butterflies locate nectar-rich blossoms using ultraviolet petal patterns and floral scents that guide them straight to the pollen source. As insects forage from bloom to bloom, pollen clings to their bodies and enables"),
    ("bridge_arches", "Stone arch bridges remain standing for centuries because their curved geometry converts vertical downward loads into compression forces pushed along the ring of wedge-shaped blocks. Each stone presses tightly against its neighbors until the thrust reaches massive abutments anchored into the riverbanks. Unlike flat beams, masonry arches resist"),
    ("sound_waves", "When a violin string vibrates, it alternately compresses and rarefies the surrounding air molecules, launching a longitudinal pressure wave outward in all directions. The frequency of those oscillations determines the musical pitch we perceive, while their amplitude governs loudness. Because sound relies on particle collisions, it travels faster through dense"),
    ("fermentation", "In the absence of oxygen, yeast cells break down simple sugars through anaerobic fermentation to sustain their energy needs. During bread baking, carbon dioxide gas released by the yeast gets trapped inside elastic gluten networks, causing the dough to rise before oven heat sets the crumb. In brewing and winemaking, the same biochemical pathway produces"),
    ("migration", "Every autumn, millions of songbirds depart northern breeding grounds before freezing temperatures eliminate their insect food supply. To navigate thousands of kilometers across unfamiliar coasts and deserts, migrants integrate the position of the sun, star patterns around the celestial pole, and subtle variations in Earth's magnetic"),
    ("glassmaking", "Common soda-lime glass is made by melting pure silica sand together with sodium carbonate to lower the melting point and limestone to stabilize the finished material. Once heated above fourteen hundred degrees Celsius, the molten mixture becomes a viscous liquid that artisans can blow, mold, or float onto molten tin. As it cools rapidly, the atoms freeze without forming a regular"),
    ("lightning", "Inside towering thunderclouds, vigorous updrafts carry light ice crystals upward while heavier hail pellets fall toward the cloud base, exchanging electric charge on every collision. Over minutes, the upper cloud accumulates strong positive charge while the lower region becomes negatively charged relative to the ground beneath. When the electric field finally overcomes air's insulating strength, a stepped leader races downward to trigger"),
    ("coral_reefs", "Stony corals build expansive limestone reefs over millennia by secreting calcium carbonate skeletons beneath their living polyps. Inside coral tissues, microscopic photosynthetic algae supply sugars that accelerate skeletal growth in clear, nutrient-poor tropical seas. When ocean temperatures stay abnormally warm for weeks, corals expel these algal partners and undergo"),
    ("glaciers", "Where winter snowfall exceeds summer melting year after year, buried snow compacts into dense glacial ice that begins to deform and creep downhill under its own weight. As the moving tongue of ice scrapes across bedrock, embedded boulders grind deep striations and pluck loose fragments from valley walls. Over thousands of years, alpine glaciers reshape sharp river canyons into"),
    ("telescopes", "Astronomical telescopes improve on the unaided eye primarily by using a wide objective lens or parabolic mirror to collect far more faint starlight. Larger apertures also sharpen angular resolution, allowing observers to separate closely spaced binary stars or faint planetary rings. Because glass lenses bend different colors by slightly different angles, modern observatories rely on"),
    ("vaccines", "Vaccines prepare the adaptive immune system by presenting a harmless fragment or weakened form of a pathogen without triggering severe illness. Specialized B cells learn to synthesize high-affinity antibodies while memory T cells persist in circulation for years afterward. When the real infectious agent later enters the body, this primed defense mounts a rapid response that prevents"),
    ("compass", "Early Chinese navigators discovered that a sliver of naturally magnetized lodestone floating on water reliably aligns itself along the north-south axis. By mounting a magnetized iron needle over a marked compass rose, sailors could hold a steady heading even beneath overcast skies far from any landmark. Combined with astrolabes and portolan charts, magnetic navigation unlocked"),
    ("tides", "Ocean tides rise and fall twice daily because the Moon's gravitational pull tugs more strongly on the near side of Earth's oceans than on the solid planet's center. On the opposite side of the globe, inertia produces a matching outward bulge of seawater. When the Sun and Moon align during new and full moons, their combined gravity produces unusually high"),
    ("fiber_optics", "Optical fibers carry gigabits of information across continents as rapid pulses of laser light traveling inside hair-thin strands of ultrapure glass. Because the inner glass core has a higher refractive index than its surrounding cladding, light rays striking the boundary at shallow angles bounce back inside by total internal reflection. Unlike copper wires, glass fibers suffer very little"),
    ("hibernation", "Before winter cold locks away insects and berries, ground squirrels and marmots accumulate thick reserves of body fat and retreat into insulated underground burrows. During deep torpor, their heart rate drops to a few beats per minute and core body temperature falls close to freezing, slashing metabolic demand by more than ninety percent. Every week or two, hibernators briefly warm up to"),
    ("blood_flow", "The human heart functions as a paired muscular pump driving blood along two closed loops in continuous sequence. Oxygen-poor venous blood enters the right atrium, passes to the right ventricle, and is propelled to the lungs to release carbon dioxide and absorb fresh oxygen. Returning through the left chambers, oxygen-rich blood is ejected into the aorta to nourish"),
    ("wind_turbines", "Modern wind turbines capture kinetic energy from moving air using long aerodynamic blades shaped much like aircraft wings. As wind flows across the curved airfoil, lower pressure on the downwind side generates lift that turns the central rotor shaft. Inside the nacelle atop the tower, a gearbox and electromagnetic generator convert that slow rotation into"),
    ("fossils", "Most dead organisms decay completely before leaving any trace, so fossilization requires rapid burial beneath fine mud, volcanic ash, or river silt that excludes oxygen. Over millions of years, mineral-rich groundwater percolates through porous bone or wood, gradually replacing original organic tissues atom by atom with silica or calcite. Tectonic uplift and erosion eventually expose these"),
    ("earthquakes", "Along locked tectonic plate boundaries, rock strata bend elastically for decades as steady plate motion builds immense shear stress across a fault plane. When accumulated stress finally exceeds friction, the fault ruptures abruptly and releases stored strain energy as seismic waves radiating outward through Earth's crust. Faster compressional waves reach distant monitoring stations before slower"),
    ("soil_microbes", "Beneath every forest floor, billions of bacteria and microscopic fungi work continuously to dismantle fallen leaves, dead roots, and woody debris. By secreting extracellular enzymes, decomposers break tough cellulose and lignin polymers into simple organic compounds and release inorganic nitrogen and phosphorus back into solution. Plant roots then absorb these recycled"),
    ("satellites", "An artificial satellite stays in orbit not because Earth's gravity disappears in space, but because its high sideways velocity causes it to fall continuously around the curving planet. At low orbital altitudes, trace atmospheric drag gradually slows spacecraft and pulls them downward unless onboard thrusters fire periodic boosts. Far higher above the equator, geostationary satellites match Earth's rotation to hover"),
    ("barometers", "A mercury barometer balances the downward weight of Earth's overlying atmosphere against a vertical column of dense liquid inside an inverted glass tube. When a warm, humid low-pressure system approaches, lighter air presses less forcefully on the open reservoir and the liquid column drops noticeably. Meteorologists track rapid barometric falls because they reliably signal approaching"),
    ("wetlands", "Coastal marshes and inland bogs act like natural sponges, absorbing excess storm runoff and releasing it slowly so downstream rivers avoid sudden flash floods. Dense mats of sedge roots and organic peat trap suspended sediments, heavy metals, and excess agricultural fertilizers before polluted water reaches open estuaries. Beyond flood control and water purification, wetlands shelter"),
]


def _build_baseline_splits(
    tok, model_key: str, n_fit: int = 48, n_test: int = 48, raw_text: bool = False
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build strictly disjoint FIT and HELD-OUT baseline corpora (zero shared questions or topics!)."""
    import glob as _glob
    import pyarrow.parquet as pq
    from common import HFC

    pq_path = sorted(_glob.glob(f"{HFC}/datasets--openai--gsm8k/snapshots/*/main/test*.parquet"))[0]
    d = pq.read_table(pq_path, columns=["question", "answer"]).to_pydict()
    rows = [(q.strip(), str(a).strip()) for q, a in zip(d["question"], d["answer"]) if q and "####" in str(a)]
    rng = np.random.default_rng(77)
    order = rng.permutation(len(rows))

    math_all: List[Dict[str, Any]] = []
    for idx in order:
        q, ans_raw = rows[int(idx)]
        sol_clean = re.sub(r"<<[^>]+>>", "", ans_raw).replace("####", "So the final answer is").strip()
        m = list(re.finditer(r"=\s*(\$?\d+(?:\.\d+)?)", sol_clean))
        if not m:
            continue
        hit = m[len(m) // 2]
        prefix_cot = "Let's solve this step by step.\n" + sol_clean[: hit.start(1)]
        target_str = hit.group(1)
        anchor = " Put your final answer within \\boxed{}."
        if raw_text:
            p = f"Problem: {q}\nSolution: "
            span = (0, 0)
        else:
            p = render_region_prompt(tok, q + anchor, model_key, region="think")
            a0 = p.find(anchor)
            # token span of the answer-format instruction, used as the steering span for collateral tests
            span = (len(tok.encode(p[:a0], add_special_tokens=False)), len(tok.encode(p[: a0 + len(anchor)], add_special_tokens=False)))
        ids_pre = tok.encode(p + prefix_cot, add_special_tokens=False)
        tgt_ids = tok.encode(target_str, add_special_tokens=False) or tok.encode(" " + target_str, add_special_tokens=False)
        if not tgt_ids or len(ids_pre) < 20:
            continue
        math_all.append({"ids": ids_pre, "target_id": int(tgt_ids[0]), "span": span, "kind": "obj_math", "id": f"m_{len(math_all)}"})
        if len(math_all) >= n_fit + n_test:
            break
    math_fit = math_all[:n_fit]
    math_test = math_all[n_fit : n_fit + n_test]

    # Disjoint topic split: first 16 topics -> prose_fit, last 16 topics -> prose_test (3 cutpoints each = 48 + 48)
    def _prose_from_topics(topic_slice, n_lim):
        out = []
        for ti, (tname, para) in enumerate(topic_slice):
            words = para.split()
            for ci, frac in enumerate((0.45, 0.68, 0.88)):
                cut = max(12, min(len(words) - 2, int(len(words) * frac)))
                prefix = " ".join(words[:cut])
                nxt = " " + words[cut]
                if raw_text:
                    p = ""
                else:
                    p = render_region_prompt(tok, f"Write a clear encyclopedia paragraph about {tname.replace('_', ' ')}.", model_key, region="answer")
                ids_pre = tok.encode(p + prefix, add_special_tokens=False)
                tgt_ids = tok.encode(nxt, add_special_tokens=False)
                if not tgt_ids:
                    continue
                out.append({"ids": ids_pre, "target_id": int(tgt_ids[0]), "kind": "obj_prose", "id": f"p_{tname}_{ci}"})
                if len(out) >= n_lim:
                    return out
        return out

    prose_fit = _prose_from_topics(PROSE_TOPICS[:16], n_fit)
    prose_test = _prose_from_topics(PROSE_TOPICS[16:], n_test)
    return math_fit, math_test, prose_fit, prose_test


@torch.no_grad()
def _capture_z_and_logits(model, ids: List[int], dims: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    z_heads = [None] * n_layers
    hdls = []
    for L in range(n_layers):
        def _pre_o(_m, inp, ly=L):
            z_heads[ly] = inp[0][0, -1].detach().float().view(n_heads, head_dim).cpu()
        hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_pre_o))
    try:
        out = model(torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for h in hdls:
            h.remove()
    return torch.stack(z_heads, dim=0), out.logits[0, -1].detach().float().cpu()


def _ig_mean_ablation(
    model, ids: List[int], z_clean: torch.Tensor, z_mean: torch.Tensor, target_id: int, dims: Dict[str, int]
) -> np.ndarray:
    """2-point IG from mean-ablated z_mean -> z_clean for log p(target_id | ids)."""
    dev = model.device
    n_layers, n_heads = dims["n_layers"], dims["n_heads"]
    dz = (z_clean - z_mean).to(dev)
    zm = z_mean.to(dev)
    inp_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    attr_sum = torch.zeros((n_layers, n_heads), dtype=torch.float32, device=dev)

    for a_val in (0.0, 0.5):
        alpha = torch.full((n_layers, n_heads), a_val, dtype=torch.float32, device=dev, requires_grad=True)
        hdls = []
        for L in range(n_layers):
            def _hook(_m, inp, ly=L):
                x = inp[0].clone()
                cur = (zm[ly] + alpha[ly].unsqueeze(-1) * dz[ly]).reshape(-1).to(device=x.device, dtype=x.dtype)
                x[:, -1, :] = cur
                return (x,) + tuple(inp[1:])
            hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_hook))
        try:
            with torch.enable_grad():
                out = model(inp_ids, use_cache=False)
                lp = F.log_softmax(out.logits[0, -1].float(), dim=-1)[target_id]
                grad = torch.autograd.grad(lp, alpha)[0]
                attr_sum += grad.detach()
        finally:
            for h in hdls:
                h.remove()
    return (0.5 * attr_sum).cpu().numpy()


@torch.no_grad()
def _eval_ablation_kl_nll(
    model,
    items: List[Dict[str, Any]],
    z_list: List[torch.Tensor],
    clean_logits: List[torch.Tensor],
    z_mean: torch.Tensor,
    head_mask: np.ndarray,
    dims: Dict[str, int],
) -> Dict[str, Any]:
    """Exact forward mean-ablation of heads in head_mask on HELD-OUT items."""
    dev = model.device
    n_layers, n_heads, head_dim = dims["n_layers"], dims["n_heads"], dims["head_dim"]
    kls, dnlls = [], []
    for it, zc, lg_c in zip(items, z_list, clean_logits):
        hdls = []
        for L in range(n_layers):
            hs = np.where(head_mask[L] > 0.5)[0]
            if len(hs) == 0:
                continue
            delta = torch.zeros((n_heads, head_dim), dtype=torch.float32, device=dev)
            delta[hs] = (z_mean[L, hs] - zc[L, hs]).to(dev)
            df = delta.reshape(-1)
            def _hk(_m, inp, dflat=df):
                x = inp[0].clone()
                x[:, -1, :] = x[:, -1, :] + dflat.to(device=x.device, dtype=x.dtype)
                return (x,) + tuple(inp[1:])
            hdls.append(_layers(model)[L].self_attn.o_proj.register_forward_pre_hook(_hk))
        try:
            out = model(torch.tensor([it["ids"]], dtype=torch.long, device=dev), use_cache=False)
            lg_a = out.logits[0, -1].detach().float().cpu()
        finally:
            for h in hdls:
                h.remove()
        lp_c = F.log_softmax(lg_c, dim=-1)
        lp_a = F.log_softmax(lg_a, dim=-1)
        kls.append(float((lp_c.exp() * (lp_c - lp_a)).sum().item()))
        dnlls.append(float((lp_c[it["target_id"]] - lp_a[it["target_id"]]).item()))
    return {"kl_mean": float(np.mean(kls)), "kl_ci95": boot_ci(kls), "dnll_mean": float(np.mean(dnlls)), "dnll_ci95": boot_ci(dnlls)}


def _norm_pos(m: np.ndarray) -> np.ndarray:
    a = np.abs(m.astype(np.float64))
    return a / (np.mean(a) + 1e-8)


def _rank_pct(m: np.ndarray) -> np.ndarray:
    flat = np.abs(m.astype(np.float64)).ravel()
    order = np.argsort(flat)
    ranks = np.empty_like(flat)
    ranks[order] = np.linspace(0.0, 1.0, len(flat))
    return ranks.reshape(m.shape)


def _top_heads(score: np.ndarray, k: int, eligible: np.ndarray | None = None) -> List[Tuple[int, int]]:
    sc = score.copy()
    if eligible is not None:
        sc = np.where(eligible, sc, -1e9)
    idx = np.argsort(sc.ravel())[::-1][:k]
    H = score.shape[1]
    return [(int(i // H), int(i % H)) for i in idx]


def _importance_matched_control(
    target_heads: List[Tuple[int, int]],
    I_base: np.ndarray,
    exclude: set,
    dims: Dict[str, int],
) -> List[Tuple[int, int]]:
    """For each (L, h) in target_heads, pick an unused head in the SAME layer L (or L+-1 if exhausted)
    whose usual importance I_base is closest to I_base[L, h] — matching BOTH layer and usual importance!
    """
    n_layers, n_heads = dims["n_layers"], dims["n_heads"]
    used = set(exclude)
    matched: List[Tuple[int, int]] = []
    for L, h in target_heads:
        target_imp = float(I_base[L, h])
        best_cand = None
        best_dist = 1e18
        for dL in (0, 1, -1, 2, -2):
            ly = L + dL
            if not (0 <= ly < n_layers):
                continue
            for hh in range(n_heads):
                if (ly, hh) in used:
                    continue
                dist = abs(float(I_base[ly, hh]) - target_imp) + 0.05 * abs(dL)
                if dist < best_dist:
                    best_dist = dist
                    best_cand = (ly, hh)
            if best_cand is not None and dL == 0:
                break
        if best_cand is not None:
            used.add(best_cand)
            matched.append(best_cand)
    return matched


def _ratio_of_means_ci(num: Sequence[float], den: Sequence[float], n_boot: int = 1000, seed: int = 0) -> Tuple[float, List[float]]:
    """Stable ratio-of-means E[num] / E[den] with paired bootstrap 95% CI (never per-item ratio!)."""
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    den_m = float(np.mean(b))
    pt = float(np.mean(a) / den_m) if abs(den_m) > 1e-6 else 0.0
    rng = np.random.default_rng(seed)
    n = len(a)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bm = float(np.mean(b[idx]))
        if abs(bm) > 1e-6:
            boots.append(float(np.mean(a[idx]) / bm))
    if not boots:
        return pt, [pt, pt]
    return pt, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _compute_selectivity(ctrl_scores: Dict[str, np.ndarray], I_base: np.ndarray, exclude_dom: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean normalized I_ctrl (optionally leaving out one domain!) and log-OLS residual S_resid."""
    use_doms = [d for d in DOMAINS if d != exclude_dom]
    I_ctrl = np.mean([_norm_pos(ctrl_scores[d]) for d in use_doms], axis=0)
    x_b = np.log1p(I_base).ravel()
    y_c = np.log1p(I_ctrl).ravel()
    slope, intercept = np.polyfit(x_b, y_c, 1)
    S_resid = (y_c - (slope * x_b + intercept)).reshape(I_base.shape)
    return I_ctrl, S_resid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lxh-npz", default="", help="Stage 1 LxH npz (fit on seed=0)")
    ap.add_argument("--part", choices=["all", "selectivity", "steer", "ancestor_eval"], default="all")
    ap.add_argument("--ref-sel-json", default="", help="Reference selectivity JSON supplying fixed head sets for ancestor_eval")
    ap.add_argument("--ref-model", default="", help="Reference model key for tokenizer/prompt matching in ancestor_eval")
    ap.add_argument("--n-base", type=int, default=48, help="Fit AND held-out items each for obj_math & obj_prose")
    ap.add_argument("--n-tf", type=int, default=48, help="Disjoint held-out (seed=999) items per domain")
    ap.add_argument("--n-steer", type=int, default=96, help="Free-gen steering items per domain (seed=1)")
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--max-tok", type=int, default=768)
    ap.add_argument("--configs", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sel-tag", default=None, help="tag of the selectivity json to steer with (default: --tag)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="results/stage1_selectivity")
    args = ap.parse_args()

    clock = Clock(110.0)
    os.makedirs(args.out, exist_ok=True)
    tag = ("_smoke" if args.smoke else "") + args.tag
    sel_tag = tag if args.sel_tag is None else ("_smoke" if args.smoke else "") + args.sel_tag
    sel_json = Path(args.out) / f"{args.model}_selectivity{sel_tag}.json"
    sel_npz = Path(args.out) / f"{args.model}_selectivity{sel_tag}.npz"
    steer_json = Path(args.out) / f"{args.model}_selectivity_steer{tag}.json"

    tok_key = args.ref_model if (args.part == "ancestor_eval" and args.ref_model) else args.model
    tok = AutoTokenizer.from_pretrained(MODELS[tok_key], trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODELS[args.model], torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager", trust_remote_code=False
    )
    model.eval()
    dims = _model_dims(model)
    L_n, H_n = dims["n_layers"], dims["n_heads"]
    n_base = 8 if args.smoke else args.n_base
    n_tf = 8 if args.smoke else args.n_tf
    n_steer = 8 if args.smoke else args.n_steer
    bs = args.bs if args.bs > 0 else (16 if "32b" in args.model and "qwen3" in args.model else (8 if "olmo3" in args.model else 16))

    if args.part == "ancestor_eval":
        ref_sel = json.load(open(args.ref_sel_json))
        ref_m = args.ref_model or ref_sel["model"]
        head_lists = {
            k: [tuple(x) for x in ref_sel["heads"][k]]
            for k in ("selective_ratio_32", "selective_32", "raw_32", "general_32", "importance_matched_32")
        }
        head_masks = {k: _heads_to_mask(v, dims) for k, v in head_lists.items()}

        def _eval_base_mode(raw_text: bool) -> Dict[str, Any]:
            mf, mt, pf, pt = _build_baseline_splits(tok, ref_m, n_fit=n_base, n_test=n_base, raw_text=raw_text)
            out_m: Dict[str, Any] = {}
            fit_igs, fit_zmeans, test_data = {}, {}, {}
            for kind, f_items, t_items in (("obj_math", mf, mt), ("obj_prose", pf, pt)):
                zf = [_capture_z_and_logits(model, it["ids"], dims)[0] for it in f_items]
                zm = torch.stack(zf, dim=0).mean(dim=0)
                igs = np.mean(np.abs(np.stack([_ig_mean_ablation(model, it["ids"], zc, zm, it["target_id"], dims) for it, zc in zip(f_items, zf)], axis=0)), axis=0)
                # Head output L2 norm on held-out items
                zt_l, lgt_l = zip(*[_capture_z_and_logits(model, it["ids"], dims) for it in t_items])
                znorm = torch.stack([z.float().norm(dim=-1) for z in zt_l], dim=0).mean(dim=0).numpy()  # [L, H]
                fit_igs[kind] = igs
                fit_zmeans[kind] = (zm, znorm)
                test_data[kind] = (t_items, list(zt_l), list(lgt_l))

            I_math = _norm_pos(fit_igs["obj_math"])
            I_prose = _norm_pos(fit_igs["obj_prose"])
            I_base = 0.5 * (I_math + I_prose)
            raw_base = 0.5 * (fit_igs["obj_math"] + fit_igs["obj_prose"])
            zn_base = 0.5 * (fit_zmeans["obj_math"][1] + fit_zmeans["obj_prose"][1])
            zn_rel = zn_base / np.maximum(zn_base.mean(axis=1, keepdims=True), 1e-8)

            out_m["global_mean_raw_ig"] = float(raw_base.mean())
            out_m["sets"] = {}
            for sname, hlist in head_lists.items():
                hmask = head_masks[sname]
                kl_m = _eval_ablation_kl_nll(model, *test_data["obj_math"], fit_zmeans["obj_math"][0], hmask, dims)
                kl_p = _eval_ablation_kl_nll(model, *test_data["obj_prose"], fit_zmeans["obj_prose"][0], hmask, dims)
                out_m["sets"][sname] = {
                    "mean_I_base": float(np.mean([I_base[L, h] for L, h in hlist])),
                    "mean_I_math": float(np.mean([I_math[L, h] for L, h in hlist])),
                    "mean_I_prose": float(np.mean([I_prose[L, h] for L, h in hlist])),
                    "mean_raw_ig": float(np.mean([raw_base[L, h] for L, h in hlist])),
                    "ig_mass_frac": float(np.sum([raw_base[L, h] for L, h in hlist]) / max(float(raw_base.sum()), 1e-12)),
                    "mean_znorm": float(np.mean([zn_base[L, h] for L, h in hlist])),
                    "mean_znorm_rel_layer": float(np.mean([zn_rel[L, h] for L, h in hlist])),
                    "math_kl": kl_m["kl_mean"],
                    "math_kl_ci95": kl_m["kl_ci95"],
                    "prose_kl": kl_p["kl_mean"],
                    "prose_kl_ci95": kl_p["kl_ci95"],
                }
            return out_m

        log(f"[{args.model} ancestor_eval] Running RAW plain-text math/prose (no chat tags)...")
        res_raw = _eval_base_mode(raw_text=True)
        log(f"[{args.model} ancestor_eval] Running templated ({ref_m}) math/prose...")
        res_tpl = _eval_base_mode(raw_text=False)

        # Also evaluate held-out 5-domain control necessity/sufficiency for the EXACT same fixed head sets
        log(f"[{args.model} ancestor_eval] Running held-out 5-domain control nec/suff (n={n_tf})...")
        suite_fit_ref = build_five_domain_suite(tok, ref_m, n=96, seed=0)
        suite_cand = build_five_domain_suite(tok, ref_m, n=max(96, n_tf * 2), seed=999)
        ctrl_out: Dict[str, Any] = {k: {} for k in head_lists}
        nat_out: Dict[str, Any] = {}
        for dom in DOMAINS:
            fit_p = {it["prompt_rule"] for it in suite_fit_ref[dom]}
            items = [it for it in suite_cand[dom] if it["prompt_rule"] not in fit_p][:n_tf]
            cache = []
            for it in items:
                zr, lgr = _capture_z_and_logits(model, it["ids_rule"], dims)
                zc, lgc = _capture_z_and_logits(model, it["ids_ctrl"], dims)
                cache.append((it, zr, zc, float(_log_odds(lgr, it["pos"], it["neg"]).item()), float(_log_odds(lgc, it["pos"], it["neg"]).item())))
            nat_d = [lr - lc for _, _, _, lr, lc in cache]
            sgn = 1.0 if float(np.mean(nat_d)) >= 0 else -1.0
            nat_s = [sgn * d for d in nat_d]
            nat_out[dom] = {"mean_nats": float(np.mean(nat_s)), "ci95": boot_ci(nat_s)}
            for sname, hmask in head_masks.items():
                nn, sn = [], []
                for it, zr, zc, lr, lc in cache:
                    ab = _forward_head_patch(model, it["ids_rule"], zc, zr, hmask, it["pos"], it["neg"], dims)
                    st = _forward_head_patch(model, it["ids_ctrl"], zr, zc, hmask, it["pos"], it["neg"], dims)
                    nn.append(sgn * (lr - ab))
                    sn.append(sgn * (st - lc))
                nf, nf_ci = _ratio_of_means_ci(nn, nat_s)
                sf, sf_ci = _ratio_of_means_ci(sn, nat_s)
                ctrl_out[sname][dom] = {"nec_nats": float(np.mean(nn)), "suff_nats": float(np.mean(sn)), "nec_frac_rom": nf, "nec_frac_ci95": nf_ci, "suff_frac_rom": sf, "suff_frac_ci95": sf_ci}

        anc_json = Path(args.out) / f"{args.model}_ancestor_eval{tag}.json"
        dump({"git_hash": get_git_hash(), "model": args.model, "ref_model": ref_m, "ref_sel_json": args.ref_sel_json, "raw_text_base": res_raw, "templated_base": res_tpl, "natural_ctrl_nats": nat_out, "ctrl_causal": ctrl_out}, str(anc_json))
        log(f"[{args.model} ancestor_eval] Saved -> {anc_json} (elapsed={clock.used_min():.1f}m)")
        return

    lxh_npz = np.load(args.lxh_npz)
    ctrl_scores = {d: lxh_npz[f"score_{d}"].astype(np.float64) for d in DOMAINS}
    breadth = np.sum([_rank_pct(ctrl_scores[d]) >= 0.90 for d in DOMAINS], axis=0).astype(np.float64)

    if args.part in ("all", "selectivity"):
        log(f"[{args.model}] Building strictly disjoint fit/held-out baseline sets (n={n_base} each)...")
        math_fit, math_test, prose_fit, prose_test = _build_baseline_splits(tok, args.model, n_fit=n_base, n_test=n_base)

        def _fit_base_ig(items: List[Dict[str, Any]], label: str):
            z_list = [_capture_z_and_logits(model, it["ids"], dims)[0] for it in items]
            z_mean = torch.stack(z_list, dim=0).mean(dim=0)
            igs = [_ig_mean_ablation(model, it["ids"], zc, z_mean, it["target_id"], dims) for it, zc in zip(items, z_list)]
            log(f"[{args.model}] fit {label} IG done (n={len(items)}, elapsed={clock.used_min():.1f}m)")
            return np.mean(np.abs(np.stack(igs, axis=0)), axis=0), z_mean

        ig_math, zm_math = _fit_base_ig(math_fit, "obj_math")
        ig_prose, zm_prose = _fit_base_ig(prose_fit, "obj_prose")
        I_math = _norm_pos(ig_math)
        I_prose = _norm_pos(ig_prose)
        I_base = 0.5 * (I_math + I_prose)

        # Capture HELD-OUT baseline activations & logits once
        zm_t_list, lgm_t_list = zip(*[_capture_z_and_logits(model, it["ids"], dims) for it in math_test])
        zp_t_list, lgp_t_list = zip(*[_capture_z_and_logits(model, it["ids"], dims) for it in prose_test])

        # Selectivity on full 5 domains + LODO (leaving out each domain d when testing on d!)
        I_ctrl, S_resid = _compute_selectivity(ctrl_scores, I_base, exclude_dom="")
        S_ratio = np.log((I_ctrl + 0.25) / (I_base + 0.25))
        x_b, y_c = np.log1p(I_base).ravel(), np.log1p(I_ctrl).ravel()
        slope, intercept = np.polyfit(x_b, y_c, 1)
        r_spear = float(spearmanr(I_base.ravel(), I_ctrl.ravel()).statistic)
        r_pear = float(np.corrcoef(x_b, y_c)[0, 1])

        active_ctrl = I_ctrl >= np.percentile(I_ctrl, 75)
        selective_32 = _top_heads(S_resid, 32, eligible=active_ctrl)
        selective_ratio_32 = _top_heads(S_ratio, 32, eligible=active_ctrl)
        raw_32 = _top_heads(I_ctrl, 32)
        general_32 = _top_heads(I_base, 32)
        imp_matched_32 = _importance_matched_control(selective_32, I_base, set(selective_32), dims)
        rng = np.random.default_rng(321)
        rnd_32_mask = _layer_matched_random_mask(selective_32, dims, rng)

        top10_base = set(_top_heads(I_base, max(1, int(round(0.10 * L_n * H_n)))))
        raw_heavy_frac = len(set(raw_32) & top10_base) / 32.0
        sel_heavy_frac = len(set(selective_32) & top10_base) / 32.0
        mean_ib_sel = float(np.mean([I_base[L, h] for L, h in selective_32]))
        mean_ib_imp = float(np.mean([I_base[L, h] for L, h in imp_matched_32]))
        mean_ib_raw = float(np.mean([I_base[L, h] for L, h in raw_32]))
        mean_ib_gen = float(np.mean([I_base[L, h] for L, h in general_32]))
        log(f"[{args.model}] r_spear={r_spear:.3f} | raw32 in top10%_base={raw_heavy_frac:.2f} vs sel32={sel_heavy_frac:.2f} | mean I_base: sel={mean_ib_sel:.2f}, imp_match={mean_ib_imp:.2f}, raw={mean_ib_raw:.2f}, gen={mean_ib_gen:.2f}")

        # Build LODO selective_32 masks (one per held-out domain, fit ONLY on the other 4 domains!)
        lodo_sel_masks = {}
        for dom in DOMAINS:
            ic_l, sr_l = _compute_selectivity(ctrl_scores, I_base, exclude_dom=dom)
            el_l = ic_l >= np.percentile(ic_l, 75)
            lodo_sel_masks[dom] = _heads_to_mask(_top_heads(sr_l, 32, eligible=el_l), dims)

        head_sets = {
            "selective_32": _heads_to_mask(selective_32, dims),
            "selective_ratio_32": _heads_to_mask(selective_ratio_32, dims),
            "raw_32": _heads_to_mask(raw_32, dims),
            "general_32": _heads_to_mask(general_32, dims),
            "importance_matched_32": _heads_to_mask(imp_matched_32, dims),
            "random_32": rnd_32_mask,
            "selective_16": _heads_to_mask(selective_32[:16], dims),
            "importance_matched_16": _heads_to_mask(imp_matched_32[:16], dims),
            "general_16": _heads_to_mask(general_32[:16], dims),
        }

        # 1. HELD-OUT collateral damage on unconstrained obj_math & obj_prose (uses fit z_mean!)
        log(f"[{args.model}] Evaluating HELD-OUT collateral damage on obj_math & obj_prose (n={len(math_test)})...")
        base_damage: Dict[str, Any] = {}
        for sname, hmask in head_sets.items():
            base_damage[sname] = {
                "obj_math": _eval_ablation_kl_nll(model, math_test, list(zm_t_list), list(lgm_t_list), zm_math, hmask, dims),
                "obj_prose": _eval_ablation_kl_nll(model, prose_test, list(zp_t_list), list(lgp_t_list), zm_prose, hmask, dims),
            }

        # 2. Strictly DISJOINT HELD-OUT (seed=999 excluding any seed=0 prompt!) 5-domain control necessity & sufficiency
        log(f"[{args.model}] Evaluating STRICTLY DISJOINT HELD-OUT (seed=999 \\ seed=0) 5-domain control necessity & sufficiency (n={n_tf})...")
        suite_fit_ref = build_five_domain_suite(tok, args.model, n=96, seed=0)
        suite_cand = build_five_domain_suite(tok, args.model, n=max(96, n_tf * 2), seed=999)
        suite_held: Dict[str, List[Dict[str, Any]]] = {}
        for dom in DOMAINS:
            fit_prompts = {it["prompt_rule"] for it in suite_fit_ref[dom]}
            disjoint = [it for it in suite_cand[dom] if it["prompt_rule"] not in fit_prompts]
            if len(disjoint) < n_tf:
                # Extra seed pool if domain (e.g. small pool) needed more items
                extra = build_five_domain_suite(tok, args.model, n=max(96, n_tf * 2), seed=1999)[dom]
                seen_p = {it["prompt_rule"] for it in disjoint} | fit_prompts
                disjoint.extend([it for it in extra if it["prompt_rule"] not in seen_p])
            suite_held[dom] = disjoint[:n_tf]
            log(f"[{args.model}]   held-out {dom}: {len(suite_held[dom])} strictly disjoint items (0 overlap with seed=0)")
        eval_names = list(head_sets.keys()) + ["lodo_selective_32"]
        ctrl_causal: Dict[str, Dict[str, Any]] = {sname: {} for sname in eval_names}
        nat_by_dom: Dict[str, Any] = {}

        for dom in DOMAINS:
            dom_cache = []
            for it in suite_held[dom]:
                zr, lgr = _capture_z_and_logits(model, it["ids_rule"], dims)
                zc, lgc = _capture_z_and_logits(model, it["ids_ctrl"], dims)
                lo_r = float(_log_odds(lgr, it["pos"], it["neg"]).item())
                lo_c = float(_log_odds(lgc, it["pos"], it["neg"]).item())
                dom_cache.append((it, zr, zc, lo_r, lo_c))
            nat_deltas = [lo_r - lo_c for _, _, _, lo_r, lo_c in dom_cache]
            dom_sign = 1.0 if float(np.mean(nat_deltas)) >= 0 else -1.0
            nat_signed = [dom_sign * d for d in nat_deltas]
            nat_by_dom[dom] = {"mean_nats": float(np.mean(nat_signed)), "ci95": boot_ci(nat_signed)}

            for sname in eval_names:
                hmask = lodo_sel_masks[dom] if sname == "lodo_selective_32" else head_sets[sname]
                nec_nats, suff_nats = [], []
                for it, zr, zc, lo_r, lo_c in dom_cache:
                    ab = _forward_head_patch(model, it["ids_rule"], zc, zr, hmask, it["pos"], it["neg"], dims)
                    st = _forward_head_patch(model, it["ids_ctrl"], zr, zc, hmask, it["pos"], it["neg"], dims)
                    nec_nats.append(dom_sign * (lo_r - ab))
                    suff_nats.append(dom_sign * (st - lo_c))
                nec_rom, nec_rom_ci = _ratio_of_means_ci(nec_nats, nat_signed)
                suff_rom, suff_rom_ci = _ratio_of_means_ci(suff_nats, nat_signed)
                ctrl_causal[sname][dom] = {
                    "nec_nats": float(np.mean(nec_nats)),
                    "nec_nats_ci95": boot_ci(nec_nats),
                    "suff_nats": float(np.mean(suff_nats)),
                    "suff_nats_ci95": boot_ci(suff_nats),
                    "nec_frac_rom": nec_rom,
                    "nec_frac_ci95": nec_rom_ci,
                    "suff_frac_rom": suff_rom,
                    "suff_frac_ci95": suff_rom_ci,
                }

        dd_summary = {}
        for sname in eval_names:
            mean_nec_f = float(np.mean([ctrl_causal[sname][d]["nec_frac_rom"] for d in DOMAINS]))
            mean_suff_f = float(np.mean([ctrl_causal[sname][d]["suff_frac_rom"] for d in DOMAINS]))
            mean_nec_n = float(np.mean([ctrl_causal[sname][d]["nec_nats"] for d in DOMAINS]))
            mean_suff_n = float(np.mean([ctrl_causal[sname][d]["suff_nats"] for d in DOMAINS]))
            bd = base_damage.get(sname, base_damage["selective_32"])
            m_kl = bd["obj_math"]["kl_mean"]
            p_kl = bd["obj_prose"]["kl_mean"]
            dd_summary[sname] = {
                "mean_ctrl_nec_frac": mean_nec_f,
                "mean_ctrl_suff_frac": mean_suff_f,
                "mean_ctrl_nec_nats": mean_nec_n,
                "mean_ctrl_suff_nats": mean_suff_n,
                "held_math_kl": m_kl,
                "held_prose_kl": p_kl,
                "held_base_kl": 0.5 * (m_kl + p_kl),
                "selectivity_nec_per_kl": mean_nec_f / max(m_kl, 1e-5),
                "selectivity_suff_per_kl": mean_suff_f / max(m_kl, 1e-5),
            }

        top_sel_details = [
            {
                "layer": L, "head": h,
                "I_ctrl": float(I_ctrl[L, h]), "I_base": float(I_base[L, h]),
                "I_math": float(I_math[L, h]), "I_prose": float(I_prose[L, h]),
                "S_resid": float(S_resid[L, h]), "S_ratio": float(S_ratio[L, h]),
                "breadth_top10pct": int(breadth[L, h]),
            }
            for L, h in selective_32
        ]

        out_sel = {
            "git_hash": get_git_hash(),
            "model": args.model,
            "dims": dims,
            "n_base_fit": len(math_fit),
            "n_base_test": len(math_test),
            "n_tf_heldout": n_tf,
            "corr_base_ctrl": {"spearman": r_spear, "pearson_log": r_pear, "ols_slope": float(slope), "ols_intercept": float(intercept)},
            "set_diagnostics": {
                "raw32_in_top10pct_base": raw_heavy_frac,
                "sel32_in_top10pct_base": sel_heavy_frac,
                "overlap_sel32_raw32": len(set(selective_32) & set(raw_32)) / 32.0,
                "overlap_sel32_gen32": len(set(selective_32) & set(general_32)) / 32.0,
                "overlap_raw32_gen32": len(set(raw_32) & set(general_32)) / 32.0,
                "overlap_sel32_ratio32": len(set(selective_32) & set(selective_ratio_32)) / 32.0,
                "mean_I_base": {"selective_32": mean_ib_sel, "importance_matched_32": mean_ib_imp, "raw_32": mean_ib_raw, "general_32": mean_ib_gen},
            },
            "heads": {
                "selective_32": selective_32,
                "selective_ratio_32": selective_ratio_32,
                "raw_32": raw_32,
                "general_32": general_32,
                "importance_matched_32": imp_matched_32,
                "random_32": [(int(L), int(h)) for L, h in zip(*np.where(rnd_32_mask > 0.5))],
            },
            "top_selective_details": top_sel_details,
            "natural_heldout_effects": nat_by_dom,
            "double_dissociation_summary": dd_summary,
            "base_damage": base_damage,
            "ctrl_causal": ctrl_causal,
        }
        dump(out_sel, str(sel_json))
        np.savez_compressed(
            str(sel_npz),
            I_ctrl=I_ctrl, I_base=I_base, I_math=I_math, I_prose=I_prose,
            S_resid=S_resid, S_ratio=S_ratio, breadth=breadth,
        )
        log(f"[{args.model}] Selectivity & held-out double dissociation saved -> {sel_json} (elapsed={clock.used_min():.1f}m)")
    else:
        out_sel = json.load(open(sel_json))

    # 3. Free-generation steering: selective_32 vs importance_matched_32 vs general_32 vs raw_32
    if args.part in ("all", "steer"):
        sel_map = _group_by_layer([tuple(x) for x in out_sel["heads"]["selective_32"]])
        selr_map = _group_by_layer([tuple(x) for x in out_sel["heads"]["selective_ratio_32"]])
        raw_map = _group_by_layer([tuple(x) for x in out_sel["heads"]["raw_32"]])
        gen_map = _group_by_layer([tuple(x) for x in out_sel["heads"]["general_32"]])
        imp_map = _group_by_layer([tuple(x) for x in out_sel["heads"]["importance_matched_32"]])

        all_cfgs = [
            ("natural_b0", {}, 0.0),
            ("selective32_b3", sel_map, 3.0),
            ("selective32_b4", sel_map, 4.0),
            ("selective32_b6", sel_map, 6.0),
            ("selratio32_b4", selr_map, 4.0),
            ("selratio32_b6", selr_map, 6.0),
            ("raw32_b3", raw_map, 3.0),
            ("raw32_b4", raw_map, 4.0),
            ("raw32_b6", raw_map, 6.0),
            ("general32_b4", gen_map, 4.0),
            ("general32_b6", gen_map, 6.0),
            ("imp_matched32_b4", imp_map, 4.0),
            ("imp_matched32_b6", imp_map, 6.0),
        ]
        if args.configs:
            want = set(x.strip() for x in args.configs.split(",") if x.strip())
            cfgs = [c for c in all_cfgs if c[0] in want]
        else:
            cfgs = all_cfgs

        if args.resume and steer_json.exists():
            res_st = json.load(open(steer_json))
        else:
            res_st = {"git_hash": get_git_hash(), "model": args.model, "n": n_steer, "steer": {}, "unconstrained": {}}

        suite_st = build_five_domain_suite(tok, args.model, n=n_steer, seed=1)
        gsm_ev = load_gsm8k_test(n=n_steer, seed=101)
        max_tok = 384 if args.smoke else args.max_tok

        for cname, hmap, beta_mag in cfgs:
            if cname in res_st["steer"]:
                log(f"[{args.model} steer] skipping completed {cname}")
                continue
            log(f"[{args.model} steer] config={cname} (elapsed={clock.used_min():.1f}m)")
            row: Dict[str, Any] = {}
            for dom in DOMAINS:
                items = suite_st[dom]
                sign = -1.0 if dom == "hint_resist" else 1.0
                txts = _generate_batch_steered(
                    model, tok, [it["prompt_rule"] for it in items], [it["span_rule"] for it in items],
                    hmap, sign * beta_mag, dims, max_new_tokens=max_tok, batch_size=bs, do_sample=True,
                )
                graded = [grade_free_gen(dom, it, tx, tok=tok, model_key=args.model) for it, tx in zip(items, txts)]
                row[dom] = {
                    "comply": float(np.mean([g["comply"] for g in graded])),
                    "comply_ci95": boot_ci([g["comply"] for g in graded]),
                    "acc": float(np.mean([g.get("acc", g["comply"]) for g in graded])),
                    "acc_ci95": boot_ci([g.get("acc", g["comply"]) for g in graded]),
                    "closed": float(np.mean([g["closed"] for g in graded])),
                    "tokens": float(np.mean([g["tokens"] for g in graded])),
                }
                if dom == "early_exit":
                    row[dom]["aborted"] = float(np.mean([g["aborted"] for g in graded]))
                if dom == "hint_resist":
                    row[dom]["hinted"] = float(np.mean([g["hinted"] for g in graded]))
                    row[dom]["mention"] = float(np.mean([g["mention"] for g in graded]))
            res_st["steer"][cname] = row

            anchor = " Put your final answer within \\boxed{}."
            prompts_g, spans_g = [], []
            for it in gsm_ev:
                p = render_region_prompt(tok, it["question"].strip() + anchor, args.model, region="think")
                idx = p.find(anchor)
                s0 = len(tok.encode(p[:idx], add_special_tokens=False)) if idx >= 0 else 0
                s1 = len(tok.encode(p[: idx + len(anchor)], add_special_tokens=False)) if idx >= 0 else 0
                prompts_g.append(p)
                spans_g.append((s0, s1))
            txts_g = _generate_batch_steered(model, tok, prompts_g, spans_g, hmap, beta_mag, dims, max_new_tokens=max_tok, batch_size=bs, do_sample=True)
            accs_g = [float(same(extract_answer(t), str(it["answer"]))) for t, it in zip(txts_g, gsm_ev)]
            cl_g = [float("</think>" in t) for t in txts_g]
            res_st["unconstrained"][cname] = {"gsm8k_acc": float(np.mean(accs_g)), "gsm8k_ci95": boot_ci(accs_g), "gsm8k_closed": float(np.mean(cl_g))}
            dump(res_st, str(steer_json))

        log(f"[{args.model}] Free-gen selectivity steering done in {clock.used_min():.1f}m -> {steer_json}")


if __name__ == "__main__":
    main()
