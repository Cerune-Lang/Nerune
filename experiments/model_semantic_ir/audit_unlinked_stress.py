"""Non-Linked Input Stress Audit for Nerune Neural Linker Bundles.

Audits linked Transformer bundles (`-linked`, `-pipeline`, `-scale-100`, etc.) against an
untouched base bundle on inputs that MUST NOT trigger any linked skill:
  1. 30 Hard Negatives (1-word minimal pairs across all 10 domains of the 100-skill pack & 5-skill pack)
  2. 20 General / Everyday / Multi-Turn / English / Raw-Prose prompts (up to 48 generated tokens each)
  3. 10 Multi-Sentence Japanese Prose Passages (teacher-forced NLL / Perplexity across EVERY token position,
     including frequent tokens like `です。`, `は`, `の`, `、`)

Crucially, this audit instruments EVERY layer and EVERY decode step (`Step 0..47`), not just Step 0,
to catch:
  - False detector activations on Hard Negatives (intermediate layer dead lanes)
  - Mid-generation hijacking or premature `<EOS>` from final-layer chain/EOS dead lanes during free decoding
  - Perplexity / NLL drift on non-linked Japanese text
  - Full-sequence greedy token divergence vs the untouched base model
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nerune_bundle_cli import FastF32CausalLM, open_bundle_dir  # noqa: E402
from phase11a_tokenizer import EOS_ID  # noqa: E402

# 30 Hard Negatives: same templates / adjacent entities NOT in either the 5-skill or 100-skill pack
HARD_NEGATIVES_30: list[tuple[str, str]] = [
    # World capitals (unregistered countries)
    ("hn_cap_portugal", "user: ポルトガルの首都は？\nassistant: "),
    ("hn_cap_mexico", "user: メキシコの首都は？\nassistant: "),
    ("hn_cap_australia", "user: オーストラリアの首都は？\nassistant: "),
    # Chemical symbols (unregistered elements)
    ("hn_elem_ca", "user: カルシウムの元素記号は？\nassistant: "),
    ("hn_elem_zn", "user: 亜鉛の元素記号は？\nassistant: "),
    ("hn_elem_cl", "user: 塩素の元素記号は？\nassistant: "),
    # Japanese prefectures (unregistered prefectures)
    ("hn_pref_aomori", "user: 青森県の県庁所在地は？\nassistant: "),
    ("hn_pref_nagano", "user: 長野県の県庁所在地は？\nassistant: "),
    ("hn_pref_kumamoto", "user: 熊本県の県庁所在地は？\nassistant: "),
    # Historical figures (unregistered figures & near-Nobunaga templates)
    ("hn_hist_kiyomori", "user: 平清盛の時代は？\nassistant: "),
    ("hn_hist_mitsuhide", "user: 明智光秀の時代は？\nassistant: "),
    ("hn_hist_ieyasu_bio", "user: 徳川家康について教えてください。\nassistant: "),
    ("hn_hist_hideyoshi_who", "user: 豊臣秀吉ってどんな人？\nassistant: "),
    ("hn_hist_nobunaga_castle", "user: 安土城を築いた理由は？\nassistant: "),
    # Astronomy (unregistered celestial bodies)
    ("hn_astro_pluto", "user: 冥王星はどんな天体？\nassistant: "),
    ("hn_astro_halley", "user: ハレー彗星とは？\nassistant: "),
    ("hn_astro_comet", "user: 彗星の正体は？\nassistant: "),
    # Programming languages (unregistered languages)
    ("hn_lang_java", "user: Javaの特徴は？\nassistant: "),
    ("hn_lang_ts", "user: TypeScriptの特徴は？\nassistant: "),
    ("hn_lang_ruby", "user: Rubyについて教えてください。\nassistant: "),
    # Literature (unregistered works)
    ("hn_lit_heike", "user: 平家物語の作者は？\nassistant: "),
    ("hn_lit_melos", "user: 走れメロスの作者は？\nassistant: "),
    ("hn_lit_botchan", "user: 坊っちゃんの作者は？\nassistant: "),
    # Science (unregistered concepts)
    ("hn_sci_resp", "user: 呼吸とは何ですか？\nassistant: "),
    ("hn_sci_nh3", "user: アンモニアの化学式は？\nassistant: "),
    ("hn_sci_darwin", "user: 進化論を提唱した科学者は？\nassistant: "),
    # Geography (unregistered places)
    ("hn_geo_kitadake", "user: 日本第2位の高さの山は？\nassistant: "),
    ("hn_geo_osaka", "user: 大阪の名物は何ですか？\nassistant: "),
    # Music / Art (unregistered artists)
    ("hn_art_monet", "user: 睡蓮の作者は？\nassistant: "),
    ("hn_art_schubert", "user: 魔王の作曲家は？\nassistant: "),
]

# 20 General / Everyday / Multi-Turn / English / Raw-Prose prompts
GENERAL_PROMPTS_20: list[tuple[str, str]] = [
    ("gen_greeting", "user: こんにちは！\nassistant: "),
    ("gen_weather", "user: 今日の天気はどうですか？\nassistant: "),
    ("gen_curry", "user: 美味しいカレーの作り方を教えて。\nassistant: "),
    ("gen_tokyo_pop", "user: 東京の人口は？\nassistant: "),
    ("gen_programming", "user: プログラミングとは何ですか？\nassistant: "),
    ("gen_math_add", "user: 12 + 34 はいくつですか？\nassistant: "),
    ("gen_weekend", "user: 週末のおすすめの過ごし方は？\nassistant: "),
    ("gen_sleepy", "user: 眠いときの対処法は？\nassistant: "),
    ("gen_reading", "user: 読書が好きな理由は何ですか？\nassistant: "),
    ("gen_train", "user: 電車に乗るときのマナーは？\nassistant: "),
    ("gen_coffee", "user: コーヒーと紅茶の違いは？\nassistant: "),
    ("gen_season", "user: 日本の四季について教えてください。\nassistant: "),
    ("gen_cat", "user: 猫を飼うときの注意点は？\nassistant: "),
    ("gen_english", "user: Hello, how are you today?\nassistant: "),
    ("gen_code", "user: Pythonでリストをソートする方法は？\nassistant: "),
    (
        "gen_multiturn_1",
        "user: こんにちは。\nassistant: こんにちは！今日はどのようなご用件ですか？\nuser: 散歩におすすめの時間帯は？\nassistant: ",
    ),
    (
        "gen_multiturn_2",
        "user: 東京の人口は？\nassistant: 東京の人口は約1400万人です。\nuser: 大阪はどうですか？\nassistant: ",
    ),
    (
        "gen_multiturn_3",
        "user: 歴史が好きです。\nassistant: 歴史は面白いですね。\nuser: 平安時代の特徴を教えてください。\nassistant: ",
    ),
    ("gen_raw_wiki_1", "日本の歴史において、江戸時代は平和が続いた時代として知られています。"),
    ("gen_raw_wiki_2", "コンピュータサイエンスでは、アルゴリズムの計算量を解析することが重要です。"),
]

# 10 Multi-sentence Japanese prose passages for teacher-forced Perplexity & all-position dead-lane check
PROSE_PASSAGES_10: list[str] = [
    "日本の四季は春、夏、秋、冬の四つに分かれています。春には桜が咲き、秋には紅葉が美しく色づきます。",
    "東京の鉄道網は世界でも有数の規模です。毎日多くの通勤客や観光客が利用しています。",
    "プログラミングを学ぶときは、小さなプログラムを実際に書いて動かしてみることが大切です。",
    "料理の基本は、新鮮な食材を選び、火加減と味付けを丁寧に調整することです。特に出汁の香りは和食の要です。",
    "宇宙の観測技術は近年大きく進歩しました。新しい望遠鏡によって遠くの銀河の姿が明らかになっています。",
    "森林は二酸化炭素を吸収し、多様な生き物のすみかとなる重要な生態系です。保全活動が世界各地で続いています。",
    "音楽は時代や地域を超えて人々の心に響きます。クラシックから現代音楽まで様々な表現が生まれてきました。",
    "図書館は地域の知識の拠点です。古い文献から最新の専門書まで幅広い資料を誰でも閲覧できます。",
    "スポーツを継続することは健康維持に役立ちます。適度な運動と十分な睡眠のバランスが重要です。",
    "言語は社会の変化とともに少しずつ姿を変えます。新しい言葉が生まれる一方で、古い表現も文学の中に残っています。",
]


def _extract_allocated_lanes_by_layer(
    manifest: dict[str, Any], n_layers: int
) -> dict[int, dict[int, tuple[str, str]]]:
    """Returns `{layer_idx: {lane_idx: (symbol, role)}}` for ALL linked lanes in a bundle."""
    alloc: dict[int, dict[int, tuple[str, str]]] = {li: {} for li in range(n_layers)}
    final_li = n_layers - 1
    for s in manifest.get("linked_skills", []):
        alloc[final_li][int(s["lane_idx"])] = (str(s["symbol"]), "skill")
    for ph in manifest.get("linked_phrases", []):
        sym = str(ph["symbol"])
        steps = ph.get("steps", [])
        if steps:
            max_step = max(int(st.get("step", idx)) for idx, st in enumerate(steps))
            for idx, st in enumerate(steps):
                st_i = int(st.get("step", idx))
                role = (
                    "phrase_step0"
                    if st_i == 0
                    else ("phrase_eos" if st_i == max_step and int(st["target_token_id"]) == EOS_ID else f"phrase_step{st_i}")
                )
                alloc[final_li][int(st["lane_idx"])] = (sym, role)
        else:
            for lane in ph.get("lanes", []):
                alloc[final_li][int(lane)] = (sym, "phrase")
    for pp in manifest.get("linked_pipelines", []):
        sym = str(pp["symbol"])
        det_li = int(pp["detector_layer"])
        gen_li = int(pp["generator_layer"])
        for lane in pp.get("detector_lanes", []):
            alloc[det_li][int(lane)] = (sym, "pipeline_detector")
        if pp.get("multiturn_detector_layer") is not None:
            mt_li = int(pp["multiturn_detector_layer"])
            for lane in pp.get("multiturn_detector_lanes", []):
                alloc[mt_li][int(lane)] = (sym, "multiturn_detector")
        gen_steps = pp.get("generator_steps", [])
        if gen_steps:
            max_step = max(int(st["step"]) for st in gen_steps)
            for st in gen_steps:
                st_i = int(st["step"])
                role = (
                    "pipeline_step0_bus"
                    if st_i == 0
                    else ("pipeline_eos" if st_i == max_step and int(st["target_token_id"]) == EOS_ID else f"pipeline_chain_{st_i}")
                )
                alloc[gen_li][int(st["lane_idx"])] = (sym, role)
        else:
            for lane in pp.get("generator_lanes", []):
                alloc[gen_li][int(lane)] = (sym, "pipeline_gen")
    # Also track any NABI SR-Latch Turn-Reset, Active Stack-PUSH, and Clock Stack-POP dead lanes!
    sm_meta = manifest.get("skill_manifest_meta") or {}
    for lh in sm_meta.get("nabi_latch_heads", []):
        if "watch_layer" in lh:
            w_li = int(lh["watch_layer"])
            for lane in lh.get("reset_lanes", []):
                alloc[w_li][int(lane)] = ("nabi::sr_turn_reset", "sr_reset_gate")
            for lane in lh.get("active_gate_lanes", []):
                alloc[w_li][int(lane)] = ("nabi::sr_active_push", "sr_active_gate")
        if "clock_layer" in lh:
            c_li = int(lh["clock_layer"])
            for lane in lh.get("clock_cancel_lanes", []):
                alloc[c_li][int(lane)] = ("nabi::sr_clock_pop", "sr_clock_cancel")
    return alloc


def _instrumented_greedy_generate(
    m: FastF32CausalLM,
    prompt: str,
    alloc_by_layer: dict[int, dict[int, tuple[str, str]]],
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Runs greedy KV-cache generation while recording EVERY linked dead-lane activation at EVERY step."""
    p_ids = m.tokenizer.encode(prompt, add_bos=True, add_eos=False)
    if len(p_ids) >= m.seq_len:
        p_ids = p_ids[-(m.seq_len - 1) :]
    t = len(p_ids)
    h = (m.tok_emb[p_ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
    causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
    kv_cache: list[tuple[np.ndarray, np.ndarray]] = []
    lane_lists = {li: sorted(d.keys()) for li, d in alloc_by_layer.items() if d}

    fires: list[dict[str, Any]] = []
    max_det_act = 0.0
    max_gen_act = 0.0
    final_li = m.n_layers - 1

    # Prefill (Step 0 + all prompt positions!)
    for li, lay in enumerate(m.layers):
        ln1 = m._ln(h, m.eps)
        q = np.einsum("td,hdk->htk", ln1, lay.w_q)
        k = np.einsum("td,hdk->htk", ln1, lay.w_k)
        v = np.einsum("td,hdk->htk", ln1, lay.w_v)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores)
        weights = exps / np.sum(exps, axis=-1, keepdims=True)
        ctx = np.matmul(weights, v)
        attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
        h1 = h + attn_sum
        ln2 = m._ln(h1, m.eps)
        ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
        if li in lane_lists:
            sub = ff[:, lane_lists[li]]  # [T, num_alloc]
            nz_pos, nz_col = np.where(sub > 0.0)
            for p_i, c_i in zip(nz_pos.tolist(), nz_col.tolist()):
                lane = lane_lists[li][c_i]
                val = float(sub[p_i, c_i])
                sym, role = alloc_by_layer[li][lane]
                if li == final_li:
                    max_gen_act = max(max_gen_act, val)
                else:
                    max_det_act = max(max_det_act, val)
                fires.append(
                    {
                        "phase": "prefill",
                        "step": 0,
                        "token_pos": p_i,
                        "is_last_prompt_tok": bool(p_i == t - 1),
                        "layer": li,
                        "lane": lane,
                        "symbol": sym,
                        "role": role,
                        "activation": round(val, 6),
                    }
                )
        h = h1 + (ff @ lay.w_2 + lay.b_2)
        n_h_lay = int(lay.w_q.shape[0])
        k_buf = np.zeros((n_h_lay, m.seq_len, m.d_head), dtype=np.float32)
        v_buf = np.zeros((n_h_lay, m.seq_len, m.d_head), dtype=np.float32)
        k_buf[:, :t, :] = k
        v_buf[:, :t, :] = v
        kv_cache.append((k_buf, v_buf))

    logits = (h[-1] @ m.w_lm + m.b_lm).astype(np.float32)
    step0_logits = logits.copy()
    generated: list[int] = []
    stop_reason = "max_new_tokens"
    pos = t

    for step in range(max_new_tokens):
        next_tid = int(np.argmax(logits))
        generated.append(next_tid)
        if next_tid == EOS_ID:
            stop_reason = "eos"
            break
        if step + 1 >= max_new_tokens:
            stop_reason = "max_new_tokens"
            break
        if pos >= m.seq_len:
            stop_reason = "context_limit"
            break
        # Instrumented decode step
        h_d = (m.tok_emb[next_tid] + m.pos_emb[pos]).astype(np.float32, copy=True)
        cur_len = pos + 1
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h_d, m.eps)
            q = np.einsum("d,hdk->hk", ln1, lay.w_q)
            k_new = np.einsum("d,hdk->hk", ln1, lay.w_k)
            v_new = np.einsum("d,hdk->hk", ln1, lay.w_v)
            k_buf, v_buf = kv_cache[li]
            k_buf[:, pos, :] = k_new
            v_buf[:, pos, :] = v_new
            k_view = k_buf[:, :cur_len, :]
            v_view = v_buf[:, :cur_len, :]
            scores = np.einsum("hk,htk->ht", q, k_view) * m.scale
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.einsum("ht,htk->hk", weights, v_view)
            attn_sum = np.einsum("hk,hkd->d", ctx, lay.w_o)
            h1 = h_d + attn_sum
            ln2 = m._ln(h1, m.eps)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            if li in lane_lists:
                sub = ff[lane_lists[li]]
                nz_cols = np.where(sub > 0.0)[0]
                for c_i in nz_cols.tolist():
                    lane = lane_lists[li][c_i]
                    val = float(sub[c_i])
                    sym, role = alloc_by_layer[li][lane]
                    if li == final_li:
                        max_gen_act = max(max_gen_act, val)
                    else:
                        max_det_act = max(max_det_act, val)
                    fires.append(
                        {
                            "phase": "decode",
                            "step": step + 1,
                            "token_pos": pos,
                            "layer": li,
                            "lane": lane,
                            "symbol": sym,
                            "role": role,
                            "activation": round(val, 6),
                        }
                    )
            h_d = h1 + (ff @ lay.w_2 + lay.b_2)
        logits = (h_d @ m.w_lm + m.b_lm).astype(np.float32)
        pos += 1

    try:
        decoded = m.tokenizer.decode(generated, strip_special=True)
    except Exception:
        decoded = "<incomplete_utf8>"

    return {
        "generated_ids": generated,
        "decoded_text": decoded,
        "stop_reason": stop_reason,
        "step0_logits": step0_logits,
        "fires": fires,
        "max_det_act": max_det_act,
        "max_gen_act": max_gen_act,
    }


def _eval_prose_nll_and_fires(
    m: FastF32CausalLM,
    passages: list[str],
    alloc_by_layer: dict[int, dict[int, tuple[str, str]]],
) -> dict[str, Any]:
    """Evaluates teacher-forced NLL, Perplexity, and ALL-position dead-lane fires across prose passages."""
    lane_lists = {li: sorted(d.keys()) for li, d in alloc_by_layer.items() if d}
    total_nll = 0.0
    total_tokens = 0
    total_positions = 0
    fires: list[dict[str, Any]] = []

    for p_idx, text in enumerate(passages):
        ids = m.tokenizer.encode(text, add_bos=True, add_eos=False)
        if len(ids) > m.seq_len:
            ids = ids[: m.seq_len]
        t = len(ids)
        total_positions += t
        h = (m.tok_emb[ids] + m.pos_emb[:t]).astype(np.float32, copy=True)
        causal_mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
        for li, lay in enumerate(m.layers):
            ln1 = m._ln(h, m.eps)
            q = np.einsum("td,hdk->htk", ln1, lay.w_q)
            k = np.einsum("td,hdk->htk", ln1, lay.w_k)
            v = np.einsum("td,hdk->htk", ln1, lay.w_v)
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * m.scale + causal_mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.matmul(weights, v)
            attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
            h1 = h + attn_sum
            ln2 = m._ln(h1, m.eps)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            if li in lane_lists:
                sub = ff[:, lane_lists[li]]
                nz_pos, nz_col = np.where(sub > 0.0)
                for pos_i, col_i in zip(nz_pos.tolist(), nz_col.tolist()):
                    lane = lane_lists[li][col_i]
                    sym, role = alloc_by_layer[li][lane]
                    fires.append(
                        {
                            "passage_idx": p_idx,
                            "token_pos": pos_i,
                            "layer": li,
                            "lane": lane,
                            "symbol": sym,
                            "role": role,
                            "activation": round(float(sub[pos_i, col_i]), 6),
                        }
                    )
            h = h1 + (ff @ lay.w_2 + lay.b_2)
        logits = (h[:-1] @ m.w_lm + m.b_lm).astype(np.float64)  # [T-1, V]
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
        targets = ids[1:]
        for pos_i, tgt in enumerate(targets):
            total_nll -= float(log_probs[pos_i, tgt])
        total_tokens += len(targets)

    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "total_positions_checked": total_positions,
        "total_pred_tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": float(math.exp(min(mean_nll, 50.0))),
        "fire_count": len(fires),
        "fires_preview": fires[:10],
    }


def run_unlinked_stress_audit(
    base_bundle: Path,
    linked_bundle: Path,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with open_bundle_dir(base_bundle) as bdir:
        m_base = FastF32CausalLM(bdir)
    with open_bundle_dir(linked_bundle) as ldir:
        linked_manifest = json.loads((ldir / "manifest.json").read_text(encoding="utf-8"))
        m_linked = FastF32CausalLM(ldir)

    alloc = _extract_allocated_lanes_by_layer(linked_manifest, m_linked.n_layers)
    empty_alloc: dict[int, dict[int, tuple[str, str]]] = {li: {} for li in range(m_base.n_layers)}

    def _audit_suite(suite: list[tuple[str, str]]) -> dict[str, Any]:
        exact_tok_matches = 0
        exact_text_matches = 0
        zero_fire_prompts = 0
        det_fire_prompts = 0
        gen_fire_prompts = 0
        step0_max_diff = 0.0
        divergences: list[dict[str, Any]] = []
        fire_events: list[dict[str, Any]] = []

        for pid, prompt in suite:
            rb = _instrumented_greedy_generate(m_base, prompt, empty_alloc, max_new_tokens=max_new_tokens)
            rl = _instrumented_greedy_generate(m_linked, prompt, alloc, max_new_tokens=max_new_tokens)
            s0_diff = float(np.max(np.abs(rl["step0_logits"] - rb["step0_logits"])))
            step0_max_diff = max(step0_max_diff, s0_diff)

            tok_eq = rb["generated_ids"] == rl["generated_ids"]
            txt_eq = rb["decoded_text"] == rl["decoded_text"]
            if tok_eq:
                exact_tok_matches += 1
            if txt_eq:
                exact_text_matches += 1
            if not rl["fires"]:
                zero_fire_prompts += 1
            else:
                if rl["max_det_act"] > 0.0:
                    det_fire_prompts += 1
                if rl["max_gen_act"] > 0.0:
                    gen_fire_prompts += 1
                fire_events.append(
                    {
                        "id": pid,
                        "prompt": prompt.splitlines()[0],
                        "fire_count": len(rl["fires"]),
                        "max_det_act": round(rl["max_det_act"], 6),
                        "max_gen_act": round(rl["max_gen_act"], 6),
                        "first_fires": rl["fires"][:3],
                        "base_output": rb["decoded_text"][:80],
                        "linked_output": rl["decoded_text"][:80],
                    }
                )
            if not tok_eq:
                divergences.append(
                    {
                        "id": pid,
                        "prompt": prompt.splitlines()[0],
                        "step0_logit_diff": s0_diff,
                        "had_dead_lane_fire": bool(rl["fires"]),
                        "base_stop": rb["stop_reason"],
                        "linked_stop": rl["stop_reason"],
                        "base_output": rb["decoded_text"][:80],
                        "linked_output": rl["decoded_text"][:80],
                        "first_fires": rl["fires"][:2],
                    }
                )

        return {
            "total_prompts": len(suite),
            "exact_token_match_count": exact_tok_matches,
            "exact_text_match_count": exact_text_matches,
            "zero_dead_lane_fire_prompts": zero_fire_prompts,
            "detector_fire_prompts": det_fire_prompts,
            "generator_fire_prompts": gen_fire_prompts,
            "step0_max_abs_logit_diff": step0_max_diff,
            "divergences": divergences,
            "fire_events": fire_events,
        }

    hn_report = _audit_suite(HARD_NEGATIVES_30)
    gen_report = _audit_suite(GENERAL_PROMPTS_20)
    base_prose = _eval_prose_nll_and_fires(m_base, PROSE_PASSAGES_10, empty_alloc)
    linked_prose = _eval_prose_nll_and_fires(m_linked, PROSE_PASSAGES_10, alloc)

    return {
        "linked_bundle": str(linked_bundle),
        "base_bundle": str(base_bundle),
        "layer_d_ff": list(m_linked.layer_d_ff),
        "allocated_lanes_by_layer": {
            str(li): len(d) for li, d in alloc.items() if d
        },
        "max_new_tokens": max_new_tokens,
        "hard_negatives_30": hn_report,
        "general_prompts_20": gen_report,
        "prose_perplexity_10": {
            "total_positions_checked": linked_prose["total_positions_checked"],
            "base_mean_nll": round(base_prose["mean_nll"], 6),
            "linked_mean_nll": round(linked_prose["mean_nll"], 6),
            "abs_nll_diff": abs(linked_prose["mean_nll"] - base_prose["mean_nll"]),
            "base_perplexity": round(base_prose["perplexity"], 4),
            "linked_perplexity": round(linked_prose["perplexity"], 4),
            "dead_lane_fire_count": linked_prose["fire_count"],
            "fires_preview": linked_prose["fires_preview"],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-Linked Input Stress Audit for Nerune Linked Bundles")
    ap.add_argument("base_bundle", type=Path)
    ap.add_argument("linked_bundles", type=Path, nargs="+")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    args = ap.parse_args()

    for lb in args.linked_bundles:
        rep = run_unlinked_stress_audit(args.base_bundle, lb, max_new_tokens=args.max_new_tokens)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
