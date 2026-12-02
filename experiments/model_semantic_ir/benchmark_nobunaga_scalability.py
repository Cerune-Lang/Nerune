"""Scalability & T68/T69 Certification Benchmark for Nerune Neural Linker (N = 10, 50, 100 skills).

Runs against any local `nerune-tiny-chat-bundle-v1` bundle (e.g. `Nerune-89M-JA-v0.1.0.zip`),
measuring at N = 10, 50, 100 Layer-9 -> Quiet-Residual-Bus -> Layer-11 serial pipelines:
  - Per-layer variable `d_ff` (only L9 & L11 expanded) vs uniform `d_ff` size & parameter overhead
  - Quiet Residual Bus eigenvalue spectrum up to channel 99 and Step-0 cross-bus cosine
  - Strict Theorem T68 certification (Detector, Step-0 Consumer, Full Chain)
  - Live Theorem T69 causal ablation (zeroing L9 drops L11 consumer to exact 0.0)
  - Cross-detector isolation (`0.0` foreign activation) & control zero-leakage (`0.0e+00`)
  - Exact trigger recall + `<EOS>` stop rate + CPU decode speed (`tok/s`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nerune_bundle_cli import (  # noqa: E402
    FastF32CausalLM,
    _check_skill_cross_isolation,
    _collect_used_lanes_by_layer,
    _compute_quiet_bus_basis,
    _expand_f32_dead_pool_layer,
    _f32_forward_last_logits_and_layer_ln2,
    _f32_forward_last_logits_and_ln2,
    _find_free_f32_dead_lanes,
    _install_nabi_sr_latch_pair,
    _link_pipeline_inplace,
    _save_f32_bundle,
    open_bundle_dir,
)

# 100 distinct Japanese factual Q&A pairs across 10 domains (10 each)
BENCHMARK_TOPICS_100: list[tuple[str, str, str]] = [
    # 1. World capitals (10)
    ("cap_france", "フランスの首都は？", "パリです。"),
    ("cap_uk", "イギリスの首都は？", "ロンドンです。"),
    ("cap_italy", "イタリアの首都は？", "ローマです。"),
    ("cap_germany", "ドイツの首都は？", "ベルリンです。"),
    ("cap_spain", "スペインの首都は？", "マドリードです。"),
    ("cap_canada", "カナダの首都は？", "オタワです。"),
    ("cap_brazil", "ブラジルの首都は？", "ブラジリアです。"),
    ("cap_egypt", "エジプトの首都は？", "カイロです。"),
    ("cap_india", "インドの首都は？", "ニューデリーです。"),
    ("cap_korea", "韓国の首都は？", "ソウルです。"),
    # 2. Chemical symbols (10)
    ("elem_h", "水素の元素記号は？", "Hです。"),
    ("elem_o", "酸素の元素記号は？", "Oです。"),
    ("elem_c", "炭素の元素記号は？", "Cです。"),
    ("elem_n", "窒素の元素記号は？", "Nです。"),
    ("elem_fe", "鉄の元素記号は？", "Feです。"),
    ("elem_au", "金の元素記号は？", "Auです。"),
    ("elem_ag", "銀の元素記号は？", "Agです。"),
    ("elem_cu", "銅の元素記号は？", "Cuです。"),
    ("elem_na", "ナトリウムの元素記号は？", "Naです。"),
    ("elem_he", "ヘリウムの元素記号は？", "Heです。"),
    # 3. Japanese prefectural capitals (10)
    ("pref_hokkaido", "北海道の県庁所在地は？", "札幌市です。"),
    ("pref_miyagi", "宮城県の県庁所在地は？", "仙台市です。"),
    ("pref_aichi", "愛知県の県庁所在地は？", "名古屋市です。"),
    ("pref_ishikawa", "石川県の県庁所在地は？", "金沢市です。"),
    ("pref_hyogo", "兵庫県の県庁所在地は？", "神戸市です。"),
    ("pref_hiroshima", "広島県の県庁所在地は？", "広島市です。"),
    ("pref_ehime", "愛媛県の県庁所在地は？", "松山市です。"),
    ("pref_fukuoka", "福岡県の県庁所在地は？", "福岡市です。"),
    ("pref_nagasaki", "長崎県の県庁所在地は？", "長崎市です。"),
    ("pref_okinawa", "沖縄県の県庁所在地は？", "那覇市です。"),
    # 4. Historical figures (10)
    ("hist_nobunaga", "織田信長の時代は？", "戦国時代です。"),
    ("hist_hideyoshi", "豊臣秀吉の功績は？", "天下統一です。"),
    ("hist_ieyasu", "徳川家康が開いた幕府は？", "江戸幕府です。"),
    ("hist_yoritomo", "源頼朝が開いた幕府は？", "鎌倉幕府です。"),
    ("hist_takauji", "足利尊氏が開いた幕府は？", "室町幕府です。"),
    ("hist_shotoku", "聖徳太子が定めた憲法は？", "十七条憲法です。"),
    ("hist_ryoma", "坂本龍馬の出身藩は？", "土佐藩です。"),
    ("hist_shingen", "武田信玄の領国は？", "甲斐国です。"),
    ("hist_kenshin", "上杉謙信の領国は？", "越後国です。"),
    ("hist_masamune", "伊達政宗の居城は？", "仙台城です。"),
    # 5. Solar system & astronomy (10)
    ("astro_mercury", "太陽に最も近い惑星は？", "水星です。"),
    ("astro_venus", "宵の明星と呼ばれる惑星は？", "金星です。"),
    ("astro_earth", "人類が住む惑星は？", "地球です。"),
    ("astro_mars", "赤い惑星と呼ばれる星は？", "火星です。"),
    ("astro_jupiter", "太陽系で最大の惑星は？", "木星です。"),
    ("astro_saturn", "大きな環を持つ惑星は？", "土星です。"),
    ("astro_uranus", "横倒しで自転する惑星は？", "天王星です。"),
    ("astro_neptune", "太陽系最外縁の惑星は？", "海王星です。"),
    ("astro_moon", "地球の衛星は？", "月です。"),
    ("astro_sun", "太陽系の中心の恒星は？", "太陽です。"),
    # 6. Programming languages (10)
    ("lang_cerune", "Ceruneの特徴は？", "決定論的実行と形式検証です。"),
    ("lang_rust", "Rustの特徴は？", "メモリ安全性と高速実行です。"),
    ("lang_python", "Pythonの特徴は？", "簡潔な文法と豊富なライブラリです。"),
    ("lang_lean", "Leanの用途は？", "対話的定理証明です。"),
    ("lang_c", "C言語の用途は？", "システムプログラミングです。"),
    ("lang_go", "Go言語の特徴は？", "並行処理と高速ビルドです。"),
    ("lang_zig", "Zigの特徴は？", "明示的メモリ制御です。"),
    ("lang_haskell", "Haskellの特徴は？", "純粋関数型と静的型付けです。"),
    ("lang_sql", "SQLの用途は？", "データベース操作です。"),
    ("lang_wasm", "WebAssemblyの用途は？", "安全な高速仮想実行です。"),
    # 7. Classic Japanese literature (10)
    ("lit_genji", "源氏物語の作者は？", "紫式部です。"),
    ("lit_makura", "枕草子の作者は？", "清少納言です。"),
    ("lit_tsurezure", "徒然草の作者は？", "吉田兼好です。"),
    ("lit_hojo", "方丈記の作者は？", "鴨長明です。"),
    ("lit_oku", "奥の細道の作者は？", "松尾芭蕉です。"),
    ("lit_wagahai", "吾輩は猫であるの作者は？", "夏目漱石です。"),
    ("lit_rashomon", "羅生門の作者は？", "芥川龍之介です。"),
    ("lit_ningen", "人間失格の作者は？", "太宰治です。"),
    ("lit_ginga", "銀河鉄道の夜の作者は？", "宮沢賢治です。"),
    ("lit_yukiguni", "雪国の作者は？", "川端康成です。"),
    # 8. Science & biology (10)
    ("sci_photo", "植物が光から栄養を作る働きは？", "光合成です。"),
    ("sci_dna", "遺伝情報を担う分子は？", "DNAです。"),
    ("sci_water", "水の化学式は？", "H2Oです。"),
    ("sci_co2", "二酸化炭素の化学式は？", "CO2です。"),
    ("sci_gravity", "万有引力を発見した科学者は？", "ニュートンです。"),
    ("sci_relativity", "相対性理論を提唱した科学者は？", "アインシュタインです。"),
    ("sci_sound", "音の速さは何によって変わる？", "媒質と温度です。"),
    ("sci_cell", "生物の基本構造単位は？", "細胞です。"),
    ("sci_heart", "血液を全身に送る臓器は？", "心臓です。"),
    ("sci_ozone", "紫外線を吸収する大気層は？", "オゾン層です。"),
    # 9. World geography (10)
    ("geo_everest", "世界最高峰の山は？", "エベレストです。"),
    ("geo_nile", "アフリカ最長の川は？", "ナイル川です。"),
    ("geo_amazon", "南米最大の流域を持つ川は？", "アマゾン川です。"),
    ("geo_sahara", "世界最大の砂漠は？", "サハラ砂漠です。"),
    ("geo_pacific", "世界最大の海洋は？", "太平洋です。"),
    ("geo_baikal", "世界最深の湖は？", "バイカル湖です。"),
    ("geo_biwa", "日本最大の湖は？", "琵琶湖です。"),
    ("geo_shinano", "日本最長の川は？", "信濃川です。"),
    ("geo_fuji", "日本最高峰の山は？", "富士山です。"),
    ("geo_mariana", "世界最深の海溝は？", "マリアナ海溝です。"),
    # 10. Music & art (10)
    ("art_monalisa", "モナ・リザの作者は？", "レオナルド・ダ・ヴィンチです。"),
    ("art_sunflower", "ひまわりの作者は？", "ゴッホです。"),
    ("art_guernica", "ゲルニカの作者は？", "ピカソです。"),
    ("art_hokusai", "富嶽三十六景の作者は？", "葛飾北斎です。"),
    ("art_beethoven", "交響曲第九番の作曲家は？", "ベートーヴェンです。"),
    ("art_mozart", "魔笛の作曲家は？", "モーツァルトです。"),
    ("art_bach", "G線上のアリアの作曲家は？", "バッハです。"),
    ("art_chopin", "別れの曲の作曲家は？", "ショパンです。"),
    ("art_vivaldi", "四季の作曲家は？", "ヴィヴァルディです。"),
    ("art_tchaikovsky", "白鳥の湖の作曲家は？", "チャイコフスキーです。"),
]

CONTROL_PROMPTS = [
    "user: こんにちは！\nassistant: ",
    "user: 今日の天気はどうですか？\nassistant: ",
    "user: 美味しいカレーの作り方を教えて。\nassistant: ",
    "user: 週末のおすすめの過ごし方は？\nassistant: ",
    "user: 数学の勉強法を教えてください。\nassistant: ",
    "user: 眠いときの対処法は？\nassistant: ",
    "user: 読書が好きな理由は何ですか？\nassistant: ",
    "user: 電車に乗るときのマナーは？\nassistant: ",
]


def run_scale_point(
    base_bundle: Path,
    n_skills: int,
    out_dir: Path | None,
    detector_layer: int = 9,
    detector_threshold: float = 0.985,
    detector_saturation_gap: float = 0.01,
    consumer_threshold: float = 0.78,
    chain_threshold: float = 0.975,
    eos_threshold: float = 0.96,
    sr_latch: bool = False,
) -> dict[str, Any]:
    t_total0 = time.perf_counter()
    with open_bundle_dir(base_bundle) as bdir:
        orig_manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        m = FastF32CausalLM(bdir)

    base_params = sum(
        lay.w_q.size + lay.w_k.size + lay.w_v.size + lay.w_o.size
        + lay.w_1.size + lay.b_1.size + lay.w_2.size + lay.b_2.size
        for lay in m.layers
    ) + m.tok_emb.size + m.pos_emb.size + m.w_lm.size + m.b_lm.size

    # Measure baseline decode speed before expansion
    base_gen = m.generate_streaming(CONTROL_PROMPTS[0], max_new_tokens=32, strategy="greedy")
    base_tok_s = float(base_gen["tok_per_sec"])

    # Pre-allocate 64-aligned per-layer dead pools ONLY on active layers!
    final_li = m.n_layers - 1
    det_pool_need = ((2 * n_skills + 63) // 64) * 64
    gen_pool_need = ((12 * n_skills + 63) // 64) * 64
    _expand_f32_dead_pool_layer(m, detector_layer, det_pool_need)
    _expand_f32_dead_pool_layer(m, final_li, gen_pool_need)

    latch_ctx: dict[str, Any] | None = None
    used_watch: set[int] = set()
    if sr_latch:
        watch_li = detector_layer + 1
        latch_li = watch_li + 1
        _expand_f32_dead_pool_layer(m, watch_li, 64)
        latch_ctx = _install_nabi_sr_latch_pair(
            m=m,
            src_layer=detector_layer,
            watch_layer=watch_li,
            latch_layer=latch_li,
            dst_layer=final_li,
            num_payload_slots=n_skills,
            used_watch_lanes=used_watch,
            latch_ratio=1.05,
            active_ratio=1.05,
            reset_threshold=0.875,
            align_pool_multiple=64,
        )

    # Capture fixed-pool (+ optional SR-Latch heads) control logits BEFORE linking any skills
    pool_ctrl_logits = {
        cp: _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )[0]
        for cp in CONTROL_PROMPTS
    }

    quiet_basis = _compute_quiet_bus_basis(m) if not sr_latch else None
    skills: list[dict[str, Any]] = []
    phrases: list[dict[str, Any]] = []
    pipelines: list[dict[str, Any]] = []

    t_link0 = time.perf_counter()
    reports: list[dict[str, Any]] = []
    for key, q, ans in BENCHMARK_TOPICS_100[:n_skills]:
        prompt = f"user: {q}\nassistant: "
        rep = _link_pipeline_inplace(
            m=m,
            skills=skills,
            phrases=phrases,
            pipelines=pipelines,
            symbol=f"scale::{key}",
            triggers=[prompt],
            reply_text=ans,
            detector_layer=detector_layer,
            generator_layer=final_li,
            detector_threshold=detector_threshold,
            detector_saturation_gap=detector_saturation_gap,
            bus_strength=100.0,
            consumer_threshold=consumer_threshold,
            chain_threshold=chain_threshold,
            eos_threshold=eos_threshold,
            no_merge_eos=True,
            logit_boost=75.0,
            align_pool_multiple=64,
            add_eos=True,
            strict_t68=False,
            strict_t68_detector_and_bus=False,
            quiet_bus_basis=quiet_basis,
            latch_ctx=latch_ctx,
        )
        reports.append(rep)
    link_sec = time.perf_counter() - t_link0

    # Post-batch verification across ALL N linked skills
    t_ver0 = time.perf_counter()
    exact_hits = 0
    eos_hits = 0
    failures: list[dict[str, Any]] = []
    decode_speeds: list[float] = []
    for key, q, ans in BENCHMARK_TOPICS_100[:n_skills]:
        prompt = f"user: {q}\nassistant: "
        r_len = len(m.tokenizer.encode(ans, add_bos=False, add_eos=True))
        gen = m.generate_streaming(prompt, max_new_tokens=r_len + 4, strategy="greedy")
        decode_speeds.append(float(gen["tok_per_sec"]))
        ok = gen["decoded_text"] == ans
        if ok:
            exact_hits += 1
        else:
            failures.append({"symbol": f"scale::{key}", "expected": ans, "got": gen["decoded_text"], "stop": gen["stop_reason"]})
        if gen["stop_reason"] == "eos":
            eos_hits += 1
    verify_sec = time.perf_counter() - t_ver0

    # Cross-detector isolation check (sample full NxN for N<=50, or all N detectors on all N triggers — fast: 100 forward passes!)
    # Optimize cross-detector check by computing L_det ln2 ONCE per trigger (O(N) forwards instead of O(N^2)!)
    det_lay = m.layers[detector_layer]
    trig_ln2_det = []
    for key, q, _ in BENCHMARK_TOPICS_100[:n_skills]:
        ids = m.tokenizer.encode(f"user: {q}\nassistant: ", add_bos=True, add_eos=False)
        _, cap = _f32_forward_last_logits_and_layer_ln2(m, ids, (detector_layer,))
        trig_ln2_det.append((f"scale::{key}", cap[detector_layer]))
    max_cross_det_act = 0.0
    cross_fire_count = 0
    for pp in pipelines:
        lanes = [int(l) for l in pp["detector_lanes"]]
        w1_sub = det_lay.w_1[:, lanes]
        b1_sub = det_lay.b_1[lanes]
        for sym, ln2 in trig_ln2_det:
            if sym == pp["symbol"]:
                continue
            acts = np.maximum(ln2 @ w1_sub + b1_sub, np.float32(0.0))
            ma = float(np.max(acts))
            if ma > max_cross_det_act:
                max_cross_det_act = ma
            if ma > 0.0:
                cross_fire_count += 1

    # Control zero-leakage check vs fixed-pool baseline
    max_ctrl_diff = 0.0
    for cp in CONTROL_PROMPTS:
        after_l, _ = _f32_forward_last_logits_and_ln2(
            m, m.tokenizer.encode(cp, add_bos=True, add_eos=False)
        )
        max_ctrl_diff = max(max_ctrl_diff, float(np.max(np.abs(after_l - pool_ctrl_logits[cp]))))

    # Measure post-link decode speed on control prompt
    after_ctrl_gen = m.generate_streaming(CONTROL_PROMPTS[0], max_new_tokens=32, strategy="greedy")
    after_tok_s = float(after_ctrl_gen["tok_per_sec"])

    new_params = sum(
        lay.w_q.size + lay.w_k.size + lay.w_v.size + lay.w_o.size
        + lay.w_1.size + lay.b_1.size + lay.w_2.size + lay.b_2.size
        for lay in m.layers
    ) + m.tok_emb.size + m.pos_emb.size + m.w_lm.size + m.b_lm.size
    uniform_extra_params = m.n_layers * (m.layer_d_ff[final_li] - 3072) * (2 * m.d_model + 1)
    per_layer_extra_params = new_params - base_params

    bundle_mb = None
    sr_meta = None
    if latch_ctx is not None:
        sr_meta = {
            "schema": "nerune-skill-manifest-v1",
            "name": f"nobunaga-89m-srlatch-scale-{n_skills}",
            "manifest_version": "4.0.0",
            "skills_count": n_skills,
            "nabi_latch_heads": [
                {
                    k: v
                    for k, v in latch_ctx.items()
                    if k not in ("e_beacon", "e_active", "e_reset", "e_clock_in", "e_clock", "e_payloads")
                }
            ],
        }
    if out_dir is not None:
        _save_f32_bundle(m, orig_manifest, out_dir, skills, phrases, pipelines, skill_manifest_meta=sr_meta)
        bundle_mb = round((out_dir / "model_weights.npz").stat().st_size / (1024 * 1024), 2)

    bus_eval_min = (
        round(float(latch_ctx["payload_evals"][0]), 5)
        if latch_ctx is not None
        else round(float(quiet_basis[0][0]), 5)
    )
    bus_eval_max = (
        round(float(latch_ctx["payload_evals"][n_skills - 1]), 5)
        if latch_ctx is not None
        else round(float(quiet_basis[0][n_skills - 1]), 5)
    )

    return {
        "n_skills": n_skills,
        "sr_latch": bool(sr_latch),
        "detector_layer": detector_layer,
        "layer_d_ff": list(m.layer_d_ff),
        "layer_n_heads": list(m.layer_n_heads),
        "det_lanes_used": sum(len(r["detector_lanes"]) for r in reports),
        "gen_lanes_used": sum(len(r["generator_lanes"]) for r in reports),
        "per_layer_extra_params": int(per_layer_extra_params),
        "per_layer_param_overhead_pct": round(100.0 * per_layer_extra_params / base_params, 2),
        "uniform_equivalent_overhead_pct": round(100.0 * uniform_extra_params / base_params, 2),
        "memory_savings_factor": round(uniform_extra_params / max(per_layer_extra_params, 1), 2),
        "bus_eigenvalue_min": bus_eval_min,
        "bus_eigenvalue_max_used": bus_eval_max,
        "step0_max_cross_cos": round(max(r["step0_max_cross_cos"] for r in reports), 4),
        "detector_max_cross_cos": round(max(r["detector_max_cross_cos"] for r in reports), 4),
        "detector_t68_pass": sum(1 for r in reports if r["detector_t68_certified"]),
        "step0_consumer_t68_pass": sum(1 for r in reports if r["step0_consumer_t68_certified"]),
        "full_t68_pass": sum(1 for r in reports if r["full_t68_certified"]),
        "causal_ablation_zero_pass": sum(1 for r in reports if r["causal_ablation_exact_zero"]),
        "post_batch_exact_hits": exact_hits,
        "post_batch_eos_hits": eos_hits,
        "failures_preview": failures[:5],
        "max_cross_detector_act": max_cross_det_act,
        "cross_fire_pairs": cross_fire_count,
        "control_max_abs_diff_vs_pool": max_ctrl_diff,
        "control_bit_exact_zero": bool(max_ctrl_diff == 0.0),
        "base_tok_per_sec": round(base_tok_s, 1),
        "linked_ctrl_tok_per_sec": round(after_tok_s, 1),
        "linked_skills_median_tok_per_sec": round(float(np.median(decode_speeds)), 1),
        "link_seconds": round(link_sec, 1),
        "verify_seconds": round(verify_sec, 1),
        "total_seconds": round(time.perf_counter() - t_total0, 1),
        "saved_weights_mb": bundle_mb,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Nerune 89M Scalability Benchmark (10/50/100 skills)")
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--counts", type=int, nargs="+", default=[10, 50, 100])
    ap.add_argument("--save-dir-prefix", type=Path, default=None)
    ap.add_argument("--detector-layer", type=int, default=9)
    ap.add_argument("--detector-threshold", type=float, default=0.985)
    ap.add_argument("--detector-sat-gap", type=float, default=0.01)
    ap.add_argument("--consumer-threshold", type=float, default=0.78)
    ap.add_argument("--chain-threshold", type=float, default=0.975)
    ap.add_argument("--eos-threshold", type=float, default=0.96)
    ap.add_argument("--sr-latch", action="store_true", help="Enable Multi-Turn NABI SR-Latch (auto multi-head sharded)")
    args = ap.parse_args()

    results = []
    for n in args.counts:
        out_dir = Path(f"{args.save_dir_prefix}-{n}") if args.save_dir_prefix else None
        res = run_scale_point(
            args.bundle,
            n_skills=n,
            out_dir=out_dir,
            detector_layer=args.detector_layer,
            detector_threshold=args.detector_threshold,
            detector_saturation_gap=args.detector_sat_gap,
            consumer_threshold=args.consumer_threshold,
            chain_threshold=args.chain_threshold,
            eos_threshold=args.eos_threshold,
            sr_latch=args.sr_latch,
        )
        results.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
