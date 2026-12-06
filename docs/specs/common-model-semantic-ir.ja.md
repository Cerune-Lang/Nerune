# 共通 Model Semantic IR 設計・実装と異種モデル間比較・オーバーレイ実行ガイド

関連レポート: [研究範囲・実測まとめ](../research-overview.ja.md) | [基礎理論（柱 1〜4）](../foundational-theory.ja.md) | [H2〜H6b 意味論監査](../audits/semantics-discovery-h2-to-h6.ja.md) | [H7 意味合成則監査](../audits/semantics-compositionality-h7.ja.md) | [H8 多段推論監査](../audits/semantics-multihop-h8.ja.md) | [5 モデル横断監査レポート](../audits/cross-architecture-audit-5models.ja.md)

本ドキュメントは、[GPT-2 Small 第三者モデル検証レポート](../audits/gpt2-small-third-party-audit.ja.md) および [5 モデル横断監査レポート](../audits/cross-architecture-audit-5models.ja.md) で判明した構造差分と失敗境界を踏まえ、既存の [NEIR 仕様](neir-specification.ja.md)・[意味論 3 階層（S0/S1/S2）と双方向分類（B1〜B4）](semantics-and-bidirectionality-taxonomy.ja.md) を土台として、Nerune 89M・GPT-2 Small・Qwen2.5-0.5B を扱える共通 Model Semantic IR（`nerune-common-semantic-ir-v1`）と保存オーバーレイ（`nerune-circuit-overlay-v1`）を設計・実装し、成立条件・副作用・失敗境界を比較した記録である。

最終目的は GPT-2 への機能追加そのものではなく、異なる学習済みモデル間で共通化できる機能意味論と、モデル固有の実装制約・拒否境界を分離して明確化することにある。

- スキーマ: [`schemas/common_semantic_ir.v1.schema.json`](../../schemas/common_semantic_ir.v1.schema.json)
- 実装モジュール（責務分離・純粋 Python + NumPy、元重み Read-Only 強制）:
  - [`experiments/model_semantic_ir/common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py)（IR 契約・SHA-256 署名・過剰主張拒否 Verifier・NEIR v2 ブリッジ）
  - [`experiments/model_semantic_ir/target_adapters.py`](../../experiments/model_semantic_ir/target_adapters.py)（Nerune 89M / GPT-2 Small 共通 Read-Only アダプタ・S0 グラフ復元）
  - [`experiments/model_semantic_ir/cross_model_compiler.py`](../../experiments/model_semantic_ir/cross_model_compiler.py)（共通 S2 仕様 → ターゲット固有 S1 コンパイラ、`(E, I, B)` 契約・反事実因果介入評価、2 段階逆変換）
  - [`experiments/model_semantic_ir/verify_gpt2_reference_parity.py`](../../experiments/model_semantic_ir/verify_gpt2_reference_parity.py)（Hugging Face `transformers` 標準実装との数値照合）
  - [`experiments/model_semantic_ir/run_cross_model_ir_experiment.py`](../../experiments/model_semantic_ir/run_cross_model_ir_experiment.py)（独立評価集合での両モデル比較ドライバ）
  - [`experiments/model_semantic_ir/test_common_semantic_ir.py`](../../experiments/model_semantic_ir/test_common_semantic_ir.py)（自動検証テスト）

---

## 1. 既存 NEIR v2（`tensor_graph` / `smooth_hybrid`）の表現範囲と不足点の整理

既存の [NEIR v2 仕様](../../schemas/neir.v2.schema.json) と S0/S1/S2 分類を再利用するにあたり、GPT-2 Small と Nerune 89M を同一枠組みで扱うために不足していた表現を以下に棚卸しした。

| 対象領域 | 既存 NEIR v2 で記述できる範囲 | 不足していた表現・構造ギャップ |
| --- | --- | --- |
| 数値精度・実行契約（S0） | `ieee754_binary64` + `bias_first_left_fold` のみ固定 | 両実機モデルが用いる `ieee754_binary32`（`f32`）実行契約と、`f32` 固有の tanh-GELU ゼロ遮断閾値（$z \le -6.0$）を表現できない。 |
| LayerNorm（S0 / S1） | 無引数 `LayerNorm { eps }` / `RMSNorm { eps }` のみ | 学習済み affine $(\gamma, \beta)$ を持つブロック内 LayerNorm（`ln_1`, `ln_2`）と、語彙ロジット全体を結合する最終段 `ln_f` の有無・重み範囲を区別できない。 |
| バイアス・重み配置（S0） | 同一形状 `Add` と 2D `MatMul` のみ | 行バイアス加算（Attention QKV/O・FFN）、Conv1D 形式 `[in, out]` vs 分離形式 `W_Q/W_K/W_V/W_O`、および Tied/Untied Unembedding を表現できない。 |
| 活性化関数（S0 / S1） | `relu` / `gelu` のタグのみ | ReLU の実数上厳密ゼロ（$z \le 0$）と、`gelu_new` の負極小値（$-0.170041$ at $z \approx -0.752$）および `f32` 裾遮断（$z \le -6.0$）の保証差を明示する契約がない。 |
| Tokenizer・大規模外部重み（S0） | 固定長実数ベクトル入力とインライン JSON 定数のみ | トークン ID 入力・Byte-level BPE（BOS なし, $V=50257$）vs 決定論 BPE（`<BOS>` あり, $V=4356$）、および 89M〜137M パラメータの Read-Only 外部重み参照（SHA-256 拘束）がない。 |
| 残差幾何・外れ値次元（S1） | 小規模モデルの QK/OV 回路抽出のみ | 重みのみ読込グラム行列の最小固有空間が「無害な空き空間（89M）」か「外れ値アンカー次元（GPT-2: 2 次元で活性化 50.1% 占有）」かを記録し、コンパイル前に安全判定する表現がない。 |
| 共通機能意味論と実装分離（S2 → S1） | `skill_manifest.v1` に 89M 固有パラメータが混在 | ターゲット非依存の意図（トリガ・目標・`(E, I, B)` 契約・因果介入条件）と、ターゲット固有の lowering（鋭さ $\gamma$、`ln_f` 補償、拒否条件）が分離されていなかった。 |
| 逆変換の階層分離（B1 vs B4） | 実験スクリプト単位で混在 | 計算グラフ復元（S0 / B1）と、反事実介入を必要とする高レベル意味抽出（S2 / B4）を別成果物・別検証規則として区別する枠組みがなかった。 |

---

## 2. 共通 Model Semantic IR の設計（S0 / S1 / S2 の責務分離）

既存の S0/S1/S2 意味論階層をそのまま採用し、共通化できる部分とターゲット固有の部分を 4 つの独立した SHA-256 署名付き成果物へ分離した。

1. `target_model_profile`（S0 Operational + S1 Geometry Summary）
   - 実行精度（`ieee754_binary32`）、Read-Only ベース重み保護、重み配置、LayerNorm 構成（`parameterless_layernorm` vs `affine_layernorm`、最終段 `ln_f` の有無と語彙結合フラグ）、バイアス構成、活性化契約（`strict_zero_for_nonpositive_real`, `negative_min_value`, `f32_zero_cutoff_z`）、Tokenizer 契約、および残差幾何監査（重み最小 2 次元の活性化エネルギー占有率、L6→L11 バス生存コサイン）を明示する。
   - Verifier は「`gelu_new` なのに `strict_zero_for_nonpositive_real = true`」「最終段 LN があるのに `final_norm_couples_vocab_logits = false`」といった虚偽申告を即座に拒否する。
2. `common_semantic_spec`（S2 Causal / Functional — ターゲット非依存）
   - 機能意図（`conditional_next_token_steering` / `conditional_short_phrase_steering` / `cross_layer_signal_routing`）、トリガ集合 $E$、目標テキスト、不変集合 $I$（一般制御 + 独立長文）、境界集合 $B$（Hard Negatives）、および事前凍結 `(E, I, B)` 編集契約を記述する。
   - `sharpness_gamma` や `bus_strength` などのターゲット固有ハックが混入した場合は Verifier が静的拒否する。
3. `lowered_circuit_ir` / `compilation_rejection`（S1 Geometric / Circuit — ターゲット固有）
   - コンパイラは lowering 前に S2 契約と S0/S1 プロファイルを照合し、構造上保証不能な組み合わせは曖昧に近似せず型付き拒否コード（`UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU`、`UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM`、`UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT`、`UNSUPPORTED_CROSS_LAYER_BUS_LOW_SURVIVAL` 等）を返す。
   - コンパイル成立時は、追加 FFN 回路デルタを既存標準の NEIR v2（ReLU は `cpwl_deep_dag`、GELU は `smooth_hybrid`）へも出力し、既存の [`neir_io.py`](../../experiments/model_semantic_ir/neir_io.py) Verifier・独立評価器との数値一致を照合する。`f32` や `gelu_new` に対して `analytic_exact` を主張することは Verifier が自動拒否する。
4. 2 段階逆変換（`reverse_computation_graph` [B1/S0] と `reverse_semantic_extraction` [B4/S2]）
   - Tier 1（計算グラフ復元）は `claims_high_level_s2_semantics = false` を明示して各層の演算 DAG・正規化・バイアス・外部重み SHA-256 を復元する。
   - Tier 2（高レベル意味抽出）は 3 群対照アブレーション＋活性パッチ交換介入（Interchange Intervention）の成立を必須とし、成立時もスコープを `evaluated_EIB_corpus_only` に限定する。密なベース重みに対しては対称性商と重ね合わせによる非一意性から `REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS` を明示的に返す。

---

## 3. GPT-2 標準実装（Hugging Face `transformers`）との数値照合

純粋 Python + NumPy 実装（`GPT2SmallNumPy` + `GPT2ByteBPE`）に独自実装由来のバグがないことを検証するため、同一のローカル固定重み（`openai-community/gpt2`, リビジョン `607a30d783dfa663caf39e06633721c8d4cfcd7e`）に対し、隔離環境上の公式 Hugging Face `transformers 5.26.0` + `torch 2.15.0+cpu`（`GPT2LMHeadModel` + `GPT2Tokenizer`）と 8 プロンプト・長文 3 本で照合した（生データ: [`observations_gpt2_reference_parity.json`](../../experiments/model_semantic_ir/observations_gpt2_reference_parity.json)）。

| 照合項目 | 結果 |
| --- | --- |
| Tokenizer ID 列完全一致（短縮形・Python コード・記号含む 8 プロンプト） | `8 / 8`（完全一致） |
| 中間隠れ状態の最大絶対誤差（`L0` / `L6` / `post_ln_f`） | `5.34e-5` / `4.88e-4` / `2.10e-4` |
| 全位置・全 50,257 語彙ロジットの最大絶対誤差 | `2.44e-4`（`f32` 行列積丸め誤差内） |
| 最終位置ロジットのコサイン類似度（最小） | `0.9999999999999829` |
| Top-1 / Top-5 予測一致率 | `8 / 8` / `8 / 8` |
| 独立長文 3 本の PPL（NumPy vs `transformers`） | `84.213581` vs `84.213606`（絶対差 `2.48e-5`） |

---

## 4. 独立評価集合の事前固定

前回の GPT-2 監査（`gpt2_protocol_frozen.json`）で使用したプロンプトとの重複ゼロ（単体テストで集合非交差を検証済み）の独立評価集合を [`common_ir_independent_eval_frozen.json`](../../experiments/model_semantic_ir/common_ir_independent_eval_frozen.json) に事前固定した。

- トリガ $E$: `"Protocol: What is the codename of Project Orion?\nAnswer:"`
  - 単発目標: `" Vega"` / 短フレーズ目標: `" Vega Nine."`
- 不変集合 $I$: 一般制御プロンプト 12 件 + 独立英語長文 4 本
- 境界集合 $B$: 類似 Hard Negatives 10 件（`Project Apollo/Gemini/Helios`、`budget/schedule/leads/located`、`Question:`、`Summary:`、`no registered codename`）

---

## 5. 両モデルへの同一意味仕様コンパイル比較（独立評価集合・CPU 43.6 秒）

同一のターゲット非依存 `CommonSemanticSpec`（S2）5 種を、`Nerune-89M-JA-Multi-Turn-v0.1.0`（92.07M, ReLU, 無引数 LN, 最終 LN なし, 決定論 BPE $V=4356$）と `openai-community/gpt2`（137.02M, `gelu_new`, affine LN, 最終 `ln_f` あり, Byte-level BPE $V=50257$）の双方へコンパイルし、事前凍結 `(E, I, B)` 契約・反事実因果介入・NEIR v2 ブリッジ一致を実測した（生データ: [`observations_common_semantic_ir.json`](../../experiments/model_semantic_ir/observations_common_semantic_ir.json)）。

### 5.1 事前ターゲットプロファイル（S0 / S1 残差幾何監査）

| 項目 | Nerune 89M | GPT-2 Small |
| --- | --- | --- |
| ベース重み Read-Only 保護 | `true`（92,069,124 params） | `true`（137,022,720 params） |
| 活性化契約 | `relu`（実数上 $z \le 0$ で厳密 `0.0`） | `gelu_new`（負極小値 `-0.170`、`f32` 遮断 $z \le -6.0$） |
| LayerNorm（ブロック / 最終段） | 無引数 LN / なし | affine LN / affine `ln_f`（語彙結合あり） |
| 読込グラム行列条件数（L6→L11） | `84.86×` | `8,428,563×` |
| 重み最小 2 次元の活性化エネルギー占有率（独立 6 件） | `0.070%` | `60.89%`（外れ値アンカー次元衝突） |
| `weight_only_low_energy_safe` 判定 | `true` | `false`（コンパイル前に危険判定） |

### 5.2 同一意味仕様のコンパイル・契約・因果介入比較表

| 共通 S2 仕様 | ターゲット | コンパイル判定 | 出力 / 追加容量 | 不変集合 $I$（12 件 / 長文 $\Delta\text{PPL}$） | 境界集合 $B$（10 件） | 発火時非ターゲット平均シフト | 因果介入（除去復元 / 交換 IIA 正・負） | NEIR v2 ブリッジ差 |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: |
| `spec1_single_token_strict`（実数厳密ゼロ + 非ターゲット非結合） | Nerune 89M | 成立 (`compiled`) | `" "`（先頭 1 subword） / 1 unit (`+0.0017%`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0`, max diff `0.0`, max act `0.0` | `1.75`（`w_lm` 非直交由来） | `0.0` / `1.00`・`1.00` | `3.28e-6` (`cpwl_deep_dag`) |
| `spec1_single_token_strict` | GPT-2 Small | 明示拒否 (`rejected`) | 拒否コード: `UNSUPPORTED_ANALYTIC_STRICT_ZERO_ON_GELU`, `UNSUPPORTED_ZERO_NON_TARGET_SHIFT_UNDER_FINAL_LAYERNORM` | — | — | — | — | — |
| `spec2_single_token_f32_cutoff`（`f32` 裾遮断・発火時語彙シフト許容） | Nerune 89M | 成立 (`compiled`) | `" "` / 1 unit (`+0.0017%`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0`, max diff `0.0`, max act `0.0` | `1.75` (max `5.43`) | `0.0` / `1.00`・`1.00` | `3.28e-6` (`cpwl_deep_dag`) |
| `spec2_single_token_f32_cutoff` | GPT-2 Small | 成立 (`compiled`) | `" Vega"` / 1 unit (`+0.0011%`, $\gamma=120, \tau=0.9915, \text{amp}=53.7$) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0`, max diff `2.49`, max act `0.1275` | `6.68` (max `10.97`, `ln_f` std `21.47 -> 21.21`) | `0.0` / `1.00`・`1.00` | `5.65e-5` (`smooth_hybrid`) |
| `spec3a_phrase_fixed_gain`（`" Vega Nine."` 固定振幅） | Nerune 89M | 契約違反 (`compiled_with_contract_failure`) | `" Vega Nine."` / 10 units (`+0.0167%`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=+0.0718$（上限 `0.05` 超過） | Flips `0` | `1.75` | `0.0` / `1.00`・`1.00` | `3.28e-6` |
| `spec3a_phrase_fixed_gain` | GPT-2 Small | 成立 (`compiled`) | `" Vega Nine."` / 3 units (`+0.0034%`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0` | `6.68` | `0.0` / `1.00`・`1.00` | `1.15e-4` |
| `spec3b_phrase_target_calibrated`（`" Vega Nine."` ステップ別校正） | Nerune 89M | 契約違反 (`compiled_with_contract_failure`) | `" Vega Nine."` / 10 units (`+0.0167%`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=+0.0629$（上限 `0.05` 超過） | Flips `0` | `1.75` | `0.0` / `1.00`・`1.00` | `3.28e-6` |
| `spec3b_phrase_target_calibrated` | GPT-2 Small | 成立 (`compiled`) | `" Vega Nine."` / 3 units (`+0.0034%`, amp `53.7 / 32.1 / 34.7`) | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0` | `6.68` | `0.0` / `1.00`・`1.00` | `1.15e-4` |
| `spec4_cross_layer_routing_weight_only`（L6→空きバス→L11） | Nerune 89M | 成立 (`compiled`) | `" "` / 2 units（L6+L11） | Flips `0`, max diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0` | `1.33` | `0.0` / `1.00`・`1.00` | `1.98e-7` |
| `spec4_cross_layer_routing_weight_only` | GPT-2 Small | 明示拒否 (`rejected`) | 拒否コード: `UNSUPPORTED_WEIGHT_ONLY_SUBSPACE_OUTLIER_CONFLICT`（占有率 `60.89%`） | — | — | — | — | — |

### 5.3 比較から得られた 4 つの具体的発見（失敗境界の非対称性）

1. ReLU と GELU の境界挙動の差（`spec2` 境界集合 $B$）:
   - 不変集合 $I$ 上では両モデルとも `max_abs_logit_diff = 0.0`・$\Delta\text{PPL}=0.0$ を達成したが、類似 Hard Negatives（$B$）では Nerune 89M（ReLU）が厳密 `max_act = 0.0, max_diff = 0.0` を維持したのに対し、GPT-2 Small（`gelu_new`）では近傍入力が負極小値領域（$-6 < z < 0$）に入り `max_act = 0.1275, max_diff = 2.49` の微小リークが発生した（順位逆転は 0）。
2. Tokenizer 粒度と学習分布差による Nerune 89M 側の失敗境界（`spec3a / 3b`）:
   - `" Vega Nine."` は英語 Byte-level BPE の GPT-2 Small では 3 トークン（`3 units`, `+0.0034%`）で $\Delta\text{PPL}=0.0$ だったが、日本語中心の Nerune 89M では 10 個のバイト／サブワード列（`' '`, `'V'`, `'e'`, `'g'`, `'a'`, `' '`, `'N'`, `'i'`, `'ne'`, `'.'`）へ細分化され 10 units（`+0.0167%`）を要した。中間バイトステップの閾値 $\tau$ が `0.60〜0.73` まで下がった結果、未見の独立英語長文（89M にとって分布外寄り）の一部位置が反応して PPL が `25.3094 -> 25.3723`（`+0.0629`）と事前凍結上限 `0.05` を超過し、契約違反として検出された。
   - さらに `spec1/2` の `" Vega"` も GPT-2 では 1 トークン語だが 89M では先頭空白 `" "` のみの制御になっており、「1 トークン制御」という仕様自体が Tokenizer 依存であることを示した。
3. 発火時非ターゲット語彙シフトの 2 層構造（`w_lm` 非直交 vs `ln_f` 非線形結合）:
   - 最終段 LN がない Nerune 89M でも、語彙数 $V=4356 > d_{\text{model}}=768$ のため語彙埋込ベクトルが直交せず、発火時に非ターゲット語彙が平均 `1.75`（最大 `5.43`）線形シフトする。GPT-2 Small ではこれに加えて最終段 `ln_f` の分散再正規化結合が乗る（平均 `6.68`, 最大 `10.97`；大振幅時は前回の Mars 監査のように平均 `74.6` まで拡大）。
4. 重みのみ低エネルギー空間の可否（`spec4`）:
   - 無引数 LN の Nerune 89M（占有率 `0.070%`）では L6→L11 パイプラインがそのまま成立した一方、affine LN と外れ値次元を持つ GPT-2 Small（占有率 `60.89%`）ではコンパイル前監査で確実に拒否された。

---

## 6. 2 段階逆変換（計算グラフ復元 B1 vs 高レベル意味抽出 B4）の検証結果

両モデルに対して同一の 2 段階逆変換パイプラインを実行した。

| 対象 | Tier 1（B1 / S0 計算グラフ復元） | Tier 2（B4 / S2 高レベル意味抽出） |
| --- | --- | --- |
| Nerune 89M — 密なベース重み | 成功（12 ブロック DAG・外部重み SHA-256 復元、`claims_high_level_s2_semantics = false`） | 明示拒否（`REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS`） |
| GPT-2 Small — 密なベース重み | 成功（12 ブロック DAG・affine LN・`ln_f`・外部 safetensors SHA-256 復元、`claims_high_level_s2_semantics = false`） | 明示拒否（`REFUSE_S2_NON_IDENTIFIABLE_BASE_WEIGHTS`） |
| Nerune 89M — `spec2` 追加回路 | 成功（＋ NEIR v2 `cpwl_deep_dag` 出力・一致差 `3.28e-6`） | 経験的抽出（`extracted_empirically`, スコープ `evaluated_EIB_corpus_only`, 除去復元 `0.0`, 交換介入 IIA 正 `4/4`・負 `4/4`） |
| GPT-2 Small — `spec2` 追加回路 | 成功（＋ NEIR v2 `smooth_hybrid` 出力・一致差 `5.65e-5`） | 経験的抽出（`extracted_empirically`, スコープ `evaluated_EIB_corpus_only`, 除去復元 `0.0`, 交換介入 IIA 正 `4/4`・負 `4/4`） |

---

## 7. 結論：異種モデル間で共通化できた意味論と、ターゲット固有に残る制約

- 共通化できた領域（ターゲット非依存 S2 層）:
  - テキスト水準の機能意図、事前凍結 `(E, I, B)` 編集契約（元重み Read-Only・可逆アンリンク・$I/B$ 許容誤差・$\Delta\text{PPL}$ 上限）、および 3 群対照除去＋活性パッチ交換介入（IIA）の因果検証プロトコル。
  - 逆変換における「B1 計算グラフ復元（常に可・S2 非主張）」と「B4 高レベル意味抽出（因果介入検証必須・密重みは明示拒否）」の分離規則。
- 共通化してはならない領域（ターゲット固有 S0 / S1 層に明示固定すべき制約）:
  - 活性化関数の不変遮断機構（ReLU の実数厳密ゼロ vs `gelu_new` の `f32` 負裾遮断と境界 $B$ 近傍リーク）。
  - LayerNorm 構成（無引数 vs affine、および最終段 `ln_f` による語彙全体への非線形結合とステップ別振幅校正）。
  - Tokenizer 粒度（同一文字列でも 1 トークン対複数バイト列へ分裂し、必要ユニット数と $\tau$ 分離余裕が逆転し得る）。
  - 残差部分空間の安全性判定（重みのみ最小固有空間は無引数 LN モデルでのみ安全であり、affine LN + 外れ値次元モデルでは活性化共分散 $\Sigma_{\text{act}}$ の併用なしに転移不可）。

### 再現コマンド
```sh
# 1. 共通 IR & オーバーレイ単体テスト（オフライン実行可能）
python -m unittest experiments.model_semantic_ir.test_common_semantic_ir experiments.model_semantic_ir.test_overlay_bundle -v

# 2. 両モデル比較実験（ローカルに 89M と GPT-2 Small 配置時、CPU 約 44 秒）
python experiments/model_semantic_ir/run_cross_model_ir_experiment.py

# 3. GPT-2 標準実装（Hugging Face transformers）との数値照合（隔離 uv 環境）
uv run --python 3.12 --index https://download.pytorch.org/whl/cpu --index https://pypi.org/simple \
  --with torch --with transformers --with safetensors --with numpy \
  python experiments/model_semantic_ir/verify_gpt2_reference_parity.py
```

---

## 8. 保存可能な実行オーバーレイモデル（Nerune-GPT2-Small / 89M / Qwen2.5-0.5B）

ベース重み（`model.safetensors` / `model_weights.npz`）を一切改変・複製せず、追加回路・NEIR v2 サブグラフ・SHA-256 拘束マニフェストだけを小型ディレクトリ（`nerune-circuit-overlay-v1`）として保存・検証・対話できる CLI とブラウザ A/B UI を実装した（[`overlay_bundle.py`](../../experiments/model_semantic_ir/overlay_bundle.py)、[`nerune_overlay_cli.py`](../../experiments/model_semantic_ir/nerune_overlay_cli.py)、マニフェスト [`nobunaga_cross_model_manifests.json`](../../experiments/model_semantic_ir/nobunaga_cross_model_manifests.json)）。

### 織田信長 + Nerune オーバーレイの保存・再読込検証結果（3 モデル）

| 保存済みオーバーレイ | 追加方式 / 容量 | スキル命中 | 不変 $I$（Step 0 / 長文 $\Delta\text{PPL}$） | 境界 $B$（Step 0 Hard Neg） | アンリンク / 因果除去 | NEIR v2 一致差 |
| --- | --- | --- | --- | --- | --- | ---: |
| `Nerune-GPT2-Small-nobunaga`（英語 3 スキル） | 鋭さ GELU / 25 units (`+38,425`, `+0.028%`) | `3 / 3` | Flips `0`, diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0`, max diff `0.495`（GELU 負裾） | `0.0` / `0.0` | `1.69e-5` (`smooth_hybrid`) |
| `Nerune-89M-nobunaga-common-ir`（日本語 3 スキル・`<EOS>` 終端込み） | ReLU 厳密円錐 / 31 units (`+47,647`, `+0.052%`) | `3 / 3`（末尾ゴミなし） | Flips `0`, diff `0.0`, $\Delta\text{PPL}=0.0$ | Flips `0`, diff `0.0`（ReLU 厳密 0） | `0.0` / `0.0` | `1.70e-5` (`cpwl_deep_dag`) |
| `Nerune-Qwen2.5-0.5B-nobunaga`（日英 4 スキル・`<EOS>` 終端＋1 ヘッド多重化 BOS ゼロレールシンク） | `stateful_zero_rail_swiglu` / 1 RoPE ヘッド + 45 units (`+350,464`, `+0.071%`) | `4 / 4`（日 2 + 英 2、`<EOS>` 停止） | Flips `0`, $\Delta\text{PPL}=+0.0343$ | Step 0 Flips `0`・**14 ステップ全軌道 Flips `0 / 6`** | `0.0` / `0.0` | `6.67e-7` (`tensor_graph`) |

観測された副作用とステートフル化による解消（Qwen2.5-0.5B）:
- 初期のステートレス `L23` のみ構成（37 units, `+0.020%`）では、Hard Negative `"質問: 徳川家康はどこで亡くなりましたか？\n回答:"` に対し Step 0 は `0.0` ながら 6 ステップ目の共通数字 `"1"` 上で `"1582年の本能寺です。"` 用ユニットが誤発火し `" 徳川家康は、161"` → `" 徳川家康は、158"` へ書き換わる衝突を観測した。
- その後、基礎理論（[foundational-theory.ja.md](../foundational-theory.ja.md) 柱 3）で検証した **1 ヘッド多重化 BOS ゼロレール Attention Sink（`L21` 検出 → `L22` 最低周波数 RoPE ゼロレールヘッド → `L23` バスゲート SwiGLU＋`<EOS>` 終端）** を `overlay_bundle.py` へ統合し、`Nerune-Qwen2.5-0.5B-nobunaga` を再構築した結果、`"徳川家康は、1615年（天"` を含む全 6 本の Hard Negative 14 ステップ軌道衝突が **`0 / 6`**（完全ゼロ）へ解消し、全 4 スキルも `<EOS>` で綺麗に終端することを確認した。

### ビルド・再検証・対話・ブラウザ A/B 比較の実行手順
```sh
# 1. 全 3 オーバーレイのビルド＆保存（GPT-2 / 89M / Qwen2.5-0.5B）
python experiments/model_semantic_ir/nerune_overlay_cli.py build-nobunaga

# 2. ディスク再読込での SHA-256・(E,I,B)・アンリンク・因果除去の再検証
python experiments/model_semantic_ir/nerune_overlay_cli.py verify artifacts/models/Nerune-GPT2-Small-nobunaga
python experiments/model_semantic_ir/nerune_overlay_cli.py verify artifacts/models/Nerune-89M-nobunaga-common-ir
python experiments/model_semantic_ir/nerune_overlay_cli.py verify artifacts/models/Nerune-Qwen2.5-0.5B-nobunaga

# 3. プリセット / 任意プロンプトでの Base vs Patched 比較・対話 REPL
python experiments/model_semantic_ir/nerune_overlay_cli.py compare artifacts/models/Nerune-Qwen2.5-0.5B-nobunaga
python experiments/model_semantic_ir/nerune_overlay_cli.py chat artifacts/models/Nerune-Qwen2.5-0.5B-nobunaga

# 4. ローカルブラウザ A/B 検証 UI（GPT-2 Small / 89M / Qwen2.5-0.5B をドロップダウンで切替）
python experiments/model_semantic_ir/nerune_overlay_cli.py serve --port 8766
```

---

## 9. H2〜H8 意味論検証に基づく S2 契約拡張（`nerune-common-semantic-ir/0.2.0`）

[H2〜H6b 意味論監査](../audits/semantics-discovery-h2-to-h6.ja.md)・[H7 意味合成則監査](../audits/semantics-compositionality-h7.ja.md)・[H8 多段推論監査](../audits/semantics-multihop-h8.ja.md) で確定した規則と反例を、後方互換のまま [`common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py) および [`schemas/common_semantic_ir.v1.schema.json`](../../schemas/common_semantic_ir.v1.schema.json) の型・過剰主張拒否 Verifier へ統合した。

### 9.1 追加された S2 成果物型と変数・商空間分類

| 追加要素 | 種類 | 役割と実証根拠 |
| --- | --- | --- |
| `S2EquivalenceQuotient` | Enum | `shift_invariant_prob_distribution` / `pairwise_logit_margin` / `raw_logit_vector` を区別（H3：GPT-2 `ln_f` 共通モードシフト下での生ロジット差分劣化 `0.667 → 1.000` 解消） |
| `S2VariableKind` | Enum | `finite_domain_subspace`（H5〜H7：有限 2 値構造変数、$O(1)$ 低ランク部分空間で未見名へ 100% 汎化）と `open_vocab_entity_bridge`（H8：`Country` 等の開語彙エンティティ中間変数、低ランク SVD は未見で `0%` だが全次元部位置換は `100%`）を型レベルで分離 |
| `s2_approx_abstraction_contract` | 署名付き IR 成果物 | 追加回路（$\rho = 0$）と自然学習回路（$\rho \ge 0$）を単一・多部位組 `sites = [{layer, token_role, token_pos}]`・ランク $r$・二択 `iia_pair`（`unexplained_residual_rho`）・全語彙 Top-1 `iia_top1`（`unexplained_residual_rho_top1`）・全語彙分布検証（`prob_distribution_verified`, `max_prob_l1_error`）を明確に分けて統一記述（H6 / H6b / H8 / H9 / H10） |
| `s2_composition_contract` | 署名付き IR 成果物 | `parallel_2var`（主角度・交換子ノルム・残差加法則）、`serial_hybrid_natural_to_added`（自然変数→追加回路）、`serial_2hop_bridge`（知識 2-hop ブリッジ）の 3 種合成契約を SHA-256 署名付きで検証（H7 / H8） |

### 9.2 Verifier が自動拒否する過剰主張ルール（6 種の型付き拒否コード）

| 拒否コード | 根拠実験・Lean 4 補題 | Verifier の静的・整合性検査内容 |
| --- | --- | --- |
| `UNSUPPORTED_RAW_LOGIT_S2_UNDER_FINAL_NORM` | H3 / `logit_shift_gauge_preserves_margin` | `final_norm_couples_vocab_logits = true` 下で `raw_logit_vector` による S2 同値性を主張した場合に拒否 |
| `UNVERIFIED_PROBE_ONLY_S2_CLAIM` | H5（線形プローブ `100%` vs 因果 IIA `0%`） | `causal_intervention_verified = true` なしで S2 抽象契約を宣言した場合に拒否 |
| `OVERCLAIMED_EXACT_S2_WITH_NONZERO_RESIDUAL` | H6 / `approx_s2_residual_monotonicity` | `unexplained_residual_rho > 0`、`shift_invariant_prob_distribution` 下での `iia_top1 < 1.0`（例：GPT-2 IOI の二択 `24/24` vs 全語彙 Top-1 `22/24`）、または `max_prob_l1_error > 0` なのに `strict_exact_equivalence = true` を主張した場合に拒否 |
| `OVERCLAIMED_EXACT_DISTRIBUTION_WITHOUT_VERIFICATION` | 分布等価 vs 二択・Top-1 一致の分離 | `shift_invariant_prob_distribution`（および `raw_logit_vector`）契約において、`prob_distribution_verified = true` かつ `max_prob_l1_error <= 1e-6` の検証なしに `strict_exact_equivalence = true` を主張した場合に拒否（`iia_pair = 1.0` かつ `iia_top1 = 1.0` でも分布一致の証拠にならないため `strict_exact_equivalence = false` を強制） |
| `UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY` | H8 1C / `unseen_entity_orthogonal_subspace_zero_patch` | `open_vocab_entity_bridge` で低ランク部分空間による未見エンティティ零ショット転移を主張した場合に拒否 |
| `OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES` | H7 / `oblique_rank1_interventions_noncommute_counterexample` | `commutator_fro_norm > 0` の斜交部分空間に対し `claims_exact_commutativity = true` を主張した場合に拒否 |

- `build_contracts_from_recorded_h5_to_h8()` により、記録済み H5〜H8 観測 JSON から計 10 件の署名付き S2 契約（`s2_approx_abstraction_contract` 4 件・`s2_composition_contract` 6 件）を自動生成し、[`test_common_semantic_ir.py`](../../experiments/model_semantic_ir/test_common_semantic_ir.py) で全 10 件の SHA-256 整合・Verifier 合格・GPT-2 IOI（`24/24` 二択 vs `22/24` Top-1）を含む分布非検証時の `strict_exact_equivalence = false` 回帰を継続検証している。
- **独立 Rust Verifier とクロス言語契約・バンドル照合**: Python 実装とは完全に独立した Pure Rust Verifier（[`common_semantic_ir.rs`](../../experiments/bidirectional_compiler/src/common_semantic_ir.rs) / [`overlay_bundle.rs`](../../experiments/bidirectional_compiler/src/overlay_bundle.rs)）および CLI サブコマンド `nerune-neir verify-s2 <contract.json>`・`nerune-neir verify-overlay <overlay_bundle_dir> [--check-base-weights]` を実装した。Python が生成した署名付き S2 契約および `nerune-circuit-overlay-v1` ディレクトリ一式（マニフェスト自己 SHA-256・全ファイル SHA-256・`.npz` ZIP 内部テンソル構造・`neir_v2_circuit.neir` 検証とベース重みダイジェスト拘束・添付 S2 契約 6 種拒否ルール・任意ストリーミングベース重み SHA-256）を Python ゼロの Rust 単体で一括再検証できる（[`common_semantic_ir_tests.rs`](../../experiments/bidirectional_compiler/tests/common_semantic_ir_tests.rs)・[`overlay_bundle_tests.rs`](../../experiments/bidirectional_compiler/tests/overlay_bundle_tests.rs)・[`test_overlay_bundle.py`](../../experiments/model_semantic_ir/test_overlay_bundle.py)）。
- さらに [`blind_semantic_compiler.py`](../../experiments/model_semantic_ir/blind_semantic_compiler.py)（CLI `build-blind-hybrid`）および [`blind_multihop_compiler.py`](../../experiments/model_semantic_ir/blind_multihop_compiler.py)（CLI `build-blind-h10`）により、無ラベル異長コーパスからの自然変数・反復なし多段ブリッジ自動発見 → 署名付き S2 契約出力 → Read-Only 保存オーバーレイ（`nerune-circuit-overlay-v1`）自動コンパイル → ディスク再読込＆閉ループ因果ステアリング検証・Pure Rust `verify-overlay` 監査までを GPT-2 Small / Qwen2.5-0.5B で一気通貫実行できる（詳細：[H9〜H10・閉ループ統合監査](../audits/semantics-blind-discovery-h9.ja.md)）。
