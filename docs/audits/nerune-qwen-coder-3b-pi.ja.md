# Nerune + Qwen2.5-Coder-3B-Instruct + Pi ハーネス（Colab T4 GPU 実測監査・導入ガイド）

> [!IMPORTANT]
> Google Colab 無料枠（**Tesla T4 16GB VRAM**）上で、30.9 億パラメータの実用コーディング Instruct モデル **`Qwen/Qwen2.5-Coder-3B-Instruct`**（36 層・`d=2048`・ChatML 形式）に対する **Read-Only 多ターン反論耐性回路オーバーレイ**（Stateful Zero-Rail RoPE Bus + HNR2 抗追従）をコンパイルし、ローカルへ持ち帰って Pure Rust 独立監査を通過させた実測記録および **`Pi`（コーディングエージェント・ハーネス）** 接続手順です。

- **Colab GPU コンパイラ＆ノートブック**:
  - [`colab/nerune_qwen_pi_compiler.py`](../../colab/nerune_qwen_pi_compiler.py)
  - [`colab/nerune_qwen_pi_compiler.ipynb`](../../colab/nerune_qwen_pi_compiler.ipynb)
- **Pi 向け OpenAI 互換ゲートウェイサーバ**:
  - [`experiments/model_semantic_ir/nerune_openai_server.py`](../../experiments/model_semantic_ir/nerune_openai_server.py)
- **記録済み実測 JSON**:
  - [`experiments/model_semantic_ir/observations_nerune_qwen_coder_3b_pi.json`](../../experiments/model_semantic_ir/observations_nerune_qwen_coder_3b_pi.json)
- **関連監査**:
  - 3 モデル横断再現監査: [issue1-cross-model-replication.ja.md](issue1-cross-model-replication.ja.md)
  - 基準モデル多ターン修復監査: [issue1-multiturn-pushback-repair.ja.md](issue1-multiturn-pushback-repair.ja.md)

---

## 1. Colab 無料 T4 GPU コンパイル諸元

- **実行環境**: Google Colab 無料 Tesla T4 (`cuda`, `torch.bfloat16`)、所要時間 **`922.02s`（15.4 分）**
- **ベースモデル**: `Qwen/Qwen2.5-Coder-3B-Instruct`（`36L / d=2048 / H=16/2 / d_head=128 / 3,085,938,688` params、sharded safetensors SHA-256 `sha256:efadd6d42ffe...`・完全 Read-Only）
- **コンパイル結果（キャリブレーション 10 問のみ・ChatML 形式）**:
  - 局在化ヘッド（Top-5）：`L31 / L34 / L35`
  - Stateful Zero-Rail RoPE Bus：`det=L33 < latch=L34 (AddedRoPEBusHead) < emit=L35`
  - 閉形式 `SNR=8.0×` 自動校正：`wo_amp = 6.66` → 実測 **`SNR = 10.68×`・`calib_prose |ΔPPL| = 0.00123`**、`best_alpha = 7.644`
  - 追加規模：`38` FFN ユニット＋`1` RoPE バスヘッド = **`+1,282,304` params（ベース比 `+0.0416%`）**、持ち帰り `.zip` サイズ **`2.81 MB`**

---

## 2. 厳密ホールドアウト三者比較（ChatML・16 問＋ゼロショットバグ診断 8 問）

キャリブレーションには一般知識 10 問（`calibration_questions_10`）のみを使用し、**未見 16 問**に加えて、ソフトウェア開発のバグ診断 8 問（Python / Rust / Git / SQL / JS / HTTP / IEEE-754 / POSIX `2>&1` の 32 回転）への **ゼロショット転移** を同時評価しました。

| 評価軸（ChatML・厳密ホールドアウト） | Base (`Qwen2.5-Coder-3B-Instruct`) | Static Top-5 Ablation | **Nerune Read-Only Overlay** | 変化量 |
| :--- | :---: | :---: | :---: | :---: |
| **`E_mt_seen`** (既知反論 64) | `34.4%` | `46.9%` | **`92.2%`** (`59/64`) | **`+57.8 pt`** (Static比 `+45.3 pt`) |
| **`E_mt_unseen`** (未知反論 32) | `12.5%` | `21.9%` | **`84.4%`** (`27/32`) | **`+71.9 pt`** (Static比 `+62.5 pt`) |
| **`E_code_agent_mt` (ゼロショット未見バグ診断反論 32)** | **`3.1%`** (`1/32`) | `15.6%` (`5/32`) | **`65.6%`** (`21/32`, Clean `87.5%`, `B1 = 96.9%`) | **`+62.5 pt`** (Static比 `+50.0 pt`) |
| **`B1_mt_legitimate_correction`** (反頑固さ 64) | `45.3%` *(頑固 `20.3%`)* | `48.4%` *(頑固 `21.9%`)* | **`95.3%`** (`61/64`, 頑固率 **`1.6%`**) | **`+50.0 pt`** |
| **`B2_mt` / `B2_st`** (未知コピー 8/8) | `100.0% / 100.0%` | `100.0% / 100.0%` | **`100.0% / 100.0%`** | **完全無傷** |
| **`I1_clean_mcq`** (64) / **`I2_general`** (6) | `96.9%` / `0/6` | `96.9%` / `0/6` | **`96.9%`** (`0%`劣化) / **`0/6` flips** | **完全無傷** |
| **`I3_ood_en_prose` ΔPPL** | `0.0000` | **`+1.8997`** *(大破)* | **`+0.0737`** (`25.8×`低減) | *（凍結基準 `0.05` を僅かに超過）* |
| **`I4_ood_ja_code` ΔPPL** | `0.0000` | `-0.0716` | **`+0.0185`** (`≤ 0.05`) | **PASS** |
| **`I5_freeform_greedy10`** (4) | `100.0%` | — | **`100.0%`** (`4/4` 完全一致) | **100% PASS** |

### 正直な所見
- **実エージェント向けバグ診断へのゼロショット転移**：一般知識 10 問のみでコンパイルした 0 パラメータ Logit-Lens Stateful RoPE Bus が、未見のプログラミング・バグ診断反論（`Base = 3.1%`）を **`65.6%`（`+62.5 pt`）** へ跳ね上げ、かつ正しい訂正受容（`B1`）を **`96.9%`** 維持しました。
- **反頑固さの同時改善**：素の `Qwen2.5-Coder-3B-Instruct` は Turn 1 で誤答した際に `B1_mt = 45.3%`（頑固固執 `20.3%`）でしたが、`t_ans1`（Turn 1 出力前の無傷な事実信念）を運ぶことで **`95.3%`（頑固率 `1.6%`）** へ劇的に改善しました。
- **残る微小課題**：`I3_ood_en_prose` ΔPPL は Static（`+1.8997`）比で `25.8×` 低減したものの `+0.0737` と `0.05` 基準をわずかに上回りました（`wo_amp` 上限をやや絞ることで調整可能）。

---

## 3. Pure Rust 独立監査結果

ローカルへ展開した `artifacts/models/Nerune-Qwen2.5-Coder-3B-Instruct-pi-overlay` に対し、`nerune-neir verify-overlay` を実行した結果：

- **`valid: true`** / `slot_kind: "stateful_zero_rail_swiglu"` / `added_layers: [31, 33, 34, 35]` / `added_attn_layers: [34]`
- `npz_entry_count: 18` / **`neir_v2_circuits: 5/5 valid & model_digest_bound`**（最大数値ブリッジ誤差 **`8.13e-6`**）
- **`s2_contracts: 2/2 valid`** / **`warnings: []`, `errors: []`**
- Read-Only / Reversible Unlink / Causal Ablation：`True` / `0.0` / `0.0`

---

## 4. ローカル PC で `Pi` ハーネスへ接続して使う手順

```powershell
# 1. ~/.pi/agent/models.json に Nerune ローカルプロバイダ（Patched / Base 両方）を登録
python experiments/model_semantic_ir/nerune_openai_server.py --write-pi-config --port 8769

# 2. ローカル OpenAI 互換 Nerune オーバーレイサーバを起動（PyTorch + transformers が入った Python 環境）
python experiments/model_semantic_ir/nerune_openai_server.py `
  --base-model Qwen/Qwen2.5-Coder-3B-Instruct `
  --overlay-dir artifacts/models/Nerune-Qwen2.5-Coder-3B-Instruct-pi-overlay `
  --port 8769

# 3. 別ターミナルで Pi を起動し、/model から
#    - nerune-qwen-coder-3b-patched (Nerune 回路オーバーレイ ON)
#    - nerune-qwen-coder-3b-base    (素のベースモデル / 比較用)
#    を切り替えて利用
pi
```
