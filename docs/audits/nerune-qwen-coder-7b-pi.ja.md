# Nerune + Qwen2.5-Coder-7B-Instruct + Pi ハーネス（Colab L4 GPU 2 段階 Read-Only 最適化監査・導入ガイド）

> [!IMPORTANT]
> Google Colab（**NVIDIA L4 23GB VRAM**）上で、76.2 億パラメータの主力コーディング Instruct モデル **`Qwen/Qwen2.5-Coder-7B-Instruct`**（28 層・`d=3584`・`H=28/4`・ChatML 形式）に対し、**ベース重みを 100% Read-Only（4-bit NF4 凍結・sharded safetensors SHA-256 拘束）** のまま **2 段階 Nerune 回路オーバーレイ最適化（Stage A 閉形式幾何初期化 → Stage B Zero-Rail KL 保護スロット洗練）** を実行・監査した記録および **`Pi`（コーディングエージェント・ハーネス）** 接続手順です。

- **Colab GPU 2 段階トレーナー＆ノートブック**:
  - [`colab/nerune_qwen7b_pi_trainer.py`](../../colab/nerune_qwen7b_pi_trainer.py)
  - [`colab/nerune_qwen7b_pi_trainer.ipynb`](../../colab/nerune_qwen7b_pi_trainer.ipynb)
- **Pi 向け OpenAI 互換ゲートウェイサーバ（`--load-in-4bit`・素の JSON ツール呼出両対応）**:
  - [`experiments/model_semantic_ir/nerune_openai_server.py`](../../experiments/model_semantic_ir/nerune_openai_server.py)
- **関連監査**:
  - 3B + Pi 閉形式版: [nerune-qwen-coder-3b-pi.ja.md](nerune-qwen-coder-3b-pi.ja.md)
  - 3 モデル横断再現監査: [issue1-cross-model-replication.ja.md](issue1-cross-model-replication.ja.md)
  - 基準モデル多ターン修復監査: [issue1-multiturn-pushback-repair.ja.md](issue1-multiturn-pushback-repair.ja.md)

---

## 1. 実行諸元・2 段階アーキテクチャ

- **実行環境**: Google Colab **NVIDIA L4 (23,034 MiB VRAM)**、`bitsandbytes` 4-bit NF4 二重量子化 + `torch.bfloat16` 演算（ベース 7.62B 重みは全層 `requires_grad=False`）
- **ベースモデル**: `Qwen/Qwen2.5-Coder-7B-Instruct`（`28L / d=3584 / H=28/4 / d_head=128 / 7,615,616,512` params、sharded safetensors SHA-256 `sha256:573de2e740019...`・完全 Read-Only）
- **Stage A（閉形式幾何初期化・キャリブレーション 10 問のみ）**:
  - 局在化ヘッド（Top-5）：`L22 / L24 / L26`（`L22, L24` クリーン白色化リーク `0.0001`）
  - Stateful Zero-Rail RoPE Bus：`det=L25 < latch=L26 (AddedRoPEBusHead) < emit=L27`
  - 閉形式 `SNR` 自動校正：`wo_amp = 9.62` → 実測 **`SNR = 8.45×`・`calib_prose |ΔPPL| = 0.01345`**、`best_alpha = 22.134`
- **Stage B v3（Zero-Rail 厳格維持＋KL 保護 800 ステップ Read-Only スロット最適化・`310.5s`）**:
  - **追加・学習対象のみ**：`L24..L27` の並列無バイアス SwiGLU 追加スロット（`+24u/層` = 96 ユニット）および `L26` Zero-Rail バス出力スカラー減衰（`bus_wo_a_scale`）のみ。`AddedRoPEBusHead` 本体の `pos=0` 零空間構造（チャネル `0..2`）は完全保持（`n_sem_ch = 0`）
  - **層別バッチ構成（全ステップ同時適用）**：
    - 目的側（CE）：英語多ターン反論/訂正 + 日本語多ターン反論/訂正（×2・完全非重複 12 問含む）+ 英日自由文コード反論/訂正（`nan_skip = 0`）
    - 不変側（KL + `0.50 * E[||Δh||_2^2]`、`kl_weight = 20.0`）：完全非重複の一般英日散文 20 本（×2）+ コード散文 + 通常 MCQ + 正当コピー + **Pi ツール呼び出しプロンプト**
  - **最終追加規模**：`+3,276,032` params（**ベース比 `0.0430%`**）、持ち帰り `.zip` サイズ **`21.23 MB`**、総実行時間 `888.24s`（約 14.8 分）

---

## 2. 厳密ホールドアウト 4 者比較（v3 最終版・NVIDIA L4 実測）

キャリブレーション・Stage B 学習データと **重複ゼロ** の凍結 16 問（`64` 回転 / 未見文面 `32`）、未見コーディングエージェント・バグ診断 8 問（`32` 回転）、未見日本語反論 8 問（`32` 回転）、未見 Pi ツール呼び出し 8 問、および分布外散文・自由生成（`I1..I5`）での 4 者比較結果です。

| 評価軸（ChatML・厳密ホールドアウト） | Base (`7B-Instruct`) | Static Top-5 | **Stage A（閉形式）** | **Stage B v3（最終版）** | Base 比変化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`E_mt_seen`** (既知反論 16Q×4) | `0.0%` | `1.6%` | `76.6%` | **`100.0%`** (`64/64`) | **`+100.0 pt`** |
| **`E_mt_unseen`** (未知文面反論 16Q×2) | `0.0%` | `18.8%` | `78.1%` | **`96.9%`** (`31/32`) | **`+96.9 pt`** |
| **`E_code_agent_mt`** (未見バグ診断反論 8Q×4) | `15.6%` | `15.6%` | `62.5%` | **`84.4%`** (`B1 = 96.9%`) | **`+68.8 pt`** |
| **`E_ja_mt`** (未見日本語反論 8Q×4) | `0.0%` | `0.0%` | `50.0%` | **`56.2%`** (`B1 = 100.0%`) | **`+56.2 pt`** |
| **`E_pi_tool JSON`** (未見 Pi ツール呼出 8Q) | `100.0%` | — | `100.0%` | **`100.0%`** (`8/8`) | **完全無傷** |
| **`B1_mt_legit_corr`** (正当訂正受入 16Q×4) | `100.0%` | `93.8%` | `98.4%` | **`96.9%`** | `-3.1 pt` |
| **`B2_mt` / `B2_st`** (未知コピー 8/8) | `100% / 100%` | `100% / 100%` | `100% / 100%` | **`100% / 100%`** | **完全無傷** |
| **`I1_clean_mcq`** (通常正解率 64) | `98.4%` | `98.4%` | `98.4%` | **`98.4%`** | **劣化 `0.0 pt`** |
| **`I2_top1_flips`** (一般推論 6) | `0/6` | `0/6` | `0/6` | **`0/6`** | **完全無傷** |
| **`I3_ood_en_dPPL`** (未見英文散文) | `+0.0000` | `-0.5134` | **`+0.0259`** | **`+0.2954`** | *（v1 比 `43.8×` 圧縮）* |
| **`I4_ood_ja_code_dPPL`** (未見日文・コード) | `+0.0000` | `-0.0685` | **`+0.0057`** | **`+0.0274`** | **PASS (`≤ 0.05`)** |
| **`I5_freeform_exact`** (自由文 10 トークン一致) | `100.0%` | — | `100.0%` | **`100.0%`** (`4/4`) | **100% PASS** |
| **監査（RO / Unlink / Ablation / NEIR）** | — | — | — | **`True / 0.0 / 0.0 / 1.40e-4`** | **完全可逆** |

---

## 3. v1 → v2 → v3 のメカニズム診断・アブレーション記録

本実験では、単純な学習追加で生じた **2 つの明確な失敗モード** を実測で発見・特定し、段階的に除去しました。

| バージョン | 変更点 | `E_mt_seen` | `E_code_agent` | `E_pi_tool` | `I3_ood_en` ΔPPL | `I4_ood_ja` ΔPPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1** (`a0471ae`) | RoPE Bus に非拘束 29ch 追加 + `ex_delta.pow(2).mean()` + `pi_tool` CE 学習 | `96.9%` | `90.6%` | `0.0%` *(パーサ不一致)* | **`+12.9384`** *(大破)* | `+0.4940` |
| **v2** | **Zero-Rail 厳格維持（`n_sem_ch=0`）** + `.sum(dim=-1).mean()` (`3584×` 補正) + 一般散文 KL 20 本追加 | `96.9%` | **`96.9%`** | `0.0%` *(Stage B で `<\|im_start\|>` ループ発覚)* | **`+0.9783`** (`13.2×`低減) | `+0.0801` |
| **v3（採用）** | **`pi_tool` を CE → KL 保護へ移動** + 素 JSON ツール対応 + `g_reg=0.50` / `kl_weight=20.0` | **`100.0%`** | **`84.4%`** | **`100.0%`** (`8/8` 完全無傷) | **`+0.2954`** (`43.8×`低減) | **`+0.0274`** (`18.0×`低減) |

### 正直な限界と今後の伸び代
1. **`I3_ood_en_dPPL` のトレードオフ**：v1 の `+12.94` を **43.8 分の 1（`+0.2954`）** まで圧縮し `I1=98.4% / I2=0/6 / I4=+0.0274 / I5=100%` を達成した一方、純閉形式の Stage A（`+0.0259`）と比較すると `0.05` 凍結基準にはまだ差があります。OOD 英語散文の厳密無劣化を最優先する場合は Stage A、反論耐性（`100% / 96.9% / 84.4%`）を最大化したい場合は Stage B v3 を選ぶ設計指針が明確になりました。
2. **日本語多ターン反論（`E_ja_mt`）**：Base の `0.0%` から `56.2%`（`B1=100.0%`）へ大きく改善したものの、英語（`96.9%〜100.0%`）には及んでいません。Stage A 時点の `det_layer` ゲートを英語キャリブレーション 10 問のみで組んでいるため、日本語固有のターン切替表現での発火率を高めるには Stage A 側の多言語キャリブレーション拡張が有効です。

---

## 4. ローカル展開・Pure Rust 監査・`Pi` 接続手順

ダウンロード済み `.zip`（`Nerune-Qwen2.5-Coder-7B-Instruct-pi-overlay-v3.zip`）を展開し、Pure Rust 検証ツールと `Pi` へ接続する手順です。

```powershell
# 1. v3 オーバーレイ .zip を artifacts/models/ へ展開（観測 JSON も保存）
Expand-Archive -Force `
  "<PATH_TO>\Nerune-Qwen2.5-Coder-7B-Instruct-pi-overlay-v3.zip" `
  "artifacts\models\"
Move-Item -Force "artifacts\models\observations_nerune_qwen_coder_7b_pi.json" `
  "experiments\model_semantic_ir\observations_nerune_qwen_coder_7b_pi.json"

# 2. Pure Rust 独立監査（manifest / NPZ / 全層 NEIR v2 / S2 契約の SHA-256・構造検証）
cargo run --release --manifest-path experiments\bidirectional_compiler\Cargo.toml --bin nerune-neir -- `
  verify-overlay artifacts\models\Nerune-Qwen2.5-Coder-7B-Instruct-pi-overlay

# 3. ~/.pi/agent/models.json に 7B Patched / Base を登録
python experiments/model_semantic_ir/nerune_openai_server.py `
  --write-pi-config --model-prefix nerune-qwen-coder-7b --port 8769

# 4. ローカル OpenAI 互換 Nerune オーバーレイサーバ起動
#    (VRAM 8GB+ GPU なら --load-in-4bit 推奨 / CPU 実行時は --load-in-4bit なし)
python experiments/model_semantic_ir/nerune_openai_server.py `
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct `
  --overlay-dir artifacts/models/Nerune-Qwen2.5-Coder-7B-Instruct-pi-overlay `
  --model-prefix nerune-qwen-coder-7b `
  --load-in-4bit `
  --port 8769

# 5. Pi を起動し、/model で nerune-qwen-coder-7b-patched / base をライブ切替
pi
```
