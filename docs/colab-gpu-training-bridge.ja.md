# Google Colab（PyTorch GPU）大規模学習 → ローカル Nerune モデル確立ブリッジ

> [!NOTE]
> Phase 11a〜11h で確立した契約（`nerune-tok-v1` + `nerune-tiny-chat-bundle-v1` + 予約デッド FFN レーン + 永続 KV-Cache + CE12 因果監査）をそのまま活かし、**学習だけを Google Colab の GPU（T4 / L4 / A100）で高速実行し、完成モデルをローカル Nerune へ持ち帰って対話・監査・編集できる公式ブリッジ**である。

---

## 1. アーキテクチャと数学的互換性

| 構成要素 | ファイル | 役割 |
| --- | --- | --- |
| **PyTorch 互換モデル & エクスポータ** | [`colab/nerune_torch_model.py`](../colab/nerune_torch_model.py) | `phase8b_multilayer_causal_lm.py` と数学的に同一の Pre-Norm + 無引数 LayerNorm + Causal Attention + ReLU FFN（最終 LN なし・CE10 回避）。最終層 FFN 末尾レーン `d_ff - 1` を学習中ずっと `0.0` に凍結し、`float64` `model_weights.npz` + `tokenizer.ntok.json` + `manifest.json`（SHA-256 拘束）へ出力 |
| **Colab GPU 学習スクリプト** | [`colab/nerune_colab_train.py`](../colab/nerune_colab_train.py) | HuggingFace Datasets / ローカルテキスト・JSONL / 高エントロピー内蔵デモ（大阪モデル的 CE12 過学習を回避する完全分離エンティティ）に対応。Byte（`V=260`）または決定論的 BPE（`nerune-tok-v1`）、CUDA AMP (`bf16`/`fp16`)、Cosine LR、`.zip` 自動梱包 |
| **Colab ノートブック** | [`colab/nerune_colab_train.ipynb`](../colab/nerune_colab_train.ipynb) | Google Colab へアップロードして上から実行するだけで GPU 学習 → 自己監査 → `.zip` ダウンロードまで完了 |
| **ローカル監査・対話 CLI** | [`experiments/model_semantic_ir/nerune_bundle_cli.py`](../experiments/model_semantic_ir/nerune_bundle_cli.py) | **純粋 NumPy（ローカル PyTorch 不要）**。`.zip` またはディレクトリを直接読み込み、`inspect`（SHA-256・予約デッドレーン・KV-Cache `<= 1e-12`）・`audit`（未見エンティティ CE12 検査）・`chat`（対話／単発生成）を実行 |

---

## 2. モデル規模プリセット（Colab GPU 目安）

| プリセット | 層数 $L$ | 隠れ次元 $d$ | ヘッド数 $H$ | FFN $d_{\text{ff}}$ | 文脈長 $T$ | パラメータ数（Byte `V=260` 時） | 用途目安 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tiny` | 4 | 192 | 4 | 384 | 128 | 約 **1.3M** | 動作確認・高エントロピー連想学習テスト（T4 で数分） |
| `small` | 6 | 384 | 6 | 1536 | 256 | 約 **11M** | 日本語／英語の実テキスト Tiny LM（T4 で 15〜30 分） |
| `base` | 8 | 512 | 8 | 2048 | 512 | 約 **26M** | 本格的な Nerune モデル構築（L4 / A100 推奨） |

---

## 3. 使い方（Google Colab → ローカル Nerune）

### Step 1: Google Colab で学習して `.zip` をダウンロード
1. [`colab/nerune_colab_train.ipynb`](../colab/nerune_colab_train.ipynb) を Google Colab で開き、ランタイムを **GPU（T4 / L4 / A100）** に設定する。
2. Cell 3 で `PRESET`, `TOKENIZER` (`"byte"` / `"bpe"`), `DATASET_MODE` (`"builtin_demo"` / `"hf"` / `"text_file"`), `STEPS` を設定する。
   - HuggingFace 例（英語物語）: `DATASET_MODE="hf"`, `HF_DATASET="roneneldan/TinyStories"`, `HF_TEXT_FIELD="text"`
   - HuggingFace 例（日本語 Wikipedia）: `DATASET_MODE="hf"`, `HF_DATASET="wikimedia/wikipedia"`, `HF_CONFIG="20231101.ja"`, `HF_TEXT_FIELD="text"`
3. Cell 4〜6 を実行すると、学習・整合性検証後に `nerune_bundle_out.zip` がローカル PC へダウンロードされる。

### Step 2: ローカル PC（純粋 NumPy）で検証・監査・対話

```sh
# 1. SHA-256・予約デッドレーン (idx = d_ff - 1)・KV-Cache パリティ (<= 1e-12) を検証
python experiments/model_semantic_ir/nerune_bundle_cli.py inspect path/to/nerune_bundle_out.zip

# 2. 未見エンティティ CE12 ショートカット監査（大阪モデル的暗記崩壊を検出）
python experiments/model_semantic_ir/nerune_bundle_cli.py audit path/to/nerune_bundle_out.zip

# 3. ローカル対話チャット（TinyChatSession）
python experiments/model_semantic_ir/nerune_bundle_cli.py chat path/to/nerune_bundle_out.zip

# 4. 単発プロンプト生成（Top-p サンプリング例）
python experiments/model_semantic_ir/nerune_bundle_cli.py chat path/to/nerune_bundle_out.zip \
  --prompt "メモ: オ光=オ風。オ光は？\n答:" --strategy top_p --top-p 0.9 --temperature 0.7
```

---

## 4. 検証済み保証と注意点

- **PyTorch ⇄ NumPy 厳密パリティ**: `nerune_torch_model.py` は `float64` モードで `MultiLayerCausalTransformerLM.forward` と `<= 1e-11` で一致する（`test_colab_bridge.py` に自動検証テストを収録）。
- **予約デッド FFN レーンの無傷保持**: 学習ループの毎ステップで `zero_dead_lane_grads()` と `enforce_dead_lanes()` を呼ぶため、数千万トークンの GPU 学習後も最終層末尾レーンは `0.0` のまま保持され、持ち帰り後にそのまま Nerune のデッドレーン編集実験へ投入できる。
- **改ざん検出（Fail-Closed）**: `model_weights.npz` や `tokenizer.ntok.json` が 1 バイトでも破損・改ざんされている場合、`load_tiny_chat_bundle` / `nerune_bundle_cli.py` は即座に `ValueError` で拒否する。
