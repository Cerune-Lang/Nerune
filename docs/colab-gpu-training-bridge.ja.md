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

| プリセット | 層数 $L$ | 隠れ次元 $d$ | ヘッド数 $H$ | FFN $d_{\text{ff}}$ | 文脈長 $T$ | パラメータ数目安 | 用途・推奨 GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tiny` | 4 | 192 | 4 | 384 | 128 | 約 **1.3M** | 動作確認・高エントロピー連想学習テスト（T4 で数分） |
| `small` | 6 | 384 | 6 | 1536 | 256 | 約 **11M** | 軽量 Tiny LM（T4 で 15〜30 分） |
| `base` | 8 | 512 | 8 | 2048 | 512 | 約 **26M** | 標準 Nerune LM（T4 / L4） |
| **`colab_t4_max`** | **10** | **576** | **9** | **2304** | **512** | **約 45M** | **Colab T4 (16GB) 限界クラス**（`--grad-checkpoint` + `fp16` AMP + 勾配蓄積） |
| **`colab_a100_max`** | **12** | **768** | **12** | **3072** | **512** | **約 125M** | **GPT-2 Small 級・Colab L4 (24GB) / A100 (40GB) 限界クラス**（`bf16` AMP） |

---

## 3. 自然な日本語会話のための 2 段階学習レシピ（Colab → ローカル Nerune）

### Step 1: Google Colab で 2 段階学習して `.zip` をダウンロード
1. [`colab/nerune_colab_train.ipynb`](../colab/nerune_colab_train.ipynb) を Google Colab で開き、ランタイムを **GPU（T4 / L4 / A100）** に設定する。
2. Cell 1 を実行すると GPU VRAM を自動判定し、T4 なら `colab_t4_max`（45M / BPE 2048）、L4・A100 なら `colab_a100_max`（125M / BPE 4096）が自動選択される。長時間学習時は `USE_DRIVE = True` で Google Drive へチェックポイントを自動保存できる。
3. **Cell 4（Stage 1: 基盤言語事前学習）**: 日本語 Wikipedia（`wikimedia/wikipedia`, `20231101.ja`）で流暢な日本語表現を獲得。`!python -u` + `tqdm` により、**進捗バー・loss・tok/s・VRAM・残り時間 ETA** がリアルタイム表示される。途中で切れても `--resume-from <checkpoint_latest.pt>` で再開可能。
4. **Cell 5（Stage 2: 日本語会話 SFT）**: `--init-from-bundle` で Stage 1 の重み＋Tokenizer を引き継ぎ、`kunishou/databricks-dolly-15k-ja` を `user: ... / assistant: ...` 形式＆**アシスタント発話のみ損失計算（`ignore_index=-100`）** で微調整する。
5. **Cell 6〜7**: 学習曲線（`training_curve.png`）の表示・`nerune_bundle_cli.py inspect`・日本語会話テストを確認し、`stage2_chat_final.zip`（`--export-dtype float32` により 45M で約 180MB、125M で約 500MB）をダウンロードする。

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
