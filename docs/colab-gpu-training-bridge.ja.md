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
# 1. SHA-256・予約デッドレーン (idx = d_ff - 1)・KV-Cache パリティ (<= 1e-12)・f32 誤差を検証
python experiments/model_semantic_ir/nerune_bundle_cli.py inspect path/to/stage2_chat_final.zip

# 2. 未見エンティティ CE12 ショートカット監査（大阪モデル的暗記崩壊を検出）
python experiments/model_semantic_ir/nerune_bundle_cli.py audit path/to/stage2_chat_final.zip

# 3. 全レイヤー・全ヘッドの役割自動スキャン（前トークン・誘導コピー・BOS シンク）
python experiments/model_semantic_ir/nerune_bundle_cli.py scan-heads path/to/stage2_chat_final.zip

# 4. 予約デッド FFN レーンへの単一スキル／多トークンフレーズ動的リンク・一覧・解放（Theorem T68 球面衝突検査＋制御漏れ 0.0）
python experiments/model_semantic_ir/nerune_bundle_cli.py link-skill path/to/stage2_chat_final.zip \
  --symbol skill::passphrase --trigger-prompt $'user: 合言葉は？\nassistant: ' --target-text "ネルネ" \
  --out-bundle runs/linked_bundle
python experiments/model_semantic_ir/nerune_bundle_cli.py link-phrase path/to/stage2_chat_final.zip \
  --symbol fact::nobunaga --trigger-prompt $'user: 織田信長について教えてください。\nassistant: ' \
  --reply-text "織田信長は戦国時代の武将で、天下統一の基礎を築きました。" \
  --out-bundle runs/phrase_linked_bundle
python experiments/model_semantic_ir/nerune_bundle_cli.py list-skills runs/phrase_linked_bundle
python experiments/model_semantic_ir/nerune_bundle_cli.py unlink-phrase runs/phrase_linked_bundle \
  --symbol fact::nobunaga --out-bundle runs/restored_bundle

# 5. ローカル高速対話チャット（45M/125M 向け --fast-f32 + 逐次ストリーミング出力）
python experiments/model_semantic_ir/nerune_bundle_cli.py chat path/to/stage2_chat_final.zip \
  --fast-f32 --stream --strategy top_p --top-p 0.9 --temperature 0.7
```

---

## 4. 検証済み保証と明示的な未検証範囲

### ローカル CI で検証済みの事項
- **高速インクリメンタル BPE 学習・エンコードのビット完全一致**: [`colab/fast_bpe.py`](../colab/fast_bpe.py) の `train_bpe_fast`（転置インデックス＋遅延最大ヒープ）および `encode_bpe_fast`（双方向連結リスト＋整数パック最小ヒープによる厳密 $O(N \log N)$ エンコーダ）は、参照実装 `NeruneTokenizer.train_bpe` / `NeruneTokenizer.encode` と**全マージ規則・全トークン ID・`content_digest_sha256` がビット完全一致**することを `test_colab_bridge.py` で自動検証している。これにより 40,000 記事 × 4,096 BPE マージ時の $O(N^2)$ CPU トークン化ボトルネック（10 時間超）を数分規模へ短縮する。
- **GPU スループット最適化（数学的同値性を保持）**: [`colab/nerune_torch_model.py`](../colab/nerune_torch_model.py) の Attention 射影を `torch.einsum` から融合 QKV/出力 GEMM へ置換し、[`colab/nerune_colab_train.py`](../colab/nerune_colab_train.py) では CUDA 上での TF32・fused `AdamW`・`--compile`（任意）および 22GB 以上 VRAM（L4/A100）での `--grad-checkpoint` 自動無効化に対応する。
- **決定論的チェックポイント再開**: `checkpoint_latest.pt` にモデル・Optimizer に加え **AMP `GradScaler` および Python / NumPy / PyTorch / CUDA の全乱数状態**を保存・復元する。
- **予約デッド FFN レーンの無傷保持**: 学習ループの毎ステップで `zero_dead_lane_grads()` と `enforce_dead_lanes()` を呼ぶため、最終層末尾レーンは `0.0` のまま保持される。
- **バンドル整合性と `float32 -> float64` 昇格**: `model_weights.npz`（`float64` / `float32` 双方）の SHA-256 検証、改ざん時の即座の拒否（Fail-Closed）、およびローカル `float64` KV-Cache パリティ（`<= 1e-12`）を自動テスト済み。

### 実 GPU 検証実績と残る未検証範囲
- **NVIDIA L4 実測済み（88.7M「織田信長モデル」/ `Nerune-89M-JA-v0.1.0`）**: `L=12, d=768, H=12, d_ff=3072, V=4356`（約 88.7M パラメータ）で Stage 1（Wikipedia）→ Stage 2（Dolly-15k-ja、`40,924 tok/s`、最良 `val_ppl=10.98`）を完走し、予約デッドレーン `3071` のビット完全 `0.0` 無傷生還・144 ヘッドスキャン・ローカル純粋 NumPy `46〜56 tok/s`・5 フレーズ同時多トークン Neural Linker（`0.0e+00` 非干渉）を実証済み。詳細は [88.7M「織田信長モデル」解剖・多トークン Neural Linker 実証レポート](nobunaga-89m-model-forensics-and-linking.ja.md) を参照。
- **NVIDIA Tesla T4 (16GB) 実測済み（マルチターン対話強化モデル / `Nerune-89M-JA-Multi-Turn-v0.1.0`）**: `Nerune-89M-JA-v0.1.0.zip` からの `--init-from-bundle` Stage 2.5 マルチターン SFT（`dolly-15k-ja` + `japanese_alpaca_data` + 内蔵マルチターン会話、`max_turns_per_seq=4`、`1800 steps / 29.5M tok`、`3,140 tok/s`）を T4 単機で完走。`val_ppl = 8.65`（best `8.43` at step 1200）・`val_token_acc = 54.3%`・一般日本語長文 PPL **`21.29 → 18.61`**、予約デッドレーン `L11[3071]` 完全 `0.0` 無傷、`f64` KV-Cache パリティ **`1.69e-14`**、NABI 空きレジスタ **582/768 次元**（最大/最小エネルギー比 `116.8×`）を確認済み。
- **公開モデルバンドル（追試用ダウンロード）**: 上記の `Nerune-89M-JA-v0.1.0.zip`・`Nerune-89M-JA-Multi-Turn-v0.1.0.zip`・`Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip` および `SHA256SUMS.txt` は GitHub Releases（[`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0)）から一括取得（`gh release download models-v0.1.0 --repo Cerune-Lang/Nerune --dir artifacts/models`）できます。
- **未実測範囲**: Colab **A100 (40GB)** 上での実測スループット・ピーク VRAM、ならびに 1 億トークン超のさらなる大規模事前学習時の CE12 誘導コピー読み出し精度は引き続き実機検証待ちである。
