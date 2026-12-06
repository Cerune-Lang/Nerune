# Bidirectional Neural High-Level Synthesis（双方向ニューラル高位合成）

> **Nerune — An experimental bidirectional neural high-level synthesis and formal verification framework based on Model Semantic IR.**

本ドキュメントは、Phase 1〜9b の実証・形式検証を通じて浮かび上がった Nerune の上位研究概念 **Bidirectional Neural High-Level Synthesis（Neural HLS）** の定義、目的、既存研究分野との差異、およびエコシステム上の概念階層を整理する。

---

## 1. 定義

> **Neural High-Level Synthesis（Neural HLS）とは、高位の意味論的仕様とニューラルネットワークの内部構造との間で、資源制約および意味保存契約に基づく合成・逆合成・部分編集・検証を行う計算処理体系である。**

Nerune は単方向の「プログラム → 重み合成」に留まらず、学習済みモデルからの意味抽出・部分再合成・等価性検証までを含む **Bidirectional Neural HLS（双方向ニューラル高位合成）** を志向する。

```mermaid
flowchart TB
    Spec["High-Level Specification\n(Cerune Source / HIR / Algorithmic Spec)"]
    subgraph NEIR["Model Semantic IR / NEIR (.neir)"]
        S2["S2: Algorithmic IR\n(Causal Variables & Algorithms)"]
        S1["S1: Circuit IR\n(Hyperplanes, QK/OV Circuits, Subspaces)"]
        S0["S0: Operational IR\n(Static-Shape Tensor DAG, f64 Order, PRNG)"]
        S2 <--> S1 <--> S0
    end
    NN["Neural Network\n(MLP / Transformer / VAE / GAN / Diffusion)"]
    Ver["Verification & Resource Management\n(Lean 4, E/I/B Contract, Error Bounds, Memory/Lane Budget, Diff/PBT)"]

    Spec -- "Lowering" --> NEIR
    NEIR -- "Abstraction / Explain" --> Spec
    NEIR -- "Synthesis / Partial Re-Synthesis" --> NN
    NN -- "Reverse Synthesis / Extraction" --> NEIR
    Ver -. "Certifies & Audits" .-> NEIR
    Ver -. "Certifies & Audits" .-> NN
```

---

## 2. 既存の研究分野との違い

従来の「HLS for Neural Networks（hls4ml / tinyHLS 等）」は **NN を実行する専用ハードウェア（FPGA/ASIC 回路）を合成する** 技術である。これに対し Nerune の **Neural HLS は、ハードウェアではなくニューラルネットワーク自体（重み・トポロジ・部分空間）を合成・逆合成・部分編集・検証する** 点で本質的に異なる。

| 研究分野 | 主な目的 | Nerune（Bidirectional Neural HLS）との関係 |
| --- | --- | --- |
| 従来の HLS | 高位プログラム（C/C++ 等）からハードウェア回路（RTL）を合成 | 合成・資源割当て・等価性検証という設計思想の源流 |
| ML Compiler（XLA / TVM 等） | NN を CPU/GPU 向けの効率的な実行コードへ最適化変換 | 実行最適化が主目的。重み・アルゴリズムの意味的編集は対象外 |
| hls4ml / tinyHLS | NN を実行する専用ハードウェア回路を合成 | **対象が異なる**（NN 実行回路の合成 vs **NN 自体の合成**） |
| Tracr (Lindner et al. 2023) | RASP プログラムを Transformer の重みへ単方向コンパイル | 最も近い先行研究の 1 つ。Nerune は双方向・部分編集・形式検証まで統合 |
| Neural Decompiling of Tracr Transformers (2024) | 合成済み Transformer 重みからプログラムを逆コンパイル | 逆合成方向で近接。Nerune は学習済みモデルでの DAS 検証・反例（CE12）まで扱う |
| Tracr-Injection (2025) | 既存 Transformer へ合成回路を注入 | 部分合成方向で近接。Nerune は事前凍結 $(E,I,B)$ 契約と T8 マージン認証を付与 |
| Mechanistic Interpretability / Causal Abstraction | 学習済み NN の内部機構・因果構造を解析 | Nerune の S1/S2 逆合成・IIA 検証の理論基盤（Elhage, Olsson, Geiger） |
| Model Editing（ROME 等） | 学習済みモデルの事実・挙動を局所書き換え | Nerune は編集の可否をアーキテクチャ結合反例（CE4/CE5/CE10/CE11）含め形式化 |
| **Nerune / Bidirectional Neural HLS** | **意味論（S0–S2）に基づく NN 自体の合成・逆合成・部分編集・形式検証の統合** | 個別手法の誇張ではなく、**双方向・意味論・資源制約・部分合成・形式検証の統一枠組み** に独自性を置く |

> [!NOTE]
> `Neural HLS` / `Bidirectional Neural High-Level Synthesis` という名称の先行使用や全領域の網羅的文献調査は現時点で完了していない。個別の先行研究（Tracr 系・Causal Abstraction 等）は [REFERENCES.md](../../REFERENCES.md) に明記し、過度な新規性主張を避ける。

---

## 3. 概念階層とエコシステム責務分離

既存の名称・プロジェクト責務はそのまま維持し、抽象度によって 4 層で役割分担する。

| 層 | 名称 | 役割 |
| --- | --- | --- |
| 研究分野・処理体系 | **Bidirectional Neural HLS** | 高位仕様 ⇄ NN の合成・逆合成・部分編集・検証を統括する概念 |
| 理論基盤 | **Model Semantic IR** | S0（実行）・S1（幾何/回路）・S2（因果/アルゴリズム）の 3 層意味論理論 |
| 実装・検証処理系 | **Nerune** | Cerune 向け ML ライブラリ・双方向コンパイラ・Lean 4 形式検証基盤 |
| 具体 IR 形式 | **NEIR (`.neir`)** | 独立検証・実行・差分・説明（`explain`）可能なシリアライズ中間表現 |

エコシステム上、汎用言語・実行系は **Cerune**、ML 非依存の決定的 `f64` 数値計算は **Quantelia**、ML・NEIR・Neural HLS 検証は **Nerune** という責務分離を堅持する（[アーキテクチャ設計](architecture-and-roadmap.ja.md)）。

---

## 4. 中心的な研究課題

Neural HLS が目指す中核の問いは次の 1 文に集約される：

> **「プログラミング（明示的アルゴリズムの合成）と、機械学習（データからの勾配学習）という全く異なる 2 つの経路から得られたニューラルネットワークを、共通の高位意味論へ逆合成し、入出力・因果介入・資源制約の意味的等価性検証（Semantic Equivalence Checking）を行えるか？」**

```mermaid
flowchart LR
    P["人間のプログラム\n(明示的アルゴリズム)"] -- "Neural HLS 合成" --> MA["合成 Transformer\n(Model A)"]
    D["学習データ\n(暗黙的アルゴリズム)"] -- "勾配学習" --> MB["学習 Transformer\n(Model B)"]
    MA -- "逆合成 (S1/S2)" --> IRA["Semantic IR A\n(associative_recall)"]
    MB -- "逆合成 (DAS / S2)" --> IRB["Semantic IR B\n(associative_recall)"]
    IRA --> EQ["Semantic Equivalence Checking\n(入出力等価・因果介入 IIA・資源制約)"]
    IRB --> EQ
```

関連文書：
- [Neural HLS 形式モデル（数学的定義）](neural-hls-formal-model.ja.md)
- [Neural HLS ロードマップ（既存成果 Phase 1–9b と提案 Phase 10a–10h）](../archive/neural-hls-roadmap.ja.md)
- [NEIR 正式意味論仕様書](neir-formal-semantics.ja.md)
- [Semantics 階層・双方向分類・再現境界の体系整理](semantics-and-bidirectionality-taxonomy.ja.md)
