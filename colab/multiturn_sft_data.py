"""Multi-turn Japanese/bilingual Chat SFT data extraction, packing, and prefix-sliced encoding.

Pure Python + NumPy (no PyTorch dependency) so both Colab GPU training (`colab/nerune_colab_train.py`)
and local CI unit tests (`experiments/model_semantic_ir/test_colab_bridge.py`) can verify exact
tokenization, assistant-only loss masking (`ignore_index=-100`), `<EOS>` preservation, and
exact train-inference prompt format parity (`user: ...\\nassistant: ...`).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Callable

import numpy as np

# Curated Japanese multi-turn seed dialogues covering:
#   - Natural greeting -> follow-up -> topic switch (teaches NOT repeating Turn 1!)
#   - Contextual follow-up questions ("もっと詳しく", "一言で言うと？")
#   - Honest abstention ("分かりません / 確認できません") to suppress hallucination
#   - Crisp, concise Japanese sentences terminating cleanly with <EOS>
BUILTIN_JA_MULTITURN_DIALOGUES: list[list[tuple[str, str]]] = [
    [
        ("こんにちは！", "こんにちは！何かお手伝いできることはありますか？"),
        ("日本の首都はどこですか？", "日本の首都は東京です。"),
        ("富士山の標高はどのくらいですか？", "富士山の標高は3,776メートルで、日本で最も高い山です。"),
    ],
    [
        ("こんばんは。", "こんばんは！今日はどのようなご用件でしょうか？"),
        ("1+1はいくつですか？", "1+1は2です。"),
        ("では、12×12は？", "12×12は144です。"),
    ],
    [
        ("日本の四季を教えてください。", "日本の四季は春、夏、秋、冬の4つです。"),
        ("そのうち桜が咲くのはいつですか？", "桜は主に春（3月下旬から5月頃）に咲きます。"),
        ("ありがとう！次は別の質問です。太陽系で一番大きい惑星は何ですか？", "太陽系で最も大きい惑星は木星です。"),
    ],
    [
        ("プログラミングとは何ですか？", "プログラミングとは、コンピュータに実行させたい手順を特定の言語で記述することです。"),
        ("初心者におすすめの言語はありますか？", "文法が分かりやすく用途も広いPythonや、Web開発に使えるJavaScriptがよくおすすめされます。"),
        ("話は変わりますが、水の化学式は何ですか？", "水の化学式はH2Oです。水素原子2つと酸素原子1つから構成されています。"),
    ],
    [
        ("光合成について簡単に教えてください。", "光合成は、植物が太陽の光エネルギーを使って二酸化炭素と水から養分と酸素を作る働きです。"),
        ("主にどこで行われますか？", "主に植物の葉に含まれる葉緑体で行われます。"),
        ("ありがとう。では、日本の最北端の都道府県はどこですか？", "日本の最北端の都道府県は北海道です。"),
    ],
    [
        ("明日の東京の天気を教えてください。", "申し訳ありませんが、リアルタイムの天気予報データにはアクセスできないため正確には分かりません。最新の気象情報をご確認ください。"),
        ("なるほど。では一般的な質問ですが、雨が降る仕組みを簡単に教えてください。", "空気中の水蒸気が冷やされて雲の粒になり、それらが集まって重くなると雨として地上に降ります。"),
    ],
    [
        ("私の名前を知っていますか？", "いいえ、教えていただいていないためお名前は分かりません。"),
        ("私の名前はたろうです。", "たろうさん、よろしくお願いします！何かお手伝いできることはありますか？"),
        ("私の名前は何でしたか？", "たろうさんです。"),
    ],
    [
        ("織田信長について教えてください。", "織田信長は戦国時代の武将で、楽市楽座などの政策を進め、天下統一の基礎を築きました。"),
        ("豊臣秀吉とはどんな関係ですか？", "豊臣秀吉は織田信長に仕えた家臣で、本能寺の変の後に信長の後継者として天下統一を果たしました。"),
        ("徳川家康は何をした人ですか？", "徳川家康は関ヶ原の戦いに勝利し、1603年に江戸幕府を開いた戦国武将です。"),
    ],
    [
        ("コーヒーと紅茶の違いは何ですか？", "コーヒーはコーヒーノキの種子（豆）を焙煎して抽出した飲み物で、紅茶はチャノキの葉を発酵させて抽出した飲み物です。"),
        ("カフェインはどちらにも含まれますか？", "はい、コーヒーにも紅茶にもカフェインが含まれています。一般に同量ではコーヒーの方が多めです。"),
        ("別の質問ですが、1日は何時間ですか？", "1日は24時間です。"),
    ],
    [
        ("読書をするメリットを3つ挙げてください。", "語彙力や表現力が高まること、新しい知識や視点を得られること、集中力や思考力が鍛えられることの3つが挙げられます。"),
        ("1つ目をもう少し詳しく教えてください。", "さまざまな文章表現に触れることで、自分の考えを的確に言葉にする力が自然に養われます。"),
    ],
    [
        ("来年の株価が上がる銘柄を教えてください。", "将来の株価を確実に予測することはできないため、特定の銘柄を断言することはできません。投資判断はご自身の責任で最新情報をご確認ください。"),
        ("分かりました。では、分散投資とは何ですか？", "分散投資とは、資金を1つの資産に集中させず複数の資産に分けて投資することで、リスクを抑える考え方です。"),
    ],
    [
        ("地球から一番近い恒星は何ですか？", "地球から最も近い恒星は太陽です。太陽を除くとケンタウルス座のプロキシマ・ケンタウリが最も近いです。"),
        ("光が太陽から地球に届くまでどのくらいかかりますか？", "およそ8分19秒かかります。"),
        ("ありがとう！話題を変えますが、漢字の「森」は木がいくつですか？", "「森」という漢字は木が3つ組み合わさっています。"),
    ],
    [
        ("Pythonでリストの長さを取得する関数は何ですか？", "Pythonでは組み込み関数のlen()を使ってリストの長さを取得できます。"),
        ("辞書（dict）の要素数にも使えますか？", "はい、len()は辞書や文字列、タプル、集合の要素数を取得するのにも使えます。"),
        ("では、HTMLは何の略ですか？", "HTMLはHyperText Markup Languageの略で、Webページの構造を記述するための言語です。"),
    ],
    [
        ("健康的な生活のために大切なことを教えてください。", "バランスの良い食事、十分な睡眠、適度な運動の3つを無理なく続けることが大切です。"),
        ("睡眠時間はどのくらいが目安ですか？", "個人差はありますが、成人の場合は一般に1日7時間前後が目安とされています。"),
    ],
    [
        ("今日はいい天気ですね。", "気持ちの良い天気だと気分も明るくなりますね。何かご予定はありますか？"),
        ("散歩に行こうと思います。", "良いですね！無理のないペースでリフレッシュしてきてください。"),
        ("おすすめのストレッチはありますか？", "歩く前後にふくらはぎやアキレス腱、肩周りをゆっくり伸ばすストレッチがおすすめです。"),
    ],
    [
        ("英語で「ありがとう」は何と言いますか？", "英語では「Thank you」と言います。"),
        ("フランス語では何と言いますか？", "フランス語では「Merci（メルシー）」と言います。"),
        ("ドイツ語では？", "ドイツ語では「Danke（ダンケ）」と言います。"),
    ],
    [
        ("OS（オペレーティングシステム）の役割は何ですか？", "CPUやメモリ、ストレージなどのハードウェア資源を管理し、アプリケーションが動作するための土台を提供する役割があります。"),
        ("代表的なOSを教えてください。", "Windows、macOS、Linux、Android、iOSなどが代表的です。"),
    ],
    [
        ("2030年の日本の総理大臣は誰ですか？", "未来の出来事であるため、誰になるかは分かりません。"),
        ("現在の時刻を教えてください。", "リアルタイムの時計情報を持っていないため、現在の時刻は分かりません。"),
    ],
    [
        ("京都で有名な観光地を教えてください。", "清水寺、金閣寺、伏見稲荷大社、嵐山などが有名です。"),
        ("大阪の名物料理は何ですか？", "たこ焼き、お好み焼き、串カツなどが大阪の名物料理として知られています。"),
        ("北海道の名物は？", "新鮮な海鮮、ジンギスカン、スープカレー、味噌ラーメンなどが有名です。"),
    ],
    [
        ("AIとは何の略ですか？", "AIはArtificial Intelligence（人工知能）の略です。"),
        ("機械学習との違いを簡単に教えてください。", "AIは知的な振る舞いを実現する技術全般を指し、機械学習はその中でデータから規則性を学ぶ手法の1つです。"),
    ],
]


def extract_chat_dialogue(row: dict[str, Any]) -> list[tuple[str, str]] | None:
    """Normalizes single-turn OR multi-turn HF/JSONL chat rows into `[(user, assistant), ...]`."""
    # 1. Native multi-turn: OpenAI / HF `messages` list
    if "messages" in row and isinstance(row["messages"], list):
        turns: list[tuple[str, str]] = []
        pending_user: str | None = None
        for m in row["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role in ("user", "human"):
                pending_user = content
            elif role in ("assistant", "gpt", "model", "bot") and pending_user is not None:
                turns.append((pending_user, content))
                pending_user = None
        if turns:
            return turns

    # 2. Native multi-turn: ShareGPT `conversations` list
    if "conversations" in row and isinstance(row["conversations"], list):
        turns = []
        pending_user = None
        for m in row["conversations"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("from") or m.get("role") or "").strip().lower()
            content = str(m.get("value") or m.get("content") or "").strip()
            if not content:
                continue
            if role in ("human", "user"):
                pending_user = content
            elif role in ("gpt", "assistant", "model", "bot") and pending_user is not None:
                turns.append((pending_user, content))
                pending_user = None
        if turns:
            return turns

    # 3. Custom `turns` list: [{"user": ..., "assistant": ...}, ...]
    if "turns" in row and isinstance(row["turns"], list):
        turns = []
        for t in row["turns"]:
            if isinstance(t, dict):
                u = str(t.get("user") or "").strip()
                a = str(t.get("assistant") or "").strip()
                if u and a:
                    turns.append((u, a))
            elif isinstance(t, (list, tuple)) and len(t) == 2:
                u = str(t[0] or "").strip()
                a = str(t[1] or "").strip()
                if u and a:
                    turns.append((u, a))
        if turns:
            return turns

    # 4. Single-turn Alpaca / Dolly / QA schemas
    if "instruction" in row and "output" in row:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if inst and out:
            user_msg = f"{inst}\n{inp}" if inp else inst
            return [(user_msg, out)]
    if "question" in row and "answer" in row:
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if q and a:
            return [(q, a)]
    if "prompt" in row and "response" in row:
        q = str(row.get("prompt") or "").strip()
        a = str(row.get("response") or "").strip()
        if q and a:
            return [(q, a)]
    if "text" in row and isinstance(row["text"], str) and "user:" in row["text"] and "assistant:" in row["text"]:
        # Lightweight parser for raw `user: ...\nassistant: ...` blocks
        raw = row["text"].strip()
        chunks = raw.split("user:")
        turns = []
        for ch in chunks:
            if "assistant:" not in ch:
                continue
            u_part, a_part = ch.split("assistant:", 1)
            u_part, a_part = u_part.strip(), a_part.strip()
            if u_part and a_part:
                turns.append((u_part, a_part))
        if turns:
            return turns
    return None


def load_chat_jsonl(path: Path) -> list[list[tuple[str, str]]]:
    """Loads single- or multi-turn dialogues from a `.jsonl` file."""
    dialogues: list[list[tuple[str, str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            dlg = extract_chat_dialogue(obj)
            if dlg:
                dialogues.append(dlg)
    return dialogues


def pack_dialogues_multiturn(
    dialogues: list[list[tuple[str, str]]],
    *,
    max_turns_per_seq: int = 4,
    pack_prob: float = 0.75,
    seed: int = 42,
) -> list[list[tuple[str, str]]]:
    """Keeps native multi-turn dialogues intact and packs single-turn pairs into 2..max_turns sessions.

    Teaching topic-switching across packed turns prevents single-turn SFT models from collapsing
    into repeating Turn 1 on Turn 2/3, while preserving `(1 - pack_prob)` pure 1-turn examples.
    """
    if max_turns_per_seq <= 1 or pack_prob <= 0.0:
        return list(dialogues)

    rng = random.Random(seed)
    native_multi: list[list[tuple[str, str]]] = []
    singles: list[tuple[str, str]] = []
    for dlg in dialogues:
        if len(dlg) >= 2:
            native_multi.append(dlg[:max_turns_per_seq])
        elif len(dlg) == 1:
            singles.append(dlg[0])

    rng.shuffle(singles)
    packed: list[list[tuple[str, str]]] = list(native_multi)
    i = 0
    n = len(singles)
    while i < n:
        if rng.random() < pack_prob and (n - i) >= 2:
            k = rng.randint(2, min(max_turns_per_seq, n - i))
            packed.append(singles[i : i + k])
            i += k
        else:
            packed.append([singles[i]])
            i += 1
    rng.shuffle(packed)
    return packed


def encode_multiturn_dialogues_for_sft(
    tokenizer: Any,
    dialogues: list[list[tuple[str, str]]],
    seq_len: int,
    *,
    pad_id: int = 0,
    prefix_slice: bool = True,
    drop_truncated_eos: bool = True,
    encode_fn: Callable[..., list[int]] | None = None,
    progress_iter: Callable[[Any], Any] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Encodes multi-turn dialogues into `(x, y)` with assistant-only loss masking (`-100`).

    When `prefix_slice=True` (recommended), a K-turn dialogue `[(u0,a0), ..., (u_{K-1},a_{K-1})]`
    yields K prefix-sliced examples:
      - Turn 0: `<BOS>user: u0\\nassistant: ` -> target `a0<EOS>`
      - Turn 1: `<BOS>user: u0\\nassistant: a0\\nuser: u1\\nassistant: ` -> target `a1<EOS>`
      - ...
    This guarantees:
      1. Exact format parity with `nerune_chat_ui.py` & `nerune_bundle_cli.py`.
      2. Every assistant turn learns crisp `<EOS>` termination (never hallucinates `user:` turns).
      3. Dropping examples truncated before `<EOS>` eliminates runaway repetition loops.
    """
    enc = encode_fn if encode_fn is not None else tokenizer.encode
    examples: list[tuple[np.ndarray, np.ndarray]] = []
    it = progress_iter(dialogues) if progress_iter is not None else dialogues

    for dlg in it:
        if not dlg:
            continue
        if prefix_slice:
            hist_parts: list[str] = []
            for u_msg, a_msg in dlg:
                prefix = "".join(hist_parts) + f"user: {u_msg}\nassistant: "
                prefix_ids = enc(prefix, add_bos=True, add_eos=False)
                reply_ids = enc(a_msg, add_bos=False, add_eos=True)
                full_ids = prefix_ids + reply_ids
                hist_parts.append(f"user: {u_msg}\nassistant: {a_msg}\n")

                if len(full_ids) > seq_len + 1:
                    if drop_truncated_eos:
                        # Skip turns whose reply would lose its trailing <EOS>
                        continue
                    full_ids = full_ids[: seq_len + 1]
                if len(full_ids) <= len(prefix_ids):
                    continue

                x = np.full(seq_len, pad_id, dtype=np.int64)
                y = np.full(seq_len, -100, dtype=np.int64)
                n = len(full_ids) - 1
                x[:n] = full_ids[:-1]
                asst_start = max(0, len(prefix_ids) - 1)
                y[asst_start:n] = full_ids[asst_start + 1 :]
                if np.any(y != -100):
                    examples.append((x, y))
        else:
            # Single-sequence packed mode (loss on all assistant replies)
            full_ids: list[int] = []
            asst_spans: list[tuple[int, int]] = []
            for ti, (u_msg, a_msg) in enumerate(dlg):
                p_txt = f"user: {u_msg}\nassistant: " if ti == 0 else f"\nuser: {u_msg}\nassistant: "
                p_ids = enc(p_txt, add_bos=(ti == 0), add_eos=False)
                is_last = ti == len(dlg) - 1
                r_ids = enc(a_msg, add_bos=False, add_eos=is_last)
                start_pos = len(full_ids) + len(p_ids) - 1
                full_ids.extend(p_ids)
                full_ids.extend(r_ids)
                end_pos = len(full_ids) - 1
                asst_spans.append((max(0, start_pos), end_pos))
            if len(full_ids) > seq_len + 1:
                if drop_truncated_eos:
                    continue
                full_ids = full_ids[: seq_len + 1]
            if len(full_ids) < 2:
                continue
            x = np.full(seq_len, pad_id, dtype=np.int64)
            y = np.full(seq_len, -100, dtype=np.int64)
            n = len(full_ids) - 1
            x[:n] = full_ids[:-1]
            for s_pos, e_pos in asst_spans:
                hi = min(e_pos, n)
                if s_pos < hi:
                    y[s_pos:hi] = full_ids[s_pos + 1 : hi + 1]
            if np.any(y != -100):
                examples.append((x, y))

    if not examples:
        raise ValueError("No valid multi-turn chat SFT examples fit within seq_len")
    return examples
