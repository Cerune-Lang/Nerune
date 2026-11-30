/-!
# NeruneVerify.TokenizerSemantics

Formal machine-checked proofs for Phase 11b (Tokenizer Semantics & Verification):
  - **T50 (`byte_tokenizer_roundtrip_exact`)**: Exact reversibility `decodeByteIds (encodeByteIds bs) = some bs`
    and strict ID range safety (`4 ≤ tid < 260`, disjoint from special tokens `0..3`) for all
    valid byte lists `bs` (`∀ b ∈ bs, b < 256`).
  - **T51 (`bpe_merge_step_preserves_decode_and_terminates`)**: Any BPE merge pass `(l, r) ↦ m`
    satisfying `expand m = expand l ++ expand r` strictly preserves decoded bytes
    (`expandSeq (applyMerge l r m seq) = expandSeq seq`) and never increases sequence length
    (`(applyMerge l r m seq).length ≤ seq.length`), with strict length decrease on any match.
  - **T52 (`bpe_multi_pass_decode_exact`)**: Multi-pass BPE encoding over any finite list of valid
    merge rules preserves the exact original byte sequence (`expandSeq (applyPasses rules (encodeByteIds bs)) = bs`).
  - **T53 (`tokenizer_rejects_invalid_token_id`)**: Any token sequence containing an out-of-range
    ID (`tid ≥ vocabSize`) or reserved `<UNK>` (`tid = 3`) is strictly rejected (`decodeChecked = none`).

Implementation-dependent UTF-8 RFC 3629 host-language string/byte conversions are explicitly
tracked as `OPEN-6` and NOT claimed as proved by these abstract theorems.
-/

namespace NeruneVerify

/-- Base byte tokenizer encoding: maps byte `b` (`< 256`) to token ID `4 + b`. -/
def encodeByteIds (bs : List Nat) : List Nat :=
  bs.map (fun b => b + 4)

/-- Checked byte tokenizer decoding: accepts IDs in `[4, 260)` and maps `tid ↦ tid - 4`. -/
def decodeByteIds : List Nat → Option (List Nat)
  | [] => some []
  | tid :: rest =>
      if 4 ≤ tid ∧ tid < 260 then
        match decodeByteIds rest with
        | none => none
        | some bs => some ((tid - 4) :: bs)
      else
        none

/-- **Theorem 50 (Byte Tokenizer Exact Round-Trip & ID Range Invariant)**:
    For every list of bytes `bs` with `∀ b ∈ bs, b < 256`:
      1. `decodeByteIds (encodeByteIds bs) = some bs` (exact reversibility), and
      2. Every emitted token ID satisfies `4 ≤ tid ∧ tid < 260` (disjoint from special IDs `0..3`). -/
theorem byte_tokenizer_roundtrip_exact (bs : List Nat) (hValid : ∀ b ∈ bs, b < 256) :
    decodeByteIds (encodeByteIds bs) = some bs ∧
    (∀ tid ∈ encodeByteIds bs, 4 ≤ tid ∧ tid < 260) := by
  induction bs with
  | nil =>
      simp [encodeByteIds, decodeByteIds]
  | cons b rest ih =>
      have hb : b < 256 := hValid b (by simp)
      have hRest : ∀ x ∈ rest, x < 256 := fun x hx => hValid x (by simp [hx])
      have ⟨hDec, hRng⟩ := ih hRest
      have hGe4 : 4 ≤ b + 4 := by omega
      have hLt260 : b + 4 < 260 := by omega
      constructor
      · simp only [encodeByteIds, List.map_cons, decodeByteIds, hGe4, hLt260, and_self, ite_true, Nat.add_sub_cancel]
        change (match decodeByteIds (encodeByteIds rest) with | none => none | some bs => some (b :: bs)) = some (b :: rest)
        rw [hDec]
      · intro tid hMem
        simp only [encodeByteIds, List.map_cons, List.mem_cons] at hMem
        rcases hMem with rfl | hInRest
        · exact ⟨hGe4, hLt260⟩
        · exact hRng tid hInRest

/-- Single left-to-right non-overlapping BPE merge pass `(l, r) ↦ m`. -/
def applyMerge (l r m : Nat) : List Nat → List Nat
  | [] => []
  | [a] => [a]
  | a :: b :: rest =>
      if a = l ∧ b = r then
        m :: applyMerge l r m rest
      else
        a :: applyMerge l r m (b :: rest)

/-- Expands a sequence of token IDs into raw bytes using token expansion map `expand`. -/
def expandSeq (expand : Nat → List Nat) : List Nat → List Nat
  | [] => []
  | t :: rest => expand t ++ expandSeq expand rest

/-- **Theorem 51 (BPE Merge Step Byte-Preservation & Length Monotonicity)**:
    If `expand m = expand l ++ expand r`, then for every token sequence `seq`:
      1. `expandSeq expand (applyMerge l r m seq) = expandSeq expand seq` (exact byte preservation),
      2. `(applyMerge l r m seq).length ≤ seq.length` (termination bound), and
      3. If `seq = l :: r :: rest`, then `(applyMerge l r m seq).length < seq.length` (strict decrease). -/
theorem bpe_merge_step_preserves_decode_and_terminates
    (expand : Nat → List Nat) (l r m : Nat)
    (hRule : expand m = expand l ++ expand r) (seq : List Nat) :
    expandSeq expand (applyMerge l r m seq) = expandSeq expand seq ∧
    (applyMerge l r m seq).length ≤ seq.length ∧
    (∀ rest, seq = l :: r :: rest → (applyMerge l r m seq).length < seq.length) := by
  match seq with
  | [] =>
      simp [applyMerge, expandSeq]
  | [a] =>
      simp [applyMerge, expandSeq]
  | a :: b :: rest =>
      by_cases hMatch : a = l ∧ b = r
      · rcases hMatch with ⟨rfl, rfl⟩
        have ih := bpe_merge_step_preserves_decode_and_terminates expand a b m hRule rest
        refine ⟨?_, ?_, ?_⟩
        · simp [applyMerge, expandSeq, hRule, ih.1, List.append_assoc]
        · simp [applyMerge]
          have hLen := ih.2.1
          omega
        · intro rest' hEq
          injection hEq with _ hEq2
          injection hEq2 with _ hRestEq
          subst hRestEq
          simp [applyMerge]
          have hLen := ih.2.1
          omega
      · have ih := bpe_merge_step_preserves_decode_and_terminates expand l r m hRule (b :: rest)
        refine ⟨?_, ?_, ?_⟩
        · simp [applyMerge, hMatch, expandSeq, ih.1]
        · simp [applyMerge, hMatch]
          exact ih.2.1
        · intro rest' hEq
          injection hEq with h1 hEq2
          injection hEq2 with h2 _
          exact False.elim (hMatch ⟨h1, h2⟩)
termination_by seq.length

/-- Applies a finite list of BPE merge rules `(l, r, m)` sequentially. -/
def applyPasses : List (Nat × Nat × Nat) → List Nat → List Nat
  | [], seq => seq
  | (l, r, m) :: rules, seq => applyPasses rules (applyMerge l r m seq)

/-- **Theorem 52 (Multi-Pass BPE Exact Byte Preservation)**:
    If `expand (b + 4) = [b]` for all `b < 256` and every rule `(l, r, m) ∈ rules` satisfies
    `expand m = expand l ++ expand r`, then expanding the multi-pass BPE encoding of any valid
    byte list `bs` recovers `bs` identically. -/
theorem bpe_multi_pass_decode_exact
    (expand : Nat → List Nat)
    (hBase : ∀ b, b < 256 → expand (b + 4) = [b])
    (rules : List (Nat × Nat × Nat))
    (hRules : ∀ rule ∈ rules, expand rule.2.2 = expand rule.1 ++ expand rule.2.1)
    (bs : List Nat) (hValid : ∀ b ∈ bs, b < 256) :
    expandSeq expand (applyPasses rules (encodeByteIds bs)) = bs := by
  have hPasses : ∀ rs (seq : List Nat),
      (∀ rule ∈ rs, expand rule.2.2 = expand rule.1 ++ expand rule.2.1) →
      expandSeq expand (applyPasses rs seq) = expandSeq expand seq := by
    intro rs
    induction rs with
    | nil =>
        intro seq _
        rfl
    | cons rule tail ih =>
        intro seq hRs
        rcases rule with ⟨l, r, m⟩
        have hHead : expand m = expand l ++ expand r := hRs (l, r, m) (by simp)
        have hTail : ∀ r' ∈ tail, expand r'.2.2 = expand r'.1 ++ expand r'.2.1 :=
          fun r' hr' => hRs r' (by simp [hr'])
        simp only [applyPasses]
        rw [ih (applyMerge l r m seq) hTail]
        exact (bpe_merge_step_preserves_decode_and_terminates expand l r m hHead seq).1
  rw [hPasses rules (encodeByteIds bs) hRules]
  induction bs with
  | nil =>
      simp [encodeByteIds, expandSeq]
  | cons b rest ih =>
      have hb : b < 256 := hValid b (by simp)
      have hRest : ∀ x ∈ rest, x < 256 := fun x hx => hValid x (by simp [hx])
      simp only [encodeByteIds, List.map_cons, expandSeq, hBase b hb, List.singleton_append]
      change b :: expandSeq expand (encodeByteIds rest) = b :: rest
      rw [ih hRest]

/-- Checked token sequence validator: rejects `<UNK>` (`3`) and any ID `≥ vocabSize`. -/
def checkTokenIds (vocabSize : Nat) : List Nat → Option Unit
  | [] => some ()
  | tid :: rest =>
      if tid < vocabSize ∧ tid ≠ 3 then
        checkTokenIds vocabSize rest
      else
        none

/-- **Theorem 53 (Fail-Closed Rejection of Invalid Token IDs)**:
    If a token sequence contains any `tid` with `vocabSize ≤ tid` or `tid = 3` (`<UNK>`),
    then `checkTokenIds vocabSize seq = none`. -/
theorem tokenizer_rejects_invalid_token_id (vocabSize : Nat) (seq : List Nat)
    (hBad : ∃ tid ∈ seq, vocabSize ≤ tid ∨ tid = 3) :
    checkTokenIds vocabSize seq = none := by
  induction seq with
  | nil =>
      rcases hBad with ⟨_, hMem, _⟩
      cases hMem
  | cons t rest ih =>
      rcases hBad with ⟨tid, hMem, hCond⟩
      simp at hMem
      rcases hMem with rfl | hInRest
      · unfold checkTokenIds
        have hNotOk : ¬ (tid < vocabSize ∧ tid ≠ 3) := by
          intro ⟨hLt, hNe⟩
          rcases hCond with hGe | hEq
          · omega
          · exact hNe hEq
        simp [hNotOk]
      · unfold checkTokenIds
        by_cases hOk : t < vocabSize ∧ t ≠ 3
        · simp [hOk]
          exact ih ⟨tid, hInRest, hCond⟩
        · simp [hOk]

end NeruneVerify
