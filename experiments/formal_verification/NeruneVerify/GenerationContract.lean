/-!
# NeruneVerify.GenerationContract

Formal machine-checked proofs for Phase 11d (Autoregressive Generation & Persistent KV-Cache):
  - **T54 (`kv_cache_incremental_prefix_and_memory_bound`)**: Proves that incremental KV-Cache
    extension (`kvAppend (kvPrefill f xs) (f x)`) produces the exact same key-value prefix as
    full uncached recomputation (`kvPrefill f (xs ++ [x])`), and that KV-Cache memory usage is
    monotone with sequence length (`len ≤ maxCtx → len * bytesPerTok ≤ maxCtx * bytesPerTok`).
  - **T55 (`autoregressive_stop_contract_bounded_and_eos_halts`)**: Proves that bounded
    autoregressive generation (`generateBounded stepFn eosId maxNew prefix`) ALWAYS terminates
    with at most `maxNew` generated tokens, and halts immediately with `[eosId]` when the next
    emitted token equals `eosId`.
-/

namespace NeruneVerify

/-- Uncached KV prefix computation over token list `xs`. -/
def kvPrefill {T KV : Type} (proj : T → KV) (xs : List T) : List KV :=
  xs.map proj

/-- Incremental KV-Cache append of a single projected token `kv`. -/
def kvAppend {KV : Type} (cache : List KV) (kv : KV) : List KV :=
  cache ++ [kv]

/-- **Theorem 54 (KV-Cache Incremental Equivalence & Memory Monotonicity)**:
    1. `kvAppend (kvPrefill proj xs) (proj x) = kvPrefill proj (xs ++ [x])` (exact prefix equivalence).
    2. `len ≤ maxCtx → len * bytesPerTok ≤ maxCtx * bytesPerTok` (KV memory budget monotonicity). -/
theorem kv_cache_incremental_prefix_and_memory_bound {T KV : Type}
    (proj : T → KV) (xs : List T) (x : T) (len maxCtx bytesPerTok : Nat) :
    kvAppend (kvPrefill proj xs) (proj x) = kvPrefill proj (xs ++ [x]) ∧
    (len ≤ maxCtx → len * bytesPerTok ≤ maxCtx * bytesPerTok) := by
  constructor
  · simp [kvAppend, kvPrefill]
  · intro hLe
    exact Nat.mul_le_mul_right bytesPerTok hLe

/-- Bounded autoregressive generation with explicit `eosId` halt condition. -/
def generateBounded (stepFn : List Nat → Nat) (eosId : Nat) : Nat → List Nat → List Nat
  | 0, _ => []
  | n + 1, ctx =>
      let tok := stepFn ctx
      if tok = eosId then
        [tok]
      else
        tok :: generateBounded stepFn eosId n (ctx ++ [tok])

/-- **Theorem 55 (Autoregressive Stop Contract: Length Bound & Immediate EOS Halt)**:
    For every next-token policy `stepFn`, `eosId`, budget `maxNew`, and prompt `ctx`:
      1. `(generateBounded stepFn eosId maxNew ctx).length ≤ maxNew` (guaranteed bounded termination).
      2. If `stepFn ctx = eosId`, then `generateBounded stepFn eosId (n + 1) ctx = [eosId]`. -/
theorem autoregressive_stop_contract_bounded_and_eos_halts
    (stepFn : List Nat → Nat) (eosId maxNew : Nat) (ctx : List Nat) :
    (generateBounded stepFn eosId maxNew ctx).length ≤ maxNew ∧
    (∀ n, stepFn ctx = eosId → generateBounded stepFn eosId (n + 1) ctx = [eosId]) := by
  constructor
  · induction maxNew generalizing ctx with
    | zero =>
        simp [generateBounded]
    | succ n ih =>
        unfold generateBounded
        by_cases hEos : stepFn ctx = eosId
        · simp [hEos]
        · simp [hEos]
          exact ih (ctx ++ [stepFn ctx])
  · intro n hEos
    simp [generateBounded, hEos]

end NeruneVerify
