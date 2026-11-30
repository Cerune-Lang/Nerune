//! Phase 11a: Independent Rust Reversible UTF-8 Byte Tokenizer & Deterministic BPE (`nerune-tok-v1`).
//!
//! Byte-for-byte compatible with `experiments/model_semantic_ir/phase11a_tokenizer.py`,
//! including identical SHA-256 content digests (`nerune-tok-v1`).

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::neir::sha256_hex;

pub const TOKENIZER_SCHEMA_V1: &str = "nerune-tok-v1";
pub const PAD_ID: usize = 0;
pub const BOS_ID: usize = 1;
pub const EOS_ID: usize = 2;
pub const UNK_ID: usize = 3;
pub const BYTE_OFFSET: usize = 4;
pub const BASE_VOCAB_SIZE: usize = 260;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerError(pub String);

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenizerError: {}", self.0)
    }
}

impl std::error::Error for TokenizerError {}

/// Strict RFC 3629 UTF-8 byte sequence validator (matches Python & Cerune implementations).
pub fn validate_utf8_bytes_strict(data: &[u8]) -> Result<(), TokenizerError> {
    let n = data.len();
    let mut i = 0;
    while i < n {
        let b0 = data[i];
        if b0 <= 0x7F {
            i += 1;
        } else if (0xC2..=0xDF).contains(&b0) {
            if i + 1 >= n {
                return Err(TokenizerError(format!("Truncated 2-byte UTF-8 at byte {i}")));
            }
            let b1 = data[i + 1];
            if !(0x80..=0xBF).contains(&b1) {
                return Err(TokenizerError(format!("Invalid UTF-8 continuation 0x{b1:02X}")));
            }
            i += 2;
        } else if b0 == 0xE0 {
            if i + 2 >= n {
                return Err(TokenizerError(format!("Truncated 3-byte UTF-8 at byte {i}")));
            }
            let (b1, b2) = (data[i + 1], data[i + 2]);
            if !(0xA0..=0xBF).contains(&b1) || !(0x80..=0xBF).contains(&b2) {
                return Err(TokenizerError(format!("Overlong or invalid 3-byte UTF-8 at byte {i}")));
            }
            i += 3;
        } else if (0xE1..=0xEC).contains(&b0) || (0xEE..=0xEF).contains(&b0) {
            if i + 2 >= n {
                return Err(TokenizerError(format!("Truncated 3-byte UTF-8 at byte {i}")));
            }
            let (b1, b2) = (data[i + 1], data[i + 2]);
            if !(0x80..=0xBF).contains(&b1) || !(0x80..=0xBF).contains(&b2) {
                return Err(TokenizerError(format!("Invalid 3-byte UTF-8 continuation at byte {i}")));
            }
            i += 3;
        } else if b0 == 0xED {
            if i + 2 >= n {
                return Err(TokenizerError(format!("Truncated 3-byte UTF-8 at byte {i}")));
            }
            let (b1, b2) = (data[i + 1], data[i + 2]);
            if !(0x80..=0x9F).contains(&b1) || !(0x80..=0xBF).contains(&b2) {
                return Err(TokenizerError(format!("UTF-16 surrogate or invalid UTF-8 at byte {i}")));
            }
            i += 3;
        } else if b0 == 0xF0 {
            if i + 3 >= n {
                return Err(TokenizerError(format!("Truncated 4-byte UTF-8 at byte {i}")));
            }
            let (b1, b2, b3) = (data[i + 1], data[i + 2], data[i + 3]);
            if !(0x90..=0xBF).contains(&b1) || !(0x80..=0xBF).contains(&b2) || !(0x80..=0xBF).contains(&b3) {
                return Err(TokenizerError(format!("Overlong or invalid 4-byte UTF-8 at byte {i}")));
            }
            i += 4;
        } else if (0xF1..=0xF3).contains(&b0) {
            if i + 3 >= n {
                return Err(TokenizerError(format!("Truncated 4-byte UTF-8 at byte {i}")));
            }
            let (b1, b2, b3) = (data[i + 1], data[i + 2], data[i + 3]);
            if !(0x80..=0xBF).contains(&b1) || !(0x80..=0xBF).contains(&b2) || !(0x80..=0xBF).contains(&b3) {
                return Err(TokenizerError(format!("Invalid 4-byte UTF-8 continuation at byte {i}")));
            }
            i += 4;
        } else if b0 == 0xF4 {
            if i + 3 >= n {
                return Err(TokenizerError(format!("Truncated 4-byte UTF-8 at byte {i}")));
            }
            let (b1, b2, b3) = (data[i + 1], data[i + 2], data[i + 3]);
            if !(0x80..=0x8F).contains(&b1) || !(0x80..=0xBF).contains(&b2) || !(0x80..=0xBF).contains(&b3) {
                return Err(TokenizerError(format!("Out-of-range (>U+10FFFF) UTF-8 at byte {i}")));
            }
            i += 4;
        } else {
            return Err(TokenizerError(format!("Invalid UTF-8 lead byte 0x{b0:02X} at byte {i}")));
        }
    }
    Ok(())
}

fn apply_merge_left_to_right(seq: &[usize], left: usize, right: usize, merged: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == left && seq[i + 1] == right {
            out.push(merged);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeRule {
    pub left: usize,
    pub right: usize,
    pub merged: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct SpecialTokensDoc {
    pad: usize,
    bos: usize,
    eos: usize,
    unk: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct TokenizerJsonDoc {
    schema: String,
    kind: String,
    vocab_size: usize,
    special_tokens: SpecialTokensDoc,
    byte_offset: usize,
    merges: Vec<[usize; 3]>,
    content_digest_sha256: String,
}

#[derive(Debug, Clone)]
pub struct NeruneTokenizer {
    pub kind: String,
    pub merges: Vec<MergeRule>,
    pub vocab_size: usize,
    pair_to_rank_and_id: HashMap<(usize, usize), (usize, usize)>,
    id_to_bytes: HashMap<usize, Vec<u8>>,
}

impl NeruneTokenizer {
    pub fn new(kind: &str, merges: Vec<MergeRule>) -> Result<Self, TokenizerError> {
        if kind != "byte" && kind != "bpe" {
            return Err(TokenizerError(format!("Unsupported tokenizer kind `{kind}`")));
        }
        if kind == "byte" && !merges.is_empty() {
            return Err(TokenizerError("Byte tokenizer cannot contain BPE merges".into()));
        }
        let mut pair_to_rank_and_id = HashMap::new();
        let mut id_to_bytes: HashMap<usize, Vec<u8>> = (0usize..256)
            .map(|b| (BYTE_OFFSET + b, vec![b as u8]))
            .collect();

        for (rank, rule) in merges.iter().enumerate() {
            let expected_id = BASE_VOCAB_SIZE + rank;
            if rule.merged != expected_id {
                return Err(TokenizerError(format!(
                    "Merge rank {rank} must have merged id {expected_id}, got {}",
                    rule.merged
                )));
            }
            if rule.left < BYTE_OFFSET || rule.left >= expected_id {
                return Err(TokenizerError(format!("Invalid merge left id {}", rule.left)));
            }
            if rule.right < BYTE_OFFSET || rule.right >= expected_id {
                return Err(TokenizerError(format!("Invalid merge right id {}", rule.right)));
            }
            if pair_to_rank_and_id.contains_key(&(rule.left, rule.right)) {
                return Err(TokenizerError(format!("Duplicate merge pair ({}, {})", rule.left, rule.right)));
            }
            pair_to_rank_and_id.insert((rule.left, rule.right), (rank, rule.merged));
            let mut combined = id_to_bytes[&rule.left].clone();
            combined.extend_from_slice(&id_to_bytes[&rule.right]);
            id_to_bytes.insert(rule.merged, combined);
        }

        let vocab_size = BASE_VOCAB_SIZE + merges.len();
        Ok(Self {
            kind: kind.to_string(),
            merges,
            vocab_size,
            pair_to_rank_and_id,
            id_to_bytes,
        })
    }

    pub fn byte_tokenizer() -> Self {
        Self::new("byte", Vec::new()).expect("valid byte tokenizer")
    }

    pub fn train_bpe(corpus_texts: &[&str], num_merges: usize) -> Result<Self, TokenizerError> {
        let mut seqs: Vec<Vec<usize>> = Vec::with_capacity(corpus_texts.len());
        for text in corpus_texts {
            let raw = text.as_bytes();
            validate_utf8_bytes_strict(raw)?;
            seqs.push(raw.iter().map(|&b| BYTE_OFFSET + b as usize).collect());
        }

        let mut merges = Vec::new();
        for rank in 0..num_merges {
            let mut counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            for seq in &seqs {
                for w in seq.windows(2) {
                    *counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }
            if counts.is_empty() {
                break;
            }
            // Highest count; tie-break by smallest (left, right) (BTreeMap iterates in sorted key order)
            let mut best_pair = (0usize, 0usize);
            let mut best_count = 0usize;
            for (&pair, &cnt) in &counts {
                if cnt > best_count {
                    best_count = cnt;
                    best_pair = pair;
                }
            }
            if best_count < 2 {
                break;
            }
            let merged_id = BASE_VOCAB_SIZE + rank;
            merges.push(MergeRule {
                left: best_pair.0,
                right: best_pair.1,
                merged: merged_id,
            });
            seqs = seqs
                .iter()
                .map(|s| apply_merge_left_to_right(s, best_pair.0, best_pair.1, merged_id))
                .collect();
        }
        Self::new("bpe", merges)
    }

    pub fn encode_bytes(
        &self,
        raw_bytes: &[u8],
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Vec<usize>, TokenizerError> {
        validate_utf8_bytes_strict(raw_bytes)?;
        let mut seq: Vec<usize> = raw_bytes.iter().map(|&b| BYTE_OFFSET + b as usize).collect();

        if self.kind == "bpe" && seq.len() >= 2 && !self.pair_to_rank_and_id.is_empty() {
            while seq.len() >= 2 {
                let mut best: Option<(usize, usize, usize, usize)> = None; // (rank, left, right, merged)
                for w in seq.windows(2) {
                    if let Some(&(rank, merged)) = self.pair_to_rank_and_id.get(&(w[0], w[1])) {
                        if best.map_or(true, |b| rank < b.0) {
                            best = Some((rank, w[0], w[1], merged));
                        }
                    }
                }
                match best {
                    None => break,
                    Some((_, l, r, m)) => {
                        seq = apply_merge_left_to_right(&seq, l, r, m);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(seq.len() + usize::from(add_bos) + usize::from(add_eos));
        if add_bos {
            out.push(BOS_ID);
        }
        out.extend(seq);
        if add_eos {
            out.push(EOS_ID);
        }
        Ok(out)
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Result<Vec<usize>, TokenizerError> {
        self.encode_bytes(text.as_bytes(), add_bos, add_eos)
    }

    pub fn decode_to_bytes(&self, token_ids: &[usize], strip_special: bool) -> Result<Vec<u8>, TokenizerError> {
        let mut raw = Vec::new();
        for (idx, &tid) in token_ids.iter().enumerate() {
            if tid >= self.vocab_size {
                return Err(TokenizerError(format!(
                    "Out-of-range token id {tid} (vocab_size={}) at index {idx}",
                    self.vocab_size
                )));
            }
            if tid == UNK_ID {
                return Err(TokenizerError(format!("Reserved <UNK> token id at index {idx}")));
            }
            if tid == PAD_ID || tid == BOS_ID || tid == EOS_ID {
                if strip_special {
                    continue;
                }
                return Err(TokenizerError(format!(
                    "Special token id {tid} disallowed when strip_special=false (index {idx})"
                )));
            }
            raw.extend_from_slice(&self.id_to_bytes[&tid]);
        }
        validate_utf8_bytes_strict(&raw)?;
        Ok(raw)
    }

    pub fn decode(&self, token_ids: &[usize], strip_special: bool) -> Result<String, TokenizerError> {
        let raw = self.decode_to_bytes(token_ids, strip_special)?;
        String::from_utf8(raw).map_err(|e| TokenizerError(format!("UTF-8 decode failed: {e}")))
    }

    pub fn to_canonical_json_and_digest(&self) -> (String, String) {
        let mut doc = TokenizerJsonDoc {
            schema: TOKENIZER_SCHEMA_V1.to_string(),
            kind: self.kind.clone(),
            vocab_size: self.vocab_size,
            special_tokens: SpecialTokensDoc {
                pad: PAD_ID,
                bos: BOS_ID,
                eos: EOS_ID,
                unk: UNK_ID,
            },
            byte_offset: BYTE_OFFSET,
            merges: self.merges.iter().map(|r| [r.left, r.right, r.merged]).collect(),
            content_digest_sha256: String::new(),
        };
        let unsigned = serde_json::to_string(&doc).expect("canonical tokenizer json");
        let digest = format!("sha256:{}", sha256_hex(unsigned.as_bytes()));
        doc.content_digest_sha256 = digest.clone();
        let signed = serde_json::to_string(&doc).expect("signed tokenizer json");
        (signed, digest)
    }

    pub fn from_json(raw_json: &str) -> Result<Self, TokenizerError> {
        let doc: TokenizerJsonDoc = serde_json::from_str(raw_json)
            .map_err(|e| TokenizerError(format!("Invalid tokenizer JSON: {e}")))?;
        if doc.schema != TOKENIZER_SCHEMA_V1 {
            return Err(TokenizerError(format!("Unsupported schema {}", doc.schema)));
        }
        let mut unsigned_doc = doc.clone();
        unsigned_doc.content_digest_sha256 = String::new();
        let unsigned = serde_json::to_string(&unsigned_doc)
            .map_err(|e| TokenizerError(format!("Reserialize failed: {e}")))?;
        let expected = format!("sha256:{}", sha256_hex(unsigned.as_bytes()));
        if doc.content_digest_sha256 != expected {
            return Err(TokenizerError(format!(
                "SHA-256 mismatch: claimed={}, expected={}",
                doc.content_digest_sha256, expected
            )));
        }
        if doc.byte_offset != BYTE_OFFSET
            || doc.special_tokens
                != (SpecialTokensDoc {
                    pad: PAD_ID,
                    bos: BOS_ID,
                    eos: EOS_ID,
                    unk: UNK_ID,
                })
        {
            return Err(TokenizerError("Unsupported special_tokens or byte_offset".into()));
        }
        let merges = doc
            .merges
            .into_iter()
            .map(|m| MergeRule {
                left: m[0],
                right: m[1],
                merged: m[2],
            })
            .collect();
        let tok = Self::new(&doc.kind, merges)?;
        if tok.vocab_size != doc.vocab_size {
            return Err(TokenizerError("vocab_size mismatch".into()));
        }
        Ok(tok)
    }
}
