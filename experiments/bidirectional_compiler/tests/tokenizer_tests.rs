use nerune_bidir_exp::tokenizer::{
    BOS_ID, BYTE_OFFSET, EOS_ID, NeruneTokenizer, PAD_ID, UNK_ID,
};

const BPE_CORPUS: &[&str] = &[
    "user: hello nerune\nassistant: hello user\n",
    "user: what is your name?\nassistant: my name is nerune.\n",
    "user: こんにちは\nassistant: こんにちは、Nerune です。\n",
    "user: hello nerune\nassistant: hello! 😀\n",
    "user: what is 2 + 2?\nassistant: 2 + 2 = 4.\n",
];

#[test]
fn test_phase11a_rust_matches_python_sha256_and_exact_roundtrip() {
    let tok_byte = NeruneTokenizer::byte_tokenizer();
    let (byte_json, byte_digest) = tok_byte.to_canonical_json_and_digest();
    // Exact byte-for-byte SHA-256 parity with Python `observations_phase11a.json`!
    assert_eq!(
        byte_digest,
        "sha256:e108e4921d7cd697755f44b03aeeb08a404a2e825cbee6daacc13cd158862d38"
    );
    let tok_byte_rt = NeruneTokenizer::from_json(&byte_json).expect("valid byte json");

    let tok_bpe = NeruneTokenizer::train_bpe(BPE_CORPUS, 32).expect("train bpe");
    let (bpe_json, bpe_digest) = tok_bpe.to_canonical_json_and_digest();
    assert_eq!(
        bpe_digest,
        "sha256:70c5dc3d105aec3cef7681edc6141ec4917eaec46b36529d8ef57c5cc4d86f02"
    );
    let tok_bpe_rt = NeruneTokenizer::from_json(&bpe_json).expect("valid bpe json");

    let samples = [
        "",
        "Hello, Nerune Neural HLS!",
        "日本語のトークナイザ検証：可逆性と決定性。",
        "😀🚀🇯🇵👨‍👩‍👧‍👦",
        "e\u{0301} vs \u{00e9} (no lossy norm)",
        "head\0mid\0tail",
        "<PAD><BOS><EOS><UNK>",
    ];
    for s in samples {
        for tok in [&tok_byte_rt, &tok_bpe_rt] {
            let ids = tok.encode(s, true, true).expect("encode");
            assert_eq!(ids[0], BOS_ID);
            assert_eq!(*ids.last().unwrap(), EOS_ID);
            for &tid in &ids[1..ids.len() - 1] {
                assert!(tid >= BYTE_OFFSET && tid < tok.vocab_size);
            }
            let dec = tok.decode(&ids, true).expect("decode");
            assert_eq!(dec, s);
        }
    }

    // Tampered SHA-256 rejected
    let tampered = bpe_json.replace("\"kind\":\"bpe\"", "\"kind\":\"byte\"");
    assert!(NeruneTokenizer::from_json(&tampered).is_err());
}

#[test]
fn test_phase11a_rejects_invalid_utf8_and_invalid_tokens() {
    let tok = NeruneTokenizer::byte_tokenizer();
    let bad_utf8: &[&[u8]] = &[
        &[0xC0, 0xAF],
        &[0xE0, 0x80, 0x80],
        &[0xED, 0xA0, 0x80],
        &[0xF4, 0x90, 0x80, 0x80],
        &[0xE3, 0x81],
        &[0x80],
        &[0xFF],
    ];
    for bad in bad_utf8 {
        assert!(tok.encode_bytes(bad, false, false).is_err());
    }
    assert!(tok.decode(&[tok.vocab_size], true).is_err());
    assert!(tok.decode(&[UNK_ID], true).is_err());
    assert!(tok.decode(&[BYTE_OFFSET + 0xE3], true).is_err());
    assert!(tok.decode(&[PAD_ID, BYTE_OFFSET + 65], false).is_err());
}
