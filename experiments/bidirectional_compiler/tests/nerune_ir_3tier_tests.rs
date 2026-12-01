//! Integration & CLI tests for Issue #4 Unified 3-Tier Nerune Text IR:
//!   S2 (`.arir`)  <->  S1 (`.ciir`)  ->  S0 (`.opir`)

use std::path::PathBuf;
use std::process::Command;

use nerune_bidir_exp::nerune_ir_text::{
    ArirDocument, OpirDocument, parse_arir, parse_ciir, parse_opir, print_arir, print_ciir,
    print_opir, verify_three_tier_equivalence,
};

#[test]
fn test_3tier_arir_ciir_opir_roundtrip_lowering_lifting_and_parity() {
    let src = r#"
fn relu(z: f64) -> f64 {
    if z > 0.0 { return z; }
    return 0.0;
}
fn piecewise_demo(x0: f64, x1: f64) -> f64 {
    mut acc: f64 = 0.25 + 0.5 * x0 - 0.3 * x1;
    acc = acc + 2.0 * relu(x0 - 0.4);
    acc = acc - 1.5 * relu(-x1 - 0.2);
    return acc;
}
"#;
    // 1. Cerune HIR -> S2 (.arir) -> text -> parse
    let arir = ArirDocument::from_cerune_source("demo::piecewise", src, "piecewise_demo", 1.0)
        .expect("compile Cerune source to .arir");
    let arir_text = print_arir(&arir);
    let arir_rt = parse_arir(&arir_text).expect("round-trip parse .arir");
    assert_eq!(arir_rt, arir);

    // 2. S2 (.arir) -> S1 (.ciir) -> text -> parse -> lift back to S2
    let ciir = arir_rt.lower_to_ciir();
    let ciir_text = print_ciir(&ciir);
    let ciir_rt = parse_ciir(&ciir_text).expect("round-trip parse .ciir");
    assert_eq!(ciir_rt, ciir);

    let lifted_arir = ArirDocument::lift_from_ciir(&ciir_rt);
    assert_eq!(lifted_arir.rules.len(), arir.rules.len());

    // 3. S1 (.ciir) -> S0 (.opir) with 2 reserved dead lanes -> text -> parse
    let opir = OpirDocument::lower_from_ciir(&ciir_rt, 2, 4096).expect("lower .ciir to .opir");
    let opir_text = print_opir(&opir);
    let opir_rt = parse_opir(&opir_text).expect("round-trip parse .opir");
    assert_eq!(opir_rt, opir);

    // 4. Verify S2 == S1 == S0 across the entire deterministic 2D grid (625 points)
    let rep = verify_three_tier_equivalence(&arir_rt, &ciir_rt, &opir_rt, 1.0e-12)
        .expect("3-tier equivalence check");
    assert!(rep.all_tiers_equivalent);
    assert_eq!(rep.max_diff_arir_vs_ciir, 0.0);
    assert!(rep.max_diff_ciir_vs_opir <= 1.0e-13);
    assert!(rep.max_diff_arir_vs_opir <= 1.0e-13);

    // 5. Fail-closed checks: S0 memory budget exceeded & shape mismatch rejected!
    let too_tight = OpirDocument::lower_from_ciir(&ciir_rt, 2, 16);
    assert!(too_tight.is_err(), "tight S0 memory budget must fail closed");

    let bad_shape_opir = opir_text.replace("tensor<f64, [1, 2]>;", "tensor<f64, [1, 9]>;");
    let parsed_bad = parse_opir(&bad_shape_opir).unwrap();
    assert!(parsed_bad.eval(&[0.1, 0.2]).is_err(), "shape mismatch must fail closed");
}

#[test]
fn test_cli_3tier_checked_in_examples_and_pipeline() {
    let bin = env!("CARGO_BIN_EXE_nerune-neir");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let ex_arir = repo_root.join("examples/ir/rule_high_x0.arir");
    let ex_ciir = repo_root.join("examples/ir/rule_high_x0.ciir");
    let ex_opir = repo_root.join("examples/ir/rule_high_x0.opir");

    // 1. Unified `inspect-ir` auto-detects S2 / S1 / S0 on all 3 checked-in examples
    for (p, expected_tier) in [
        (&ex_arir, "\"S2\""),
        (&ex_ciir, "\"S1\""),
        (&ex_opir, "\"S0\""),
    ] {
        let out = Command::new(bin)
            .args(["inspect-ir", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "inspect-ir failed on {:?}: {}",
            p,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(expected_tier), "missing {expected_tier} in {stdout}");
    }

    // 2. `verify-tiers` verifies checked-in S2 == S1 == S0 triad!
    let vt = Command::new(bin)
        .args([
            "verify-tiers",
            "--arir", ex_arir.to_str().unwrap(),
            "--ciir", ex_ciir.to_str().unwrap(),
            "--opir", ex_opir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        vt.status.success(),
        "verify-tiers failed: {}",
        String::from_utf8_lossy(&vt.stderr)
    );
    let rep: serde_json::Value = serde_json::from_slice(&vt.stdout).unwrap();
    assert_eq!(rep["all_tiers_equivalent"], true);
    assert_eq!(rep["max_diff_arir_vs_ciir"], 0.0);
    assert!(rep["max_diff_arir_vs_opir"].as_f64().unwrap() <= 1.0e-14);

    // 3. Full CLI pipeline: `.ceru` -> `emit-arir` -> `emit-ciir` -> `emit-opir` -> `verify-tiers`
    let tmp = std::env::temp_dir().join("nerune_3tier_cli_e2e");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let src_p = tmp.join("demo.ceru");
    let arir_p = tmp.join("demo.arir");
    let ciir_p = tmp.join("demo.ciir");
    let opir_p = tmp.join("demo.opir");
    std::fs::write(
        &src_p,
        "fn relu(z: f64) -> f64 { if z > 0.0 { return z; } return 0.0; }\n\
         fn demo(x0: f64, x1: f64) -> f64 { return 0.1 + 1.5 * relu(x0 - 0.3) + 0.2 * x1; }\n",
    )
    .unwrap();

    assert!(Command::new(bin)
        .args(["emit-arir", "--input", src_p.to_str().unwrap(), "--fn", "demo", "--name", "cli::demo", "--out", arir_p.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args(["emit-ciir", "--input", arir_p.to_str().unwrap(), "--out", ciir_p.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args(["emit-opir", "--input", ciir_p.to_str().unwrap(), "--reserved-dead", "1", "--memory-budget", "2048", "--out", opir_p.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin)
        .args(["verify-tiers", "--arir", arir_p.to_str().unwrap(), "--ciir", ciir_p.to_str().unwrap(), "--opir", opir_p.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    // 4. Tampering with `.arir` slope must cause `verify-tiers` to FAIL CLOSED!
    let tampered_arir = std::fs::read_to_string(&arir_p)
        .unwrap()
        .replace("add 1.5;", "add 9.5;");
    std::fs::write(&arir_p, tampered_arir).unwrap();
    let bad_vt = Command::new(bin)
        .args(["verify-tiers", "--arir", arir_p.to_str().unwrap(), "--ciir", ciir_p.to_str().unwrap(), "--opir", opir_p.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_vt.status.success(), "tampered S2 .arir must fail verify-tiers");

    let _ = std::fs::remove_dir_all(&tmp);
}
