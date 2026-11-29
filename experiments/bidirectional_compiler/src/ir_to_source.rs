//! Source Reconstruction: Model Semantic IR -> Human-Readable Cerune Source.
//!
//! Deliberately avoids raw weight-array dumps and never invents unverified domain labels.
//! Emits a pure Cerune function with explicit domain/guarantee/provenance comments,
//! global affine term, and one readable hinge term per canonical bundle (or per plane).

use crate::semantic_ir::ModelSemanticIR;

fn fmt_f64(v: f64) -> String {
    if v == 0.0 {
        return "0.0".to_string();
    }
    let s = format!("{v:.17}");
    // Trim trailing zeros while preserving valid Cerune float literal (must contain '.')
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

/// Format an affine expression in `bias_first_left_fold` order (`bias + c0*x0 + ...`),
/// matching NEIR v1 and Quantelia `matvec_affine_f64` accumulation order.
/// When `exact` is true, never drops tiny non-zero coefficients or snaps `±1.0 ± 1e-12`.
fn format_affine_expr(coeffs: &[f64], bias: f64, param_names: &[String], exact: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    let emit_bias = if exact {
        bias != 0.0
    } else {
        bias.abs() > 1.0e-15
    };
    if emit_bias {
        parts.push(format!("({})", fmt_f64(bias)));
    }
    for (c, name) in coeffs.iter().zip(param_names) {
        if exact {
            if *c == 0.0 {
                continue;
            }
            if *c == 1.0 {
                parts.push(name.clone());
            } else if *c == -1.0 {
                parts.push(format!("(-{name})"));
            } else {
                parts.push(format!("({}) * {name}", fmt_f64(*c)));
            }
        } else {
            if c.abs() <= 1.0e-15 {
                continue;
            }
            if (*c - 1.0).abs() <= 1.0e-12 {
                parts.push(name.clone());
            } else if (*c + 1.0).abs() <= 1.0e-12 {
                parts.push(format!("(-{name})"));
            } else {
                parts.push(format!("({}) * {name}", fmt_f64(*c)));
            }
        }
    }
    if parts.is_empty() {
        parts.push("0.0".to_string());
    }
    parts.join(" + ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceEmissionGranularity {
    /// Emit one hinge per merged bundle (human-readable canonical structure).
    Bundles,
    /// Emit one hinge per individual boundary plane (preserves exact float64 fidelity).
    ExactPlanes,
}

/// Reconstruct clean, compilable Cerune Source from `ModelSemanticIR`.
pub fn reconstruct_cerune_source(
    ir: &ModelSemanticIR,
    granularity: SourceEmissionGranularity,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "// Reconstructed from {} (origin={}, guarantee={})\n",
        ir.ir_version, ir.origin_kind, ir.guarantee_level
    ));
    out.push_str(&format!(
        "// Certified domain: [-{}, {}]^{} (outside={})\n",
        ir.domain.radius, ir.domain.radius, ir.domain.dim, ir.domain.outside_status
    ));
    if ir.negligible_error_upper_bound > 0.0 {
        out.push_str(&format!(
            "// Negligible-unit omission upper bound on domain: {:.3e}\n",
            ir.negligible_error_upper_bound
        ));
    }
    out.push('\n');
    out.push_str("fn relu(z: f64) -> f64 {\n");
    out.push_str("    if z > 0.0 {\n");
    out.push_str("        return z;\n");
    out.push_str("    }\n");
    out.push_str("    return 0.0;\n");
    out.push_str("}\n\n");

    let params: Vec<String> = ir
        .param_names
        .iter()
        .map(|p| format!("{p}: f64"))
        .collect();
    out.push_str(&format!(
        "fn {}({}) -> f64 {{\n",
        ir.function_name,
        params.join(", ")
    ));
    let exact = granularity == SourceEmissionGranularity::ExactPlanes;
    out.push_str(&format!(
        "    mut acc: f64 = {};\n",
        format_affine_expr(&ir.global_a, ir.global_b, &ir.param_names, exact)
    ));

    match granularity {
        SourceEmissionGranularity::Bundles => {
            for b in &ir.bundles {
                let z_expr = format_affine_expr(&b.normal, b.offset, &ir.param_names, false);
                out.push_str(&format!(
                    "    // {}: raw_units={:?}, spread(cos={:.2e}, off={:.2e})\n",
                    b.bundle_id, b.member_raw_units, b.max_cos_spread, b.max_offset_spread
                ));
                out.push_str(&format!(
                    "    acc = acc + ({}) * relu({});\n",
                    fmt_f64(b.total_output_slope),
                    z_expr
                ));
            }
        }
        SourceEmissionGranularity::ExactPlanes => {
            for p in &ir.planes {
                let z_expr = format_affine_expr(&p.normal, p.offset, &ir.param_names, true);
                out.push_str(&format!(
                    "    // {}: raw_unit={:?}\n",
                    p.plane_id, p.raw_unit_index
                ));
                out.push_str(&format!(
                    "    acc = acc + ({}) * relu({});\n",
                    fmt_f64(p.output_slope),
                    z_expr
                ));
            }
        }
    }

    out.push_str("    return acc;\n");
    out.push_str("}\n");
    out
}
