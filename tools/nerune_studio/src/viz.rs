//! 60fps GPU-rendered responsive visualizations for Nerune Studio Native IDE.
//! Supports both Dark and Light themes cleanly and auto-fits to any window size:
//!   1. 2D CPWL Decision Surface, Kink Hyperplane Lines & Interactive Mouse Probe
//!   2. ReLU MLP Weight Matrix Heatmap (`W1, b1, W2, b2`) with responsive column sizing
//!   3. S0 `.opir` Operator Tensor DAG Graph (auto-scaled to fit cleanly with zero clipping!)
//!   4. 89M NABI 12-Layer Transformer Architecture & Skill Dataflow Map (responsive 12-col fit)

use std::collections::{HashMap, HashSet};

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use nerune_bidir_exp::model::ReLUMLP;
use nerune_bidir_exp::nerune_ir_text::{OpirDocument, OpirNodeKind};
use nerune_bidir_exp::semantic_ir::BoundaryPlane;

use crate::engine::NabiBundleEntry;

#[derive(Debug, Clone, Copy)]
pub struct VizTheme {
    pub is_dark: bool,
    pub canvas_bg: Color32,
    pub surface_bg: Color32,
    pub border: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
}

impl VizTheme {
    pub fn dark() -> Self {
        Self {
            is_dark: true,
            canvas_bg: Color32::from_rgb(12, 16, 28),
            surface_bg: Color32::from_rgb(18, 25, 41),
            border: Color32::from_rgb(51, 65, 85),
            text_primary: Color32::from_rgb(230, 237, 247),
            text_muted: Color32::from_rgb(148, 163, 184),
        }
    }

    pub fn light() -> Self {
        Self {
            is_dark: false,
            canvas_bg: Color32::from_rgb(244, 247, 251),
            surface_bg: Color32::from_rgb(255, 255, 255),
            border: Color32::from_rgb(203, 213, 225),
            text_primary: Color32::from_rgb(15, 23, 42),
            text_muted: Color32::from_rgb(71, 85, 105),
        }
    }
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

fn diverging_color(norm_val: f32, is_dark: bool) -> Color32 {
    let v = norm_val.clamp(-1.0, 1.0);
    if is_dark {
        if v < 0.0 {
            let t = -v;
            Color32::from_rgb(lerp_u8(20, 37, t), lerp_u8(26, 99, t), lerp_u8(42, 235, t))
        } else {
            let t = v;
            Color32::from_rgb(lerp_u8(20, 245, t), lerp_u8(26, 158, t), lerp_u8(42, 66, t))
        }
    } else if v < 0.0 {
        let t = -v;
        Color32::from_rgb(lerp_u8(241, 37, t), lerp_u8(245, 99, t), lerp_u8(249, 235, t))
    } else {
        let t = v;
        Color32::from_rgb(lerp_u8(241, 234, t), lerp_u8(245, 88, t), lerp_u8(249, 12, t))
    }
}

/// Clips the line `nx * x + ny * y + c = 0` to the square `[-r, r]^2`.
fn clip_line_to_square(nx: f64, ny: f64, c: f64, r: f64) -> Option<([f64; 2], [f64; 2])> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let eps = 1e-12;
    if ny.abs() > eps {
        for &x in &[-r, r] {
            let y = -(nx * x + c) / ny;
            if y >= -r - 1e-9 && y <= r + 1e-9 {
                pts.push([x, y.clamp(-r, r)]);
            }
        }
    }
    if nx.abs() > eps {
        for &y in &[-r, r] {
            let x = -(ny * y + c) / nx;
            if x >= -r - 1e-9 && x <= r + 1e-9 {
                pts.push([x.clamp(-r, r), y]);
            }
        }
    }
    let mut uniq: Vec<[f64; 2]> = Vec::new();
    for p in pts {
        if !uniq
            .iter()
            .any(|q| (q[0] - p[0]).abs() < 1e-6 && (q[1] - p[1]).abs() < 1e-6)
        {
            uniq.push(p);
        }
    }
    if uniq.len() >= 2 {
        Some((uniq[0], uniq[1]))
    } else {
        None
    }
}

/// Interactive 2D CPWL Heatmap + Exact Hyperplane Kinks + Mouse Probe.
pub fn draw_cpwl_2d_canvas(
    ui: &mut egui::Ui,
    mlp: &ReLUMLP,
    planes: &[BoundaryPlane],
    domain_radius: f64,
    probe: &mut [f64; 2],
    size: Vec2,
    theme: VizTheme,
) {
    if mlp.d_in != 2 {
        ui.colored_label(
            Color32::from_rgb(245, 158, 11),
            format!("2D 幾何プロットは d_in = 2 に対応しています（現在 d_in = {}）", mlp.d_in),
        );
        return;
    }

    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let r = domain_radius.max(0.1);

    let to_screen = |x: f64, y: f64| -> Pos2 {
        let u = ((x + r) / (2.0 * r)) as f32;
        let v = (1.0 - (y + r) / (2.0 * r)) as f32;
        Pos2::new(rect.left() + u * rect.width(), rect.top() + v * rect.height())
    };
    let from_screen = |p: Pos2| -> [f64; 2] {
        let u = ((p.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
        let v = ((p.y - rect.top()) / rect.height()).clamp(0.0, 1.0) as f64;
        [-r + u * 2.0 * r, r - v * 2.0 * r]
    };

    if let Some(pos) = response.hover_pos() {
        if rect.contains(pos) {
            *probe = from_screen(pos);
        }
    }

    let grid_n = 44usize;
    let mut vals = vec![0.0f64; grid_n * grid_n];
    let mut max_abs = 1e-6f64;
    for gy in 0..grid_n {
        let y = r - (gy as f64 + 0.5) * (2.0 * r / grid_n as f64);
        for gx in 0..grid_n {
            let x = -r + (gx as f64 + 0.5) * (2.0 * r / grid_n as f64);
            let val = mlp.forward_one(&[x, y]);
            vals[gy * grid_n + gx] = val;
            if val.abs() > max_abs {
                max_abs = val.abs();
            }
        }
    }

    let cw = rect.width() / grid_n as f32;
    let ch = rect.height() / grid_n as f32;
    for gy in 0..grid_n {
        for gx in 0..grid_n {
            let v = (vals[gy * grid_n + gx] / max_abs) as f32;
            let cell = Rect::from_min_size(
                Pos2::new(rect.left() + gx as f32 * cw, rect.top() + gy as f32 * ch),
                Vec2::new(cw + 0.6, ch + 0.6),
            );
            painter.rect_filled(cell, 0.0, diverging_color(v, theme.is_dark));
        }
    }

    let axis_col = if theme.is_dark {
        Color32::from_rgba_unmultiplied(200, 215, 240, 70)
    } else {
        Color32::from_rgba_unmultiplied(30, 41, 59, 80)
    };
    let axis_stroke = Stroke::new(1.0_f32, axis_col);
    painter.line_segment([to_screen(-r, 0.0), to_screen(r, 0.0)], axis_stroke);
    painter.line_segment([to_screen(0.0, -r), to_screen(0.0, r)], axis_stroke);

    let palette = if theme.is_dark {
        [
            Color32::from_rgb(56, 189, 248),
            Color32::from_rgb(52, 211, 153),
            Color32::from_rgb(192, 132, 252),
            Color32::from_rgb(251, 191, 36),
            Color32::from_rgb(248, 113, 113),
        ]
    } else {
        [
            Color32::from_rgb(2, 132, 199),
            Color32::from_rgb(5, 150, 105),
            Color32::from_rgb(124, 58, 237),
            Color32::from_rgb(217, 119, 6),
            Color32::from_rgb(220, 38, 38),
        ]
    };

    for (idx, plane) in planes.iter().enumerate() {
        if plane.normal.len() < 2 {
            continue;
        }
        let (nx, ny, c) = (plane.normal[0], plane.normal[1], plane.offset);
        let col = palette[idx % palette.len()];
        if let Some((p0, p1)) = clip_line_to_square(nx, ny, c, r) {
            let s0 = to_screen(p0[0], p0[1]);
            let s1 = to_screen(p1[0], p1[1]);
            painter.line_segment([s0, s1], Stroke::new(2.2_f32, col));

            let mx = 0.5 * (p0[0] + p1[0]);
            let my = 0.5 * (p0[1] + p1[1]);
            let n_norm = (nx * nx + ny * ny).sqrt().max(1e-9);
            let step = r * 0.14;
            let sm = to_screen(mx, my);
            let sn = to_screen(mx + nx / n_norm * step, my + ny / n_norm * step);
            painter.line_segment([sm, sn], Stroke::new(1.8_f32, col));
            painter.circle_filled(sn, 3.0_f32, col);
            let lbl_x = sn.x.clamp(rect.left() + 6.0, rect.right() - 78.0);
            let lbl_y = (sn.y - 8.0).clamp(rect.top() + 14.0, rect.bottom() - 10.0);
            painter.text(
                Pos2::new(lbl_x, lbl_y),
                Align2::LEFT_CENTER,
                format!("P{idx} ({:+.2})", plane.output_slope),
                FontId::monospace(10.0),
                col,
            );
        }
    }

    let sp = to_screen(probe[0], probe[1]);
    let probe_col = if theme.is_dark { Color32::WHITE } else { Color32::from_rgb(15, 23, 42) };
    painter.circle_stroke(sp, 5.5_f32, Stroke::new(1.5_f32, probe_col));
    painter.circle_filled(sp, 2.0_f32, probe_col);

    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.2_f32, theme.border),
        egui::StrokeKind::Outside,
    );
    painter.text(
        Pos2::new(rect.left() + 6.0, rect.top() + 6.0),
        Align2::LEFT_TOP,
        format!("[-{r:.1}, +{r:.1}]^2  max|y|={max_abs:.2}"),
        FontId::monospace(10.0),
        theme.text_primary,
    );

    let y_val = mlp.forward_one(probe);
    let mut active_units = Vec::new();
    for h in 0..mlp.hidden_dim {
        let base = h * mlp.d_in;
        let pre = mlp.b1[h] + mlp.w1[base] * probe[0] + mlp.w1[base + 1] * probe[1];
        if pre > 0.0 && mlp.w2[h].abs() > 0.0 {
            active_units.push(format!("u{h}:{pre:.2}"));
        }
    }
    ui.horizontal_wrapped(|ui| {
        ui.monospace(format!(
            "Probe ({:+.3}, {:+.3}) -> NN(x) = {:+.4}",
            probe[0], probe[1], y_val
        ));
        ui.separator();
        ui.colored_label(
            theme.text_muted,
            if active_units.is_empty() {
                "Active: none".to_string()
            } else {
                format!("Active: {}", active_units.join(", "))
            },
        );
    });
}

/// Renders the ReLU MLP weight matrix (`W1 | b1 | w2`) filling the available width responsively.
pub fn draw_weight_heatmap(
    ui: &mut egui::Ui,
    mlp: &ReLUMLP,
    affine_units: usize,
    hinge_units: usize,
    max_height: f32,
    theme: VizTheme,
) {
    let mut max_w = 1e-6f64;
    for &v in mlp.w1.iter().chain(&mlp.w2) {
        if v.abs() > max_w {
            max_w = v.abs();
        }
    }

    let row_h = 20.0f32;
    let label_w = 62.0f32;
    let cols = mlp.d_in + 2;
    let avail_w = (ui.available_width() - 8.0).max(220.0);
    let col_w = ((avail_w - label_w) / cols as f32).clamp(44.0, 86.0);
    let total_w = label_w + cols as f32 * col_w;
    let total_h = 20.0 + mlp.hidden_dim as f32 * row_h + 20.0;

    egui::ScrollArea::both()
        .id_salt("weight_heatmap_scroll")
        .max_height(max_height.max(90.0))
        .show(ui, |ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(total_w, total_h), Sense::hover());
            let painter = ui.painter_at(rect);

            for c in 0..mlp.d_in {
                painter.text(
                    Pos2::new(rect.left() + label_w + (c as f32 + 0.5) * col_w, rect.top() + 9.0),
                    Align2::CENTER_CENTER,
                    format!("W1[{c}]"),
                    FontId::monospace(10.0),
                    theme.text_muted,
                );
            }
            painter.text(
                Pos2::new(rect.left() + label_w + (mlp.d_in as f32 + 0.5) * col_w, rect.top() + 9.0),
                Align2::CENTER_CENTER,
                "b1",
                FontId::monospace(10.0),
                theme.text_muted,
            );
            painter.text(
                Pos2::new(rect.left() + label_w + (mlp.d_in as f32 + 1.5) * col_w, rect.top() + 9.0),
                Align2::CENTER_CENTER,
                "w2",
                FontId::monospace(10.0),
                theme.text_muted,
            );

            for r in 0..mlp.hidden_dim {
                let y = rect.top() + 20.0 + r as f32 * row_h;
                let (tag, tag_col) = if r < affine_units {
                    (format!("u{r} AFF"), if theme.is_dark { Color32::from_rgb(96, 165, 250) } else { Color32::from_rgb(37, 99, 235) })
                } else if r < affine_units + hinge_units {
                    (format!("u{r} HNG"), if theme.is_dark { Color32::from_rgb(52, 211, 153) } else { Color32::from_rgb(5, 150, 105) })
                } else {
                    (format!("u{r} DEAD"), if theme.is_dark { Color32::from_rgb(167, 139, 250) } else { Color32::from_rgb(124, 58, 237) })
                };
                painter.text(
                    Pos2::new(rect.left() + 2.0, y + row_h * 0.5),
                    Align2::LEFT_CENTER,
                    tag,
                    FontId::monospace(10.0),
                    tag_col,
                );

                for c in 0..cols {
                    let val = if c < mlp.d_in {
                        mlp.w1[r * mlp.d_in + c]
                    } else if c == mlp.d_in {
                        mlp.b1[r]
                    } else {
                        mlp.w2[r]
                    };
                    let norm = if c == mlp.d_in && val <= -40.0 {
                        -1.0
                    } else {
                        (val / max_w) as f32
                    };
                    let cell = Rect::from_min_size(
                        Pos2::new(rect.left() + label_w + c as f32 * col_w + 1.0, y + 1.0),
                        Vec2::new(col_w - 2.0, row_h - 2.0),
                    );
                    let fill = if r >= affine_units + hinge_units && val == 0.0 {
                        if theme.is_dark { Color32::from_rgb(30, 27, 50) } else { Color32::from_rgb(237, 233, 254) }
                    } else {
                        diverging_color(norm, theme.is_dark)
                    };
                    let val_fg = if theme.is_dark || norm.abs() > 0.45 {
                        Color32::WHITE
                    } else {
                        Color32::from_rgb(15, 23, 42)
                    };
                    painter.rect_filled(cell, CornerRadius::same(3), fill);
                    painter.text(
                        cell.center(),
                        Align2::CENTER_CENTER,
                        format!("{val:+.2}"),
                        FontId::monospace(9.8),
                        val_fg,
                    );
                }
            }
            painter.text(
                Pos2::new(rect.left() + 2.0, rect.bottom() - 9.0),
                Align2::LEFT_CENTER,
                format!("Output bias b2 = {:+.4}  (params = {})", mlp.b2, mlp.total_params()),
                FontId::monospace(10.0),
                theme.text_muted,
            );
        });
}

/// Renders the S0 `.opir` static-shape Tensor DAG auto-fitted inside the exact target size (zero clipping!).
pub fn draw_opir_dag(ui: &mut egui::Ui, opir: &OpirDocument, target_height: f32, theme: VizTheme) {
    let mut depth: HashMap<String, usize> = HashMap::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    for node in &opir.nodes {
        let deps: Vec<String> = match &node.kind {
            OpirNodeKind::Input | OpirNodeKind::Param { .. } => Vec::new(),
            OpirNodeKind::MatMul { lhs, rhs } | OpirNodeKind::Add { lhs, rhs } => {
                vec![lhs.clone(), rhs.clone()]
            }
            OpirNodeKind::ReLU { src } => vec![src.clone()],
        };
        let d = deps
            .iter()
            .filter_map(|p| depth.get(p).copied())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        depth.insert(node.id.clone(), d);
        for p in deps {
            edges.push((p, node.id.clone()));
        }
    }

    let max_d = depth.values().copied().max().unwrap_or(0);
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); max_d + 1];
    for (idx, node) in opir.nodes.iter().enumerate() {
        cols[depth[&node.id]].push(idx);
    }
    let max_rows = cols.iter().map(|c| c.len()).max().unwrap_or(1);

    let avail_w = ui.available_width().max(220.0);
    let avail_h = target_height.max(130.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, avail_h), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), theme.canvas_bg);
    painter.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, theme.border), egui::StrokeKind::Outside);

    // Auto-fit column widths and row heights to the exact rectangle so ALL nodes always fit cleanly!
    let pad_x = 10.0f32;
    let pad_y = 10.0f32;
    let n_cols = (max_d + 1) as f32;
    let col_step = (rect.width() - pad_x * 2.0) / n_cols;
    let box_w = (col_step * 0.80).clamp(44.0, 108.0);
    let row_step = (rect.height() - pad_y * 2.0) / max_rows as f32;
    let box_h = (row_step * 0.78).clamp(20.0, 34.0);
    let font_sz = (box_h * 0.30).clamp(7.5, 10.0);

    let mut centers: HashMap<String, Rect> = HashMap::new();
    for (c_idx, col) in cols.iter().enumerate() {
        let cx = rect.left() + pad_x + (c_idx as f32 + 0.5) * col_step;
        let col_total_h = col.len() as f32 * row_step;
        let y_start = rect.top() + (rect.height() - col_total_h) * 0.5;
        for (r_idx, &n_idx) in col.iter().enumerate() {
            let node = &opir.nodes[n_idx];
            let cy = y_start + (r_idx as f32 + 0.5) * row_step;
            let r_box = Rect::from_center_size(Pos2::new(cx, cy), Vec2::new(box_w, box_h));
            centers.insert(node.id.clone(), r_box);
        }
    }

    let edge_col = if theme.is_dark {
        Color32::from_rgb(100, 116, 139)
    } else {
        Color32::from_rgb(148, 163, 184)
    };
    let es = Stroke::new(1.2_f32, edge_col);
    for (src, dst) in &edges {
        if let (Some(rs), Some(rd)) = (centers.get(src), centers.get(dst)) {
            let p0 = Pos2::new(rs.right(), rs.center().y);
            let p1 = Pos2::new(rd.left(), rd.center().y);
            let mid_x = 0.5 * (p0.x + p1.x);
            painter.line_segment([p0, Pos2::new(mid_x, p0.y)], es);
            painter.line_segment([Pos2::new(mid_x, p0.y), Pos2::new(mid_x, p1.y)], es);
            painter.line_segment([Pos2::new(mid_x, p1.y), p1], es);
        }
    }

    for node in &opir.nodes {
        let r_box = centers[&node.id];
        let (kind_lbl, fill, border) = if theme.is_dark {
            match &node.kind {
                OpirNodeKind::Input => ("IN", Color32::from_rgb(23, 37, 84), Color32::from_rgb(96, 165, 250)),
                OpirNodeKind::Param { .. } => ("PRM", Color32::from_rgb(30, 27, 56), Color32::from_rgb(167, 139, 250)),
                OpirNodeKind::MatMul { .. } => ("MM", Color32::from_rgb(20, 48, 42), Color32::from_rgb(52, 211, 153)),
                OpirNodeKind::Add { .. } => ("ADD", Color32::from_rgb(46, 36, 18), Color32::from_rgb(251, 191, 36)),
                OpirNodeKind::ReLU { .. } => ("RELU", Color32::from_rgb(56, 22, 34), Color32::from_rgb(248, 113, 113)),
            }
        } else {
            match &node.kind {
                OpirNodeKind::Input => ("IN", Color32::from_rgb(219, 234, 254), Color32::from_rgb(37, 99, 235)),
                OpirNodeKind::Param { .. } => ("PRM", Color32::from_rgb(237, 233, 254), Color32::from_rgb(124, 58, 237)),
                OpirNodeKind::MatMul { .. } => ("MM", Color32::from_rgb(209, 250, 229), Color32::from_rgb(5, 150, 105)),
                OpirNodeKind::Add { .. } => ("ADD", Color32::from_rgb(254, 243, 199), Color32::from_rgb(217, 119, 6)),
                OpirNodeKind::ReLU { .. } => ("RELU", Color32::from_rgb(254, 226, 226), Color32::from_rgb(220, 38, 38)),
            }
        };
        painter.rect_filled(r_box, CornerRadius::same(5), fill);
        painter.rect_stroke(r_box, CornerRadius::same(5), Stroke::new(1.1_f32, border), egui::StrokeKind::Outside);
        painter.text(
            Pos2::new(r_box.center().x, r_box.top() + box_h * 0.34),
            Align2::CENTER_CENTER,
            format!("{} ({kind_lbl})", node.id),
            FontId::monospace(font_sz),
            theme.text_primary,
        );
        if box_h >= 24.0 {
            painter.text(
                Pos2::new(r_box.center().x, r_box.bottom() - box_h * 0.28),
                Align2::CENTER_CENTER,
                format!("{:?}", node.shape),
                FontId::monospace((font_sz - 0.8).max(7.0)),
                border,
            );
        }
    }
}

/// Renders the interactive 89M NABI 12-Layer Transformer Circuit Map scaled cleanly to the window width.
pub fn draw_nabi_circuit_map(
    ui: &mut egui::Ui,
    entry: &NabiBundleEntry,
    selected_pipeline_idx: Option<usize>,
    live_fired_symbols: &HashSet<String>,
    theme: VizTheme,
) {
    let n_layers = entry.manifest.model_config.n_layers;
    let base_heads = entry.manifest.model_config.n_heads;
    let base_d_ff = entry.effective_layer_d_ff.iter().copied().min().unwrap_or(3072);

    let latch_heads = entry
        .manifest
        .skill_manifest_meta
        .as_ref()
        .map(|m| m.nabi_latch_heads.as_slice())
        .unwrap_or(&[]);

    let mut watch_layers: HashSet<usize> = HashSet::new();
    let mut clock_layers: HashSet<usize> = HashSet::new();
    let mut latch_layers: HashSet<usize> = HashSet::new();
    for lh in latch_heads {
        if let Some(w) = lh.watch_layer {
            watch_layers.insert(w);
        }
        if let Some(c) = lh.clock_layer {
            clock_layers.insert(c);
        }
        latch_layers.insert(lh.latch_layer);
    }

    let selected_pp = selected_pipeline_idx.and_then(|i| entry.manifest.linked_pipelines.get(i));

    let avail_w = ui.available_width().max(400.0);
    let gap = 8.0f32;
    let col_w = ((avail_w - 24.0 - gap * (n_layers.saturating_sub(1)) as f32) / n_layers as f32)
        .clamp(62.0, 108.0);
    let total_w = (n_layers as f32 * col_w + (n_layers.saturating_sub(1)) as f32 * gap + 24.0).max(avail_w);
    let total_h = 286.0f32;

    egui::ScrollArea::horizontal().id_salt("nabi_map_hscroll").show(ui, |ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(total_w, total_h), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(8), theme.canvas_bg);
        painter.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, theme.border), egui::StrokeKind::Outside);

        let content_w = n_layers as f32 * col_w + (n_layers.saturating_sub(1)) as f32 * gap;
        let x_offset = rect.left() + ((rect.width() - content_w) * 0.5).max(12.0);

        let mut attn_centers: Vec<Pos2> = Vec::with_capacity(n_layers);
        let mut ffn_centers: Vec<Pos2> = Vec::with_capacity(n_layers);

        for li in 0..n_layers {
            let x = x_offset + li as f32 * (col_w + gap);
            let l_rect = Rect::from_min_size(Pos2::new(x, rect.top() + 30.0), Vec2::new(col_w, 214.0));

            let nh = entry.effective_layer_n_heads[li];
            let dff = entry.effective_layer_d_ff[li];
            let extra_h = nh.saturating_sub(base_heads);
            let extra_ff = dff.saturating_sub(base_d_ff);

            let is_hot_layer = selected_pp.is_some_and(|pp| {
                pp.detector_layer == li
                    || pp.multiturn_detector_layer == Some(li)
                    || pp.generator_layer == li
                    || pp.latch_layer == Some(li)
                    || watch_layers.contains(&li)
                    || clock_layers.contains(&li)
            });

            let border_col = if is_hot_layer {
                if theme.is_dark { Color32::from_rgb(167, 139, 250) } else { Color32::from_rgb(124, 58, 237) }
            } else {
                theme.border
            };

            painter.rect_filled(l_rect, CornerRadius::same(6), theme.surface_bg);
            painter.rect_stroke(l_rect, CornerRadius::same(6), Stroke::new(1.3_f32, border_col), egui::StrokeKind::Outside);

            painter.text(
                Pos2::new(l_rect.center().x, l_rect.top() - 11.0),
                Align2::CENTER_CENTER,
                format!("L{li}"),
                FontId::monospace(11.5),
                if is_hot_layer { theme.text_primary } else { theme.text_muted },
            );

            let attn_rect = Rect::from_min_size(
                Pos2::new(l_rect.left() + 5.0, l_rect.top() + 7.0),
                Vec2::new(col_w - 10.0, 88.0),
            );
            attn_centers.push(attn_rect.center());
            let (attn_fill, attn_border, role_tag) = if latch_layers.contains(&li) {
                (
                    if theme.is_dark { Color32::from_rgb(56, 28, 86) } else { Color32::from_rgb(243, 232, 255) },
                    if theme.is_dark { Color32::from_rgb(192, 132, 252) } else { Color32::from_rgb(126, 34, 206) },
                    format!("LATCH +{extra_h}H"),
                )
            } else if clock_layers.contains(&li) {
                (
                    if theme.is_dark { Color32::from_rgb(66, 46, 16) } else { Color32::from_rgb(254, 243, 199) },
                    if theme.is_dark { Color32::from_rgb(251, 191, 36) } else { Color32::from_rgb(180, 83, 9) },
                    format!("CLOCK +{extra_h}H"),
                )
            } else if watch_layers.contains(&li) {
                (
                    if theme.is_dark { Color32::from_rgb(18, 54, 72) } else { Color32::from_rgb(224, 242, 254) },
                    if theme.is_dark { Color32::from_rgb(56, 189, 248) } else { Color32::from_rgb(3, 105, 161) },
                    format!("WATCH +{extra_h}H"),
                )
            } else {
                (theme.canvas_bg, theme.border, format!("Attn {nh}H"))
            };
            painter.rect_filled(attn_rect, CornerRadius::same(5), attn_fill);
            painter.rect_stroke(attn_rect, CornerRadius::same(5), Stroke::new(1.1_f32, attn_border), egui::StrokeKind::Outside);
            painter.text(
                Pos2::new(attn_rect.center().x, attn_rect.top() + 18.0),
                Align2::CENTER_CENTER,
                role_tag,
                FontId::monospace(9.0),
                attn_border,
            );
            painter.text(
                Pos2::new(attn_rect.center().x, attn_rect.bottom() - 20.0),
                Align2::CENTER_CENTER,
                format!("H={nh}"),
                FontId::monospace(10.0),
                theme.text_primary,
            );

            let ffn_rect = Rect::from_min_size(
                Pos2::new(l_rect.left() + 5.0, l_rect.top() + 108.0),
                Vec2::new(col_w - 10.0, 98.0),
            );
            ffn_centers.push(ffn_rect.center());
            let mut ffn_tag = format!("FFN\n{dff}");
            let (ffn_fill, ffn_border) = if selected_pp.is_some_and(|pp| pp.generator_layer == li) {
                ffn_tag = format!("GEN\n{dff}\n(+{extra_ff})");
                (
                    if theme.is_dark { Color32::from_rgb(18, 60, 48) } else { Color32::from_rgb(209, 250, 229) },
                    if theme.is_dark { Color32::from_rgb(52, 211, 153) } else { Color32::from_rgb(4, 120, 87) },
                )
            } else if selected_pp.is_some_and(|pp| pp.detector_layer == li) {
                ffn_tag = format!("DET\n{dff}\n(+{extra_ff})");
                (
                    if theme.is_dark { Color32::from_rgb(22, 48, 84) } else { Color32::from_rgb(219, 234, 254) },
                    if theme.is_dark { Color32::from_rgb(96, 165, 250) } else { Color32::from_rgb(29, 78, 216) },
                )
            } else if selected_pp.is_some_and(|pp| pp.multiturn_detector_layer == Some(li)) {
                ffn_tag = format!("MT-DET\n{dff}\n(+{extra_ff})");
                (
                    if theme.is_dark { Color32::from_rgb(22, 48, 84) } else { Color32::from_rgb(224, 242, 254) },
                    if theme.is_dark { Color32::from_rgb(56, 189, 248) } else { Color32::from_rgb(3, 105, 161) },
                )
            } else if extra_ff > 0 {
                ffn_tag = format!("POOL\n{dff}\n(+{extra_ff})");
                (
                    if theme.is_dark { Color32::from_rgb(34, 38, 58) } else { Color32::from_rgb(241, 245, 249) },
                    theme.text_muted,
                )
            } else {
                (theme.canvas_bg, theme.border)
            };
            painter.rect_filled(ffn_rect, CornerRadius::same(5), ffn_fill);
            painter.rect_stroke(ffn_rect, CornerRadius::same(5), Stroke::new(1.1_f32, ffn_border), egui::StrokeKind::Outside);
            painter.text(
                ffn_rect.center(),
                Align2::CENTER_CENTER,
                ffn_tag,
                FontId::monospace(9.2),
                ffn_border,
            );
        }

        if let Some(pp) = selected_pp {
            let is_live_fired = live_fired_symbols.contains(&pp.symbol);
            let wire_col = if is_live_fired {
                if theme.is_dark { Color32::from_rgb(52, 211, 153) } else { Color32::from_rgb(5, 150, 105) }
            } else if theme.is_dark {
                Color32::from_rgb(192, 132, 252)
            } else {
                Color32::from_rgb(124, 58, 237)
            };
            let mut hops: Vec<Pos2> = Vec::new();
            if let Some(mt) = pp.multiturn_detector_layer {
                if mt < n_layers {
                    hops.push(ffn_centers[mt]);
                }
            }
            if pp.detector_layer < n_layers {
                hops.push(ffn_centers[pp.detector_layer]);
            }
            for lh in latch_heads {
                if let Some(wl) = lh.watch_layer {
                    if wl < n_layers {
                        hops.push(attn_centers[wl]);
                    }
                }
                if let Some(cl) = lh.clock_layer {
                    if cl < n_layers {
                        hops.push(attn_centers[cl]);
                    }
                }
                if lh.latch_layer < n_layers {
                    hops.push(attn_centers[lh.latch_layer]);
                }
            }
            if pp.generator_layer < n_layers {
                hops.push(ffn_centers[pp.generator_layer]);
            }

            for pair in hops.windows(2) {
                painter.line_segment([pair[0], pair[1]], Stroke::new(2.8_f32, wire_col));
                painter.circle_filled(pair[1], 4.2_f32, wire_col);
            }
            if let Some(&first) = hops.first() {
                painter.circle_filled(first, 4.5_f32, wire_col);
            }

            let status_txt = if is_live_fired {
                format!(
                    "LIVE FIRED BUS: {} (Det: {} lanes, Gen: {} lanes)",
                    pp.symbol, pp.detector_lanes.len(), pp.generator_lanes.len()
                )
            } else {
                format!(
                    "Selected Pipeline: {} (Det L{}: {} lanes -> Gen L{}: {} lanes)",
                    pp.symbol, pp.detector_layer, pp.detector_lanes.len(), pp.generator_layer, pp.generator_lanes.len()
                )
            };
            painter.text(
                Pos2::new(rect.left() + 14.0, rect.bottom() - 16.0),
                Align2::LEFT_CENTER,
                status_txt,
                FontId::monospace(10.5),
                wire_col,
            );
        }
    });
}
