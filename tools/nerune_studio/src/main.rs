//! Nerune Studio — Cross-Platform Pure Rust Native Desktop IDE & Visualizer.
//!
//! Workspaces:
//!   1. `Source ⇄ 3-Tier IR ⇄ NN`: Live Cerune `.ceru` / S2 `.arir` / S1 `.ciir` -> S0 `.opir`
//!      -> ReLU MLP -> Reverse `.ceru` bidirectional compiler + 2D CPWL Geometry + Weight Heatmap + DAG.
//!   2. `Neural Linker (T67)`: 2-module `.ciir` linking with Theorem T67 analytic l1-Farkas verification.
//!   3. `89M NABI Circuit Map`: Interactive 12-layer Transformer head/FFN pool & skill bus visualizer
//!      plus pure-Rust SHA-256 & NABI invariant auditing (`verify_tiny_chat_bundle_dir`).
//!   4. `Chat & Live X-Ray`: Interactive chat bridged to local `FastF32CausalLM` with live Latch
//!      attention inspection and automatic highlighting on the Tab 3 NABI Circuit Map.

mod engine;
mod fonts;
mod viz;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use eframe::egui::{self, Color32, FontId, RichText, TextEdit, Vec2};
use nerune_bidir_exp::nabi_bundle::NabiBundleAuditReport;
use nerune_bidir_exp::neural_linker::ConflictPolicy;

use crate::engine::{
    CERUNE_PRESETS, CompilePipelineSnapshot, DEFAULT_CIIR_A, DEFAULT_CIIR_B_DISJOINT,
    DEFAULT_CIIR_B_OVERLAP, LinkerWorkspaceSnapshot, NabiBundleEntry, NativeChatResponse,
    compile_arir_pipeline, compile_cerune_pipeline, compile_ciir_pipeline, detect_repo_root,
    discover_nabi_bundles, link_two_ciir_modules, run_native_chat_turn, run_rust_bundle_audit,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkspaceTab {
    BidirectionalIde,
    NeuralLinker,
    NabiCircuitMap,
    LiveChatXray,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IrViewTab {
    ArirS2,
    CiirS1,
    OpirS0,
    ReverseCerune,
}

#[derive(Debug, Clone)]
struct ChatBubble {
    user: String,
    response: Result<NativeChatResponse, String>,
}

struct NeruneStudioApp {
    repo_root: PathBuf,
    font_status: String,
    active_tab: WorkspaceTab,

    // --- Tab 1: Bidirectional Source <-> 3-Tier IR <-> NN IDE ---
    selected_preset: usize,
    cerune_source: String,
    fn_name: String,
    symbol_name: String,
    domain_radius: f64,
    reserved_dead_lanes: usize,
    memory_budget_bytes: usize,
    ir_view_tab: IrViewTab,
    editable_arir: String,
    editable_ciir: String,
    compile_result: Result<CompilePipelineSnapshot, String>,
    probe_2d: [f64; 2],

    // --- Tab 2: Neural Linker (T67) ---
    linker_ciir_a: String,
    linker_ciir_b: String,
    linker_policy: ConflictPolicy,
    linker_radius: f64,
    linker_result: Result<LinkerWorkspaceSnapshot, String>,
    linker_probe_2d: [f64; 2],

    // --- Tab 3: 89M NABI Circuit Map ---
    nabi_bundles: Vec<NabiBundleEntry>,
    selected_bundle_idx: usize,
    selected_pipeline_idx: Option<usize>,
    audit_rx: Option<(usize, Receiver<Result<NabiBundleAuditReport, String>>)>,

    // --- Tab 4: Live Chat & NABI X-Ray ---
    chat_input: String,
    chat_multi_turn: bool,
    chat_max_tokens: usize,
    chat_bubbles: Vec<ChatBubble>,
    chat_rx: Option<(String, Receiver<Result<NativeChatResponse, String>>)>,
    live_fired_symbols: HashSet<String>,
}

impl NeruneStudioApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let font_path = fonts::configure_cjk_fonts(&cc.egui_ctx);
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(11, 15, 23);
        visuals.window_fill = Color32::from_rgb(18, 24, 38);
        visuals.extreme_bg_color = Color32::from_rgb(8, 12, 20);
        cc.egui_ctx.set_visuals(visuals);

        let repo_root = detect_repo_root();
        let p0 = &CERUNE_PRESETS[0];
        let compile_result = compile_cerune_pipeline(
            p0.symbol,
            p0.source,
            p0.fn_name,
            p0.domain_radius,
            2,
            8192,
        );
        let (editable_arir, editable_ciir) = match &compile_result {
            Ok(s) => (s.arir_text.clone(), s.ciir_text.clone()),
            Err(_) => (String::new(), String::new()),
        };

        let linker_result = link_two_ciir_modules(
            DEFAULT_CIIR_A,
            DEFAULT_CIIR_B_DISJOINT,
            ConflictPolicy::RequireAnalyticDisjoint,
            1.0,
            2,
        );

        let models_dir = repo_root.join("artifacts").join("models");
        let nabi_bundles = discover_nabi_bundles(&models_dir);
        let selected_pipeline_idx = nabi_bundles
            .first()
            .and_then(|b| (!b.manifest.linked_pipelines.is_empty()).then_some(0));

        Self {
            repo_root,
            font_status: font_path.unwrap_or_else(|| "default ASCII font".to_string()),
            active_tab: WorkspaceTab::BidirectionalIde,
            selected_preset: 0,
            cerune_source: p0.source.to_string(),
            fn_name: p0.fn_name.to_string(),
            symbol_name: p0.symbol.to_string(),
            domain_radius: p0.domain_radius,
            reserved_dead_lanes: 2,
            memory_budget_bytes: 8192,
            ir_view_tab: IrViewTab::ArirS2,
            editable_arir,
            editable_ciir,
            compile_result,
            probe_2d: [0.0, 0.0],
            linker_ciir_a: DEFAULT_CIIR_A.to_string(),
            linker_ciir_b: DEFAULT_CIIR_B_DISJOINT.to_string(),
            linker_policy: ConflictPolicy::RequireAnalyticDisjoint,
            linker_radius: 1.0,
            linker_result,
            linker_probe_2d: [0.0, 0.0],
            nabi_bundles,
            selected_bundle_idx: 0,
            selected_pipeline_idx,
            audit_rx: None,
            chat_input: String::new(),
            chat_multi_turn: false,
            chat_max_tokens: 48,
            chat_bubbles: Vec::new(),
            chat_rx: None,
            live_fired_symbols: HashSet::new(),
        }
    }

    fn trigger_compile_from_cerune(&mut self) {
        self.compile_result = compile_cerune_pipeline(
            &self.symbol_name,
            &self.cerune_source,
            &self.fn_name,
            self.domain_radius,
            self.reserved_dead_lanes,
            self.memory_budget_bytes,
        );
        if let Ok(s) = &self.compile_result {
            self.editable_arir = s.arir_text.clone();
            self.editable_ciir = s.ciir_text.clone();
        }
    }

    fn trigger_compile_from_arir(&mut self) {
        self.compile_result = compile_arir_pipeline(
            &self.editable_arir,
            self.reserved_dead_lanes,
            self.memory_budget_bytes,
        );
        if let Ok(s) = &self.compile_result {
            self.editable_ciir = s.ciir_text.clone();
        }
    }

    fn trigger_compile_from_ciir(&mut self) {
        self.compile_result = compile_ciir_pipeline(
            &self.editable_ciir,
            self.reserved_dead_lanes,
            self.memory_budget_bytes,
        );
        if let Ok(s) = &self.compile_result {
            self.editable_arir = s.arir_text.clone();
        }
    }

    fn trigger_link(&mut self) {
        self.linker_result = link_two_ciir_modules(
            &self.linker_ciir_a,
            &self.linker_ciir_b,
            self.linker_policy,
            self.linker_radius,
            2,
        );
    }

    fn start_bundle_audit(&mut self, idx: usize) {
        if let Some(entry) = self.nabi_bundles.get(idx) {
            let dir = entry.dir.clone();
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                let _ = tx.send(run_rust_bundle_audit(&dir));
            });
            self.audit_rx = Some((idx, rx));
        }
    }

    fn send_chat_prompt(&mut self, prompt_text: String) {
        if prompt_text.trim().is_empty() || self.chat_rx.is_some() {
            return;
        }
        let Some(bundle) = self.nabi_bundles.get(self.selected_bundle_idx) else {
            return;
        };
        let bundle_name = bundle.name.clone();
        let repo_root = self.repo_root.clone();
        let multi_turn = self.chat_multi_turn;
        let max_tok = self.chat_max_tokens;
        let hist: Vec<(String, String)> = self
            .chat_bubbles
            .iter()
            .filter_map(|b| {
                b.response
                    .as_ref()
                    .ok()
                    .map(|r| (b.user.clone(), r.decoded_text.clone()))
            })
            .collect();
        let msg_clone = prompt_text.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let res = run_native_chat_turn(
                &repo_root,
                &bundle_name,
                &msg_clone,
                &hist,
                multi_turn,
                max_tok,
            );
            let _ = tx.send(res);
        });
        self.chat_rx = Some((prompt_text, rx));
    }

    fn poll_background_jobs(&mut self, ctx: &egui::Context) {
        if let Some((idx, rx)) = &self.audit_rx {
            if let Ok(res) = rx.try_recv() {
                if let Some(entry) = self.nabi_bundles.get_mut(*idx) {
                    entry.audit_report = Some(res);
                }
                self.audit_rx = None;
            } else {
                ctx.request_repaint();
            }
        }
        if let Some((user_msg, rx)) = &self.chat_rx {
            if let Ok(res) = rx.try_recv() {
                if let Ok(ok_r) = &res {
                    self.live_fired_symbols = ok_r
                        .telemetry
                        .fired_skills
                        .iter()
                        .map(|s| s.symbol.clone())
                        .collect();
                    // Auto-select first fired skill on Tab 3 Circuit Map!
                    if let Some(first_sym) = ok_r.telemetry.fired_skills.first().map(|s| &s.symbol) {
                        if let Some(b) = self.nabi_bundles.get(self.selected_bundle_idx) {
                            if let Some(pos) = b
                                .manifest
                                .linked_pipelines
                                .iter()
                                .position(|p| &p.symbol == first_sym)
                            {
                                self.selected_pipeline_idx = Some(pos);
                            }
                        }
                    }
                }
                let u = user_msg.clone();
                self.chat_bubbles.push(ChatBubble { user: u, response: res });
                self.chat_rx = None;
            } else {
                ctx.request_repaint();
            }
        }
    }

    fn ui_bidirectional_ide(&mut self, ui: &mut egui::Ui) {
        // Top toolbar
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("プリセット:").strong());
            for (idx, p) in CERUNE_PRESETS.iter().enumerate() {
                if ui.selectable_label(self.selected_preset == idx, p.name).clicked() {
                    self.selected_preset = idx;
                    self.cerune_source = p.source.to_string();
                    self.fn_name = p.fn_name.to_string();
                    self.symbol_name = p.symbol.to_string();
                    self.domain_radius = p.domain_radius;
                    self.trigger_compile_from_cerune();
                }
            }
            ui.separator();
            ui.label("fn:");
            ui.add(TextEdit::singleline(&mut self.fn_name).desired_width(110.0));
            ui.label("R:");
            ui.add(egui::DragValue::new(&mut self.domain_radius).speed(0.05).range(0.2..=5.0));
            ui.label("Dead:");
            ui.add(egui::DragValue::new(&mut self.reserved_dead_lanes).range(0..=8));
            if ui
                .button(RichText::new("▶ コンパイル & 3層検証 (Ctrl+Enter)").color(Color32::from_rgb(52, 211, 153)).strong())
                .clicked()
            {
                self.trigger_compile_from_cerune();
            }
        });
        ui.separator();

        // 3-Column IDE Layout
        let avail_w = ui.available_width();
        let col_w = ((avail_w - 24.0) / 3.0).max(260.0);
        ui.columns(3, |cols| {
            // --- COLUMN 1: Cerune Source Editor ---
            cols[0].heading("1. Cerune Source (.ceru)");
            egui::ScrollArea::vertical().id_salt("src_scroll").max_height(320.0).show(&mut cols[0], |ui| {
                ui.add(
                    TextEdit::multiline(&mut self.cerune_source)
                        .font(FontId::monospace(12.5))
                        .code_editor()
                        .desired_width(col_w - 16.0)
                        .desired_rows(16),
                );
            });
            cols[0].add_space(6.0);
            match &self.compile_result {
                Ok(snap) => {
                    cols[0].group(|ui| {
                        ui.label(RichText::new("✓ コンパイル & 3 階層等価検証 PASS").color(Color32::from_rgb(52, 211, 153)).strong());
                        ui.monospace(format!("Compile time:      {} µs (in-process Rust)", snap.compile_elapsed_us));
                        ui.monospace(format!("S2(.arir) vs S1:   {:.2e}", snap.parity.max_diff_arir_vs_ciir));
                        ui.monospace(format!("S1(.ciir) vs S0:   {:.2e}", snap.parity.max_diff_ciir_vs_opir));
                        ui.monospace(format!("Reverse NN->IR:    {:.2e}", snap.reverse_max_abs_diff));
                        ui.monospace(format!(
                            "S0 Memory:         {} B / {} B",
                            snap.parity.opir_memory_bytes, snap.parity.opir_memory_budget_bytes
                        ));
                        ui.monospace(format!(
                            "IR Summary:        S2 {} rules -> S1 {} planes -> Rev {} planes",
                            snap.arir.rules.len(),
                            snap.ciir.planes.len(),
                            snap.extracted_ir.planes.len()
                        ));
                        ui.monospace(format!(
                            "Hidden Units:      {} (AFF {} + HNG {} + DEAD {})",
                            snap.mlp.hidden_dim, snap.affine_units, snap.hinge_units, snap.reserved_dead_units
                        ));
                    });
                }
                Err(err) => {
                    cols[0].group(|ui| {
                        ui.colored_label(Color32::from_rgb(248, 113, 113), format!("✗ Error:\n{err}"));
                    });
                }
            }

            // --- COLUMN 2: 3-Tier IR & Reverse Source ---
            cols[1].heading("2. 3-Tier IR (S2 / S1 / S0) & 逆抽出");
            cols[1].horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ArirS2, "S2 .arir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::CiirS1, "S1 .ciir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::OpirS0, "S0 .opir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ReverseCerune, "逆コンパイル .ceru");
            });
            match self.ir_view_tab {
                IrViewTab::ArirS2 => {
                    if cols[1].button("S2 .arir から再コンパイル").clicked() {
                        self.trigger_compile_from_arir();
                    }
                    egui::ScrollArea::vertical().id_salt("arir_scroll").max_height(260.0).show(&mut cols[1], |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.editable_arir)
                                .font(FontId::monospace(11.5))
                                .code_editor()
                                .desired_width(col_w - 16.0)
                                .desired_rows(14),
                        );
                    });
                }
                IrViewTab::CiirS1 => {
                    if cols[1].button("S1 .ciir からリフト & 再コンパイル").clicked() {
                        self.trigger_compile_from_ciir();
                    }
                    egui::ScrollArea::vertical().id_salt("ciir_scroll").max_height(260.0).show(&mut cols[1], |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.editable_ciir)
                                .font(FontId::monospace(11.5))
                                .code_editor()
                                .desired_width(col_w - 16.0)
                                .desired_rows(14),
                        );
                    });
                }
                IrViewTab::OpirS0 => {
                    if let Ok(snap) = &self.compile_result {
                        let mut txt = snap.opir_text.clone();
                        egui::ScrollArea::vertical().id_salt("opir_scroll").max_height(260.0).show(&mut cols[1], |ui| {
                            ui.add(
                                TextEdit::multiline(&mut txt)
                                    .font(FontId::monospace(11.0))
                                    .interactive(false)
                                    .desired_width(col_w - 16.0),
                            );
                        });
                    }
                }
                IrViewTab::ReverseCerune => {
                    if let Ok(snap) = &self.compile_result {
                        let mut txt = snap.reconstructed_cerune.clone();
                        egui::ScrollArea::vertical().id_salt("rev_scroll").max_height(260.0).show(&mut cols[1], |ui| {
                            ui.add(
                                TextEdit::multiline(&mut txt)
                                    .font(FontId::monospace(11.5))
                                    .interactive(false)
                                    .desired_width(col_w - 16.0),
                            );
                        });
                    }
                }
            }
            cols[1].add_space(6.0);
            if let Ok(snap) = &self.compile_result {
                cols[1].label(RichText::new("S0 .opir Tensor DAG").strong());
                viz::draw_opir_dag(&mut cols[1], &snap.opir);
            }

            // --- COLUMN 3: 2D CPWL Geometry + Weight Heatmap ---
            cols[2].heading("3. Model Geometry & Weights");
            if let Ok(snap) = &self.compile_result {
                let side = (col_w - 20.0).clamp(220.0, 320.0);
                viz::draw_cpwl_2d_canvas(
                    &mut cols[2],
                    &snap.mlp,
                    &snap.ciir.planes,
                    snap.ciir.domain_radius,
                    &mut self.probe_2d,
                    Vec2::new(side, side),
                );
                cols[2].add_space(6.0);
                cols[2].label(RichText::new("ReLU MLP Weights (W1 | b1 | w2)").strong());
                viz::draw_weight_heatmap(
                    &mut cols[2],
                    &snap.mlp,
                    snap.affine_units,
                    snap.hinge_units,
                );
            }
        });
    }

    fn ui_neural_linker(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Neural Linker プリセット:").strong());
            if ui.button("T67 非干渉ペア (high_x0 + low_x0)").clicked() {
                self.linker_ciir_a = DEFAULT_CIIR_A.to_string();
                self.linker_ciir_b = DEFAULT_CIIR_B_DISJOINT.to_string();
                self.linker_policy = ConflictPolicy::RequireAnalyticDisjoint;
                self.trigger_link();
            }
            if ui.button("衝突デモ (high_x0 + overlap_diag)").clicked() {
                self.linker_ciir_a = DEFAULT_CIIR_A.to_string();
                self.linker_ciir_b = DEFAULT_CIIR_B_OVERLAP.to_string();
                self.linker_policy = ConflictPolicy::RequireAnalyticDisjoint;
                self.trigger_link();
            }
            ui.separator();
            ui.label("ポリシー:");
            if ui.selectable_label(self.linker_policy == ConflictPolicy::RequireAnalyticDisjoint, "T67 AnalyticDisjoint").clicked() {
                self.linker_policy = ConflictPolicy::RequireAnalyticDisjoint;
                self.trigger_link();
            }
            if ui.selectable_label(self.linker_policy == ConflictPolicy::RejectOverlap, "RejectOverlap").clicked() {
                self.linker_policy = ConflictPolicy::RejectOverlap;
                self.trigger_link();
            }
            if ui.selectable_label(self.linker_policy == ConflictPolicy::AllowAdditive, "AllowAdditive").clicked() {
                self.linker_policy = ConflictPolicy::AllowAdditive;
                self.trigger_link();
            }
            if ui.button(RichText::new("▶ リンク実行").color(Color32::from_rgb(52, 211, 153)).strong()).clicked() {
                self.trigger_link();
            }
        });
        ui.separator();

        ui.columns(2, |cols| {
            cols[0].label(RichText::new("Object A (.ciir)").strong());
            cols[0].add(
                TextEdit::multiline(&mut self.linker_ciir_a)
                    .font(FontId::monospace(11.5))
                    .code_editor()
                    .desired_rows(9)
                    .desired_width(f32::INFINITY),
            );
            cols[0].add_space(6.0);
            cols[0].label(RichText::new("Object B (.ciir)").strong());
            cols[0].add(
                TextEdit::multiline(&mut self.linker_ciir_b)
                    .font(FontId::monospace(11.5))
                    .code_editor()
                    .desired_rows(9)
                    .desired_width(f32::INFINITY),
            );

            cols[1].heading("リンク検証 & 合成ジオメトリ");
            match &self.linker_result {
                Ok(snap) => {
                    let farkas_col = if snap.farkas_disjoint {
                        Color32::from_rgb(52, 211, 153)
                    } else {
                        Color32::from_rgb(251, 191, 36)
                    };
                    cols[1].colored_label(
                        farkas_col,
                        if snap.farkas_disjoint {
                            "✓ Theorem T67 Analytic l1-Farkas Certificate: E_A ∩ E_B = ∅ (全入力空間で衝突不能)"
                        } else {
                            "⚠ Theorem T67 Farkas 証明書なし（発火領域が重なる可能性あり）"
                        },
                    );
                    cols[1].add_space(6.0);
                    match &snap.link_result {
                        Ok(res) => {
                            cols[1].colored_label(
                                Color32::from_rgb(52, 211, 153),
                                format!(
                                    "✓ Link SUCCEEDED (max_err={:.2e}, leakage={:.2e}, hidden_dim={})",
                                    res.report.max_abs_err_all,
                                    res.report.max_abs_leakage_on_joint_invariant,
                                    res.allocator.model.hidden_dim
                                ),
                            );
                            let mut combined_planes = snap.obj_a.planes.clone();
                            combined_planes.extend(snap.obj_b.planes.clone());
                            viz::draw_cpwl_2d_canvas(
                                &mut cols[1],
                                &res.allocator.model,
                                &combined_planes,
                                self.linker_radius,
                                &mut self.linker_probe_2d,
                                Vec2::new(300.0, 300.0),
                            );
                        }
                        Err(err) => {
                            cols[1].group(|ui| {
                                ui.colored_label(
                                    Color32::from_rgb(248, 113, 113),
                                    format!("✗ Fail-Closed Link Rejected:\n{err}"),
                                );
                                ui.label("→ 重なりを許容して線形合成したい場合は上の「AllowAdditive」に切り替えてください。");
                            });
                        }
                    }
                }
                Err(e) => {
                    cols[1].colored_label(Color32::from_rgb(248, 113, 113), format!("Parse error: {e}"));
                }
            }
        });
    }

    fn ui_nabi_circuit_map(&mut self, ui: &mut egui::Ui) {
        if self.nabi_bundles.is_empty() {
            ui.colored_label(
                Color32::from_rgb(251, 191, 36),
                format!(
                    "展開済みバンドルが見つかりません（検索先: {}）",
                    self.repo_root.join("artifacts").join("models").display()
                ),
            );
            return;
        }

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("89M バンドル:").strong());
            egui::ComboBox::from_id_salt("nabi_bundle_combo")
                .width(340.0)
                .selected_text(format!(
                    "{} [{}]",
                    self.nabi_bundles[self.selected_bundle_idx].name,
                    self.nabi_bundles[self.selected_bundle_idx].badge
                ))
                .show_ui(ui, |ui| {
                    for (idx, b) in self.nabi_bundles.iter().enumerate() {
                        if ui
                            .selectable_value(
                                &mut self.selected_bundle_idx,
                                idx,
                                format!("{} [{}]", b.name, b.badge),
                            )
                            .clicked()
                        {
                            self.selected_pipeline_idx = (!b.manifest.linked_pipelines.is_empty()).then_some(0);
                        }
                    }
                });

            let auditing = self.audit_rx.is_some();
            if ui
                .add_enabled(
                    !auditing,
                    egui::Button::new(if auditing {
                        "SHA-256 監査中..."
                    } else {
                        "🔒 Pure Rust SHA-256 独立監査"
                    }),
                )
                .clicked()
            {
                self.start_bundle_audit(self.selected_bundle_idx);
            }
            if ui.button("再スキャン").clicked() {
                self.nabi_bundles = discover_nabi_bundles(&self.repo_root.join("artifacts").join("models"));
                self.selected_bundle_idx = 0;
            }
        });
        ui.separator();

        let entry = self.nabi_bundles[self.selected_bundle_idx].clone();
        ui.horizontal_wrapped(|ui| {
            ui.monospace(format!(
                "L={} · d_model={} · base_H={} (d_head={}) · +{} NABI heads · {} pipelines",
                entry.manifest.model_config.n_layers,
                entry.manifest.model_config.d_model,
                entry.manifest.model_config.n_heads,
                entry.d_head,
                entry.extra_heads_total,
                entry.manifest.linked_pipelines.len(),
            ));
            if let Some(rep) = &entry.audit_report {
                match rep {
                    Ok(ok) => {
                        ui.colored_label(
                            Color32::from_rgb(52, 211, 153),
                            format!(
                                "✓ SHA-256 VERIFIED (Det:{} / Ctrl:{} / Gen:{})",
                                ok.allocated_detector_lanes,
                                ok.allocated_control_lanes,
                                ok.allocated_generator_lanes
                            ),
                        );
                    }
                    Err(err) => {
                        ui.colored_label(Color32::from_rgb(248, 113, 113), format!("✗ Audit Failed: {err}"));
                    }
                }
            }
        });

        ui.add_space(6.0);
        viz::draw_nabi_circuit_map(ui, &entry, self.selected_pipeline_idx, &self.live_fired_symbols);
        ui.add_space(8.0);

        ui.columns(2, |cols| {
            cols[0].label(RichText::new("リンク済みスキル（クリックでデータフロー配線をハイライト）").strong());
            egui::ScrollArea::vertical().id_salt("skill_list_scroll").max_height(200.0).show(&mut cols[0], |ui| {
                for (i, pp) in entry.manifest.linked_pipelines.iter().enumerate() {
                    let is_sel = self.selected_pipeline_idx == Some(i);
                    let is_fired = self.live_fired_symbols.contains(&pp.symbol);
                    let lbl = format!(
                        "{}{}  [Det L{}({}) -> Gen L{}({})]",
                        if is_fired { "🔥 " } else { "" },
                        pp.symbol,
                        pp.detector_layer,
                        pp.detector_lanes.len(),
                        pp.generator_layer,
                        pp.generator_lanes.len()
                    );
                    if ui.selectable_label(is_sel, lbl).clicked() {
                        self.selected_pipeline_idx = Some(i);
                    }
                }
            });

            cols[1].label(RichText::new("NABI Latch / SR-Latch / BOS-Clock メタデータ & Lean 4 契約").strong());
            if let Some(meta) = &entry.manifest.skill_manifest_meta {
                for (idx, lh) in meta.nabi_latch_heads.iter().enumerate() {
                    cols[1].group(|ui| {
                        let mode = lh.mode.as_deref().unwrap_or("bos_sink_latch");
                        let thm = match mode {
                            "recency_sr_latch_multiturn" => "Lean 4 Theorems T68–T72 (BOS-Clock Recency SR-Latch)",
                            "sr_latch_multiturn" => "Lean 4 Theorems T68–T71 (Multi-Turn SR-Latch)",
                            _ => "Lean 4 Theorems T68–T70 (BOS-Sink Persistent Latch)",
                        };
                        ui.colored_label(Color32::from_rgb(192, 132, 252), format!("Latch[{idx}] mode = {mode}"));
                        ui.monospace(format!(
                            "src=L{} watch={:?} clock={:?} latch=L{} dst=L{}",
                            lh.src_layer, lh.watch_layer, lh.clock_layer, lh.latch_layer, lh.dst_layer
                        ));
                        ui.monospace(format!(
                            "shards={:?} heads={:?} slots={}",
                            lh.n_latch_heads, lh.head_indices, lh.num_payload_slots
                        ));
                        ui.colored_label(Color32::from_rgb(52, 211, 153), thm);
                    });
                }
            } else {
                cols[1].label("NABI Latch メタデータなし");
            }
        });
    }

    fn ui_live_chat_xray(&mut self, ui: &mut egui::Ui) {
        if self.nabi_bundles.is_empty() {
            ui.label("artifacts/models/ に展開済みモデルがありません。");
            return;
        }
        let bname = self.nabi_bundles[self.selected_bundle_idx].name.clone();
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("対話モデル: {bname}")).strong());
            ui.checkbox(&mut self.chat_multi_turn, "マルチターン履歴");
            ui.label("max_tok:");
            ui.add(egui::DragValue::new(&mut self.chat_max_tokens).range(8..=128));
            if ui.button("会話リセット").clicked() {
                self.chat_bubbles.clear();
                self.live_fired_symbols.clear();
            }
            ui.separator();
            let busy = self.chat_rx.is_some();
            if ui.add_enabled(!busy, egui::Button::new("Nerune 自己紹介")).clicked() {
                self.send_chat_prompt("自己紹介してください。".to_string());
            }
            if ui.add_enabled(!busy, egui::Button::new("織田信長")).clicked() {
                self.send_chat_prompt("織田信長について教えてください。".to_string());
            }
            if ui.add_enabled(!busy, egui::Button::new("Hard Neg: 明智光秀")).clicked() {
                self.send_chat_prompt("織田信長の家臣だった明智光秀って誰？".to_string());
            }
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("native_chat_scroll")
            .max_height(ui.available_height() - 72.0)
            .show(ui, |ui| {
                for b in &self.chat_bubbles {
                    ui.group(|ui| {
                        ui.colored_label(Color32::from_rgb(96, 165, 250), format!("User: {}", b.user));
                        match &b.response {
                            Ok(r) => {
                                ui.label(RichText::new(&r.decoded_text).size(14.5));
                                ui.horizontal_wrapped(|ui| {
                                    ui.monospace(format!(
                                        "stop={} · {} tok · {:.1} tok/s · prefill {:.0}ms",
                                        r.stop_reason, r.generated_tokens, r.tok_per_sec, r.prefill_ms
                                    ));
                                    if r.telemetry.zero_dead_lane_fires {
                                        ui.colored_label(Color32::from_rgb(52, 211, 153), "✓ IDLE (0 dead-lane fires)");
                                    } else {
                                        let syms: Vec<&str> = r
                                            .telemetry
                                            .fired_skills
                                            .iter()
                                            .map(|s| s.symbol.as_str())
                                            .collect();
                                        ui.colored_label(
                                            Color32::from_rgb(192, 132, 252),
                                            format!("🔥 NABI FIRED: {}", syms.join(", ")),
                                        );
                                    }
                                });
                                for lh in &r.telemetry.latch_attention {
                                    ui.monospace(format!(
                                        "  {} (L{}.H{}): {} | BOS={:.4} Top=pos {} ({:.4}) 「{}」",
                                        lh.name, lh.layer, lh.head_idx, lh.state, lh.bos_weight, lh.top_pos, lh.top_weight, lh.top_token_snippet
                                    ));
                                }
                            }
                            Err(err) => {
                                ui.colored_label(Color32::from_rgb(248, 113, 113), format!("Error: {err}"));
                            }
                        }
                    });
                    ui.add_space(4.0);
                }
                if self.chat_rx.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("89M 推論 & NABI X-Ray 実行中...");
                    });
                }
            });

        ui.separator();
        ui.horizontal(|ui| {
            let enter_pressed = ui
                .add(
                    TextEdit::singleline(&mut self.chat_input)
                        .hint_text("質問を入力して Enter...")
                        .desired_width(ui.available_width() - 90.0),
                )
                .lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let clicked = ui
                .add_enabled(self.chat_rx.is_none(), egui::Button::new("送信"))
                .clicked();
            if (enter_pressed || clicked) && !self.chat_input.trim().is_empty() {
                let q = std::mem::take(&mut self.chat_input);
                self.send_chat_prompt(q);
            }
        });
    }
}

impl eframe::App for NeruneStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_jobs(ctx);

        // Ctrl+Enter shortcut to recompile in Tab 1
        if self.active_tab == WorkspaceTab::BidirectionalIde
            && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Enter))
        {
            self.trigger_compile_from_cerune();
        }

        egui::TopBottomPanel::top("top_nav").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Nerune Studio").size(16.0).strong().color(Color32::from_rgb(96, 165, 250)));
                ui.separator();
                ui.selectable_value(&mut self.active_tab, WorkspaceTab::BidirectionalIde, "1. Source ⇄ 3-Tier IR ⇄ NN IDE");
                ui.selectable_value(&mut self.active_tab, WorkspaceTab::NeuralLinker, "2. Neural Linker (T67)");
                ui.selectable_value(&mut self.active_tab, WorkspaceTab::NabiCircuitMap, "3. 89M NABI Circuit Map");
                ui.selectable_value(&mut self.active_tab, WorkspaceTab::LiveChatXray, "4. Chat & Live X-Ray");
            });
        });

        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.monospace(format!("Repo: {}", self.repo_root.display()));
                ui.separator();
                ui.monospace(format!("Font: {}", self.font_status));
                ui.separator();
                ui.colored_label(Color32::from_rgb(52, 211, 153), "Pure Rust egui/eframe · Win/Mac/Linux");
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            WorkspaceTab::BidirectionalIde => self.ui_bidirectional_ide(ui),
            WorkspaceTab::NeuralLinker => self.ui_neural_linker(ui),
            WorkspaceTab::NabiCircuitMap => self.ui_nabi_circuit_map(ui),
            WorkspaceTab::LiveChatXray => self.ui_live_chat_xray(ui),
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1380.0, 860.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title("Nerune Studio — Source ⇄ IR ⇄ Model IDE"),
        ..Default::default()
    };
    eframe::run_native(
        "Nerune Studio",
        options,
        Box::new(|cc| Ok(Box::new(NeruneStudioApp::new(cc)))),
    )
}
