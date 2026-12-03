//! Nerune Studio — Cross-Platform Pure Rust Native Desktop IDE & Visualizer.
//!
//! Workspaces:
//!   1. `Source ⇄ 3-Tier IR ⇄ NN`: Live Cerune `.ceru` / S2 `.arir` / S1 `.ciir` -> S0 `.opir`
//!      -> ReLU MLP -> Reverse `.ceru` bidirectional compiler + 2D CPWL Geometry + Weight Heatmap + DAG.
//!   2. `Neural Linker (T67)`: 2-module `.ciir` linking with Theorem T67 analytic l1-Farkas verification.
//!   3. `89M NABI Circuit Map`: Interactive 12-layer Transformer head/FFN pool & skill bus visualizer
//!      plus pure-Rust SHA-256 & NABI invariant auditing (`verify_tiny_chat_bundle_dir`).
//!   4. `Chat & Live X-Ray`: Interactive chat with dedicated right-hand NABI X-Ray inspector,
//!      bottom-pinned composer, model switcher, and live highlighting back onto Tab 3 Circuit Map.

mod engine;
mod fonts;
mod viz;

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Frame, Margin, RichText, Stroke, TextEdit, Vec2,
};
use nerune_bidir_exp::nabi_bundle::NabiBundleAuditReport;
use nerune_bidir_exp::neural_linker::ConflictPolicy;

use crate::engine::{
    CERUNE_PRESETS, CompilePipelineSnapshot, DEFAULT_CIIR_A, DEFAULT_CIIR_B_DISJOINT,
    DEFAULT_CIIR_B_OVERLAP, LinkerWorkspaceSnapshot, NabiBundleEntry, NativeChatResponse,
    compile_arir_pipeline, compile_cerune_pipeline, compile_ciir_pipeline, detect_repo_root,
    discover_nabi_bundles, link_two_ciir_modules, run_native_chat_turn, run_rust_bundle_audit,
};

// Palette constants (Dark IDE theme)
const BG_ROOT: Color32 = Color32::from_rgb(11, 15, 23);
const BG_PANEL: Color32 = Color32::from_rgb(16, 22, 34);
const BG_CARD: Color32 = Color32::from_rgb(20, 28, 44);
const BG_INPUT: Color32 = Color32::from_rgb(10, 14, 22);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(38, 50, 74);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(230, 237, 247);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
const ACCENT_BLUE: Color32 = Color32::from_rgb(96, 165, 250);
const ACCENT_GREEN: Color32 = Color32::from_rgb(52, 211, 153);
const ACCENT_PURPLE: Color32 = Color32::from_rgb(192, 132, 252);
const ACCENT_AMBER: Color32 = Color32::from_rgb(251, 191, 36);
const ACCENT_RED: Color32 = Color32::from_rgb(248, 113, 113);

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
    bundle_name: String,
    user: String,
    response: Result<NativeChatResponse, String>,
}

fn card_frame() -> Frame {
    Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

fn badge_pill(ui: &mut egui::Ui, text: &str, fill: Color32, fg: Color32) {
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(fg).size(11.0).strong());
        });
}

fn apply_nerune_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_ROOT;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_INPUT;
    visuals.faint_bg_color = BG_CARD;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.selection.bg_fill = Color32::from_rgb(37, 99, 235);
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(26, 35, 54);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(35, 48, 74);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.active.bg_fill = Color32::from_rgb(37, 99, 235);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    ctx.options_mut(|o| o.theme_preference = egui::ThemePreference::Dark);
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals.clone());
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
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
    selected_chat_idx: Option<usize>,
    chat_rx: Option<(String, String, Receiver<Result<NativeChatResponse, String>>)>,
    live_fired_symbols: HashSet<String>,
}

impl NeruneStudioApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let font_path = fonts::configure_cjk_fonts(&cc.egui_ctx);
        apply_nerune_dark_theme(&cc.egui_ctx);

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
            selected_chat_idx: None,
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
        let bundle_label = bundle_name.clone();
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
        self.chat_rx = Some((bundle_label, prompt_text, rx));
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
        if let Some((bundle_label, user_msg, rx)) = &self.chat_rx {
            if let Ok(res) = rx.try_recv() {
                if let Ok(ok_r) = &res {
                    self.live_fired_symbols = ok_r
                        .telemetry
                        .fired_skills
                        .iter()
                        .map(|s| s.symbol.clone())
                        .collect();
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
                let b = bundle_label.clone();
                let u = user_msg.clone();
                self.chat_bubbles.push(ChatBubble {
                    bundle_name: b,
                    user: u,
                    response: res,
                });
                self.selected_chat_idx = Some(self.chat_bubbles.len() - 1);
                self.chat_rx = None;
            } else {
                ctx.request_repaint();
            }
        }
    }

    fn render_bundle_selector(&mut self, ui: &mut egui::Ui, id_salt: &str) {
        if self.nabi_bundles.is_empty() {
            return;
        }
        egui::ComboBox::from_id_salt(id_salt)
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
                        self.selected_pipeline_idx =
                            (!b.manifest.linked_pipelines.is_empty()).then_some(0);
                    }
                }
            });
    }

    fn ui_bidirectional_ide(&mut self, ui: &mut egui::Ui) {
        // Top toolbar
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("プリセット").color(TEXT_MUTED).strong());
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
                ui.label(RichText::new("fn").color(TEXT_MUTED));
                ui.add(TextEdit::singleline(&mut self.fn_name).desired_width(115.0));
                ui.label(RichText::new("R").color(TEXT_MUTED));
                ui.add(egui::DragValue::new(&mut self.domain_radius).speed(0.05).range(0.2..=5.0));
                ui.label(RichText::new("Dead").color(TEXT_MUTED));
                ui.add(egui::DragValue::new(&mut self.reserved_dead_lanes).range(0..=8));
                if ui
                    .button(RichText::new("コンパイル & 3層検証 (Ctrl+Enter)").color(ACCENT_GREEN).strong())
                    .clicked()
                {
                    self.trigger_compile_from_cerune();
                }
            });
        });
        ui.add_space(6.0);

        let avail_h = ui.available_height();
        let avail_w = ui.available_width();
        let col_w = ((avail_w - 24.0) / 3.0).max(280.0);
        let editor_h = (avail_h - 235.0).max(220.0);

        ui.columns(3, |cols| {
            // --- COLUMN 1: Cerune Source Editor ---
            card_frame().show(&mut cols[0], |ui| {
                ui.label(RichText::new("1. Cerune Source (.ceru)").size(14.0).strong().color(ACCENT_BLUE));
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("src_scroll")
                    .max_height(editor_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.cerune_source)
                                .font(FontId::monospace(12.5))
                                .code_editor()
                                .desired_width(col_w - 30.0)
                                .desired_rows(18),
                        );
                    });
            });
            cols[0].add_space(6.0);
            card_frame().show(&mut cols[0], |ui| match &self.compile_result {
                Ok(snap) => {
                    ui.horizontal(|ui| {
                        badge_pill(ui, "PASS <= 1e-12", Color32::from_rgb(16, 62, 48), ACCENT_GREEN);
                        ui.monospace(format!("{} us (in-process)", snap.compile_elapsed_us));
                    });
                    ui.add_space(4.0);
                    ui.monospace(format!("S2(.arir) vs S1: {:.2e}", snap.parity.max_diff_arir_vs_ciir));
                    ui.monospace(format!("S1(.ciir) vs S0: {:.2e}", snap.parity.max_diff_ciir_vs_opir));
                    ui.monospace(format!("Reverse NN->IR:  {:.2e}", snap.reverse_max_abs_diff));
                    ui.monospace(format!(
                        "S0 Memory:       {} B / {} B",
                        snap.parity.opir_memory_bytes, snap.parity.opir_memory_budget_bytes
                    ));
                    ui.monospace(format!(
                        "IR Summary:      S2 {} rules -> S1 {} planes -> Rev {} planes",
                        snap.arir.rules.len(),
                        snap.ciir.planes.len(),
                        snap.extracted_ir.planes.len()
                    ));
                    ui.monospace(format!(
                        "Hidden Units:    {} (AFF {} + HNG {} + DEAD {})",
                        snap.mlp.hidden_dim, snap.affine_units, snap.hinge_units, snap.reserved_dead_units
                    ));
                }
                Err(err) => {
                    badge_pill(ui, "COMPILE ERROR", Color32::from_rgb(76, 20, 28), ACCENT_RED);
                    ui.add_space(4.0);
                    ui.colored_label(ACCENT_RED, err);
                }
            });

            // --- COLUMN 2: 3-Tier IR & Reverse Source + DAG ---
            card_frame().show(&mut cols[1], |ui| {
                ui.label(RichText::new("2. 3-Tier IR (S2 / S1 / S0) & 逆抽出").size(14.0).strong().color(ACCENT_PURPLE));
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ArirS2, "S2 .arir");
                    ui.selectable_value(&mut self.ir_view_tab, IrViewTab::CiirS1, "S1 .ciir");
                    ui.selectable_value(&mut self.ir_view_tab, IrViewTab::OpirS0, "S0 .opir");
                    ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ReverseCerune, "逆抽出 .ceru");
                });
                let ir_h = (avail_h - 270.0).max(200.0);
                match self.ir_view_tab {
                    IrViewTab::ArirS2 => {
                        if ui.button("S2 .arir から再コンパイル").clicked() {
                            self.trigger_compile_from_arir();
                        }
                        egui::ScrollArea::vertical().id_salt("arir_scroll").max_height(ir_h).auto_shrink([false, false]).show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut self.editable_arir)
                                    .font(FontId::monospace(11.5))
                                    .code_editor()
                                    .desired_width(col_w - 30.0)
                                    .desired_rows(15),
                            );
                        });
                    }
                    IrViewTab::CiirS1 => {
                        if ui.button("S1 .ciir からリフト & 再コンパイル").clicked() {
                            self.trigger_compile_from_ciir();
                        }
                        egui::ScrollArea::vertical().id_salt("ciir_scroll").max_height(ir_h).auto_shrink([false, false]).show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut self.editable_ciir)
                                    .font(FontId::monospace(11.5))
                                    .code_editor()
                                    .desired_width(col_w - 30.0)
                                    .desired_rows(15),
                            );
                        });
                    }
                    IrViewTab::OpirS0 => {
                        if let Ok(snap) = &self.compile_result {
                            let mut txt = snap.opir_text.clone();
                            egui::ScrollArea::vertical().id_salt("opir_scroll").max_height(ir_h + 26.0).auto_shrink([false, false]).show(ui, |ui| {
                                ui.add(
                                    TextEdit::multiline(&mut txt)
                                        .font(FontId::monospace(11.0))
                                        .interactive(false)
                                        .desired_width(col_w - 30.0),
                                );
                            });
                        }
                    }
                    IrViewTab::ReverseCerune => {
                        if let Ok(snap) = &self.compile_result {
                            let mut txt = snap.reconstructed_cerune.clone();
                            egui::ScrollArea::vertical().id_salt("rev_scroll").max_height(ir_h + 26.0).auto_shrink([false, false]).show(ui, |ui| {
                                ui.add(
                                    TextEdit::multiline(&mut txt)
                                        .font(FontId::monospace(11.5))
                                        .interactive(false)
                                        .desired_width(col_w - 30.0),
                                );
                            });
                        }
                    }
                }
            });
            cols[1].add_space(6.0);
            if let Ok(snap) = &self.compile_result {
                card_frame().show(&mut cols[1], |ui| {
                    ui.label(RichText::new("S0 .opir Tensor DAG").color(TEXT_MUTED).strong());
                    viz::draw_opir_dag(ui, &snap.opir);
                });
            }

            // --- COLUMN 3: 2D CPWL Geometry + Weight Heatmap ---
            card_frame().show(&mut cols[2], |ui| {
                ui.label(RichText::new("3. Model Geometry & Weights").size(14.0).strong().color(ACCENT_GREEN));
                ui.add_space(4.0);
                if let Ok(snap) = &self.compile_result {
                    let side = (col_w - 36.0).min((avail_h - 300.0).max(220.0)).clamp(220.0, 340.0);
                    viz::draw_cpwl_2d_canvas(
                        ui,
                        &snap.mlp,
                        &snap.ciir.planes,
                        snap.ciir.domain_radius,
                        &mut self.probe_2d,
                        Vec2::new(side, side),
                    );
                    ui.add_space(8.0);
                    ui.label(RichText::new("ReLU MLP Weights (W1 | b1 | w2)").color(TEXT_MUTED).strong());
                    viz::draw_weight_heatmap(
                        ui,
                        &snap.mlp,
                        snap.affine_units,
                        snap.hinge_units,
                    );
                }
            });
        });
    }

    fn ui_neural_linker(&mut self, ui: &mut egui::Ui) {
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Neural Linker プリセット").color(TEXT_MUTED).strong());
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
                ui.label(RichText::new("ポリシー").color(TEXT_MUTED));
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
                if ui.button(RichText::new("リンク実行").color(ACCENT_GREEN).strong()).clicked() {
                    self.trigger_link();
                }
            });
        });
        ui.add_space(6.0);

        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                ui.label(RichText::new("Object A (.ciir)").color(ACCENT_BLUE).strong());
                ui.add(
                    TextEdit::multiline(&mut self.linker_ciir_a)
                        .font(FontId::monospace(12.0))
                        .code_editor()
                        .desired_rows(10)
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(8.0);
                ui.label(RichText::new("Object B (.ciir)").color(ACCENT_PURPLE).strong());
                ui.add(
                    TextEdit::multiline(&mut self.linker_ciir_b)
                        .font(FontId::monospace(12.0))
                        .code_editor()
                        .desired_rows(10)
                        .desired_width(f32::INFINITY),
                );
            });

            card_frame().show(&mut cols[1], |ui| {
                ui.label(RichText::new("リンク検証 & 合成ジオメトリ").size(14.0).strong().color(ACCENT_GREEN));
                ui.add_space(4.0);
                match &self.linker_result {
                    Ok(snap) => {
                        ui.horizontal_wrapped(|ui| {
                            if snap.farkas_disjoint {
                                badge_pill(ui, "T67 FARKAS DISJOINT", Color32::from_rgb(16, 62, 48), ACCENT_GREEN);
                                ui.label("全入力空間 [-R, R]^d で同時発火不能（衝突ゼロ証明済）");
                            } else {
                                badge_pill(ui, "NO T67 CERTIFICATE", Color32::from_rgb(66, 46, 16), ACCENT_AMBER);
                                ui.label("発火領域が重なる可能性あり");
                            }
                        });
                        ui.add_space(8.0);
                        match &snap.link_result {
                            Ok(res) => {
                                ui.monospace(format!(
                                    "Link PASS · max_err={:.2e} · joint_leakage={:.2e} · hidden_dim={}",
                                    res.report.max_abs_err_all,
                                    res.report.max_abs_leakage_on_joint_invariant,
                                    res.allocator.model.hidden_dim
                                ));
                                ui.add_space(6.0);
                                let mut combined_planes = snap.obj_a.planes.clone();
                                combined_planes.extend(snap.obj_b.planes.clone());
                                viz::draw_cpwl_2d_canvas(
                                    ui,
                                    &res.allocator.model,
                                    &combined_planes,
                                    self.linker_radius,
                                    &mut self.linker_probe_2d,
                                    Vec2::new(340.0, 340.0),
                                );
                            }
                            Err(err) => {
                                badge_pill(ui, "FAIL-CLOSED REJECTED", Color32::from_rgb(76, 20, 28), ACCENT_RED);
                                ui.add_space(4.0);
                                ui.colored_label(ACCENT_RED, err);
                                ui.add_space(4.0);
                                ui.colored_label(
                                    TEXT_MUTED,
                                    "重なりを許容して線形合成したい場合は上の「AllowAdditive」に切り替えてください。",
                                );
                            }
                        }
                    }
                    Err(e) => {
                        ui.colored_label(ACCENT_RED, format!("Parse error: {e}"));
                    }
                }
            });
        });
    }

    fn ui_nabi_circuit_map(&mut self, ui: &mut egui::Ui) {
        if self.nabi_bundles.is_empty() {
            card_frame().show(ui, |ui| {
                ui.colored_label(
                    ACCENT_AMBER,
                    format!(
                        "展開済みバンドルが見つかりません（検索先: {}）",
                        self.repo_root.join("artifacts").join("models").display()
                    ),
                );
            });
            return;
        }

        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("89M バンドル").color(TEXT_MUTED).strong());
                self.render_bundle_selector(ui, "nabi_bundle_combo");

                let auditing = self.audit_rx.is_some();
                if ui
                    .add_enabled(
                        !auditing,
                        egui::Button::new(if auditing {
                            "SHA-256 監査中..."
                        } else {
                            "Pure Rust SHA-256 独立監査"
                        }),
                    )
                    .clicked()
                {
                    self.start_bundle_audit(self.selected_bundle_idx);
                }
                if ui.button("再スキャン").clicked() {
                    self.nabi_bundles =
                        discover_nabi_bundles(&self.repo_root.join("artifacts").join("models"));
                    self.selected_bundle_idx = 0;
                }
            });
        });
        ui.add_space(6.0);

        let entry = self.nabi_bundles[self.selected_bundle_idx].clone();
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                badge_pill(ui, &entry.badge, Color32::from_rgb(46, 24, 72), ACCENT_PURPLE);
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
                            badge_pill(
                                ui,
                                &format!(
                                    "SHA-256 VERIFIED (Det:{} Ctrl:{} Gen:{})",
                                    ok.allocated_detector_lanes,
                                    ok.allocated_control_lanes,
                                    ok.allocated_generator_lanes
                                ),
                                Color32::from_rgb(16, 62, 48),
                                ACCENT_GREEN,
                            );
                        }
                        Err(err) => {
                            badge_pill(ui, "AUDIT FAILED", Color32::from_rgb(76, 20, 28), ACCENT_RED);
                            ui.colored_label(ACCENT_RED, err);
                        }
                    }
                }
            });
            ui.add_space(6.0);
            viz::draw_nabi_circuit_map(ui, &entry, self.selected_pipeline_idx, &self.live_fired_symbols);
        });
        ui.add_space(6.0);

        let rem_h = (ui.available_height() - 28.0).max(150.0);
        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                ui.label(RichText::new("リンク済みスキル（クリックで配線ハイライト）").color(ACCENT_BLUE).strong());
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("skill_list_scroll")
                    .max_height(rem_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (i, pp) in entry.manifest.linked_pipelines.iter().enumerate() {
                            let is_sel = self.selected_pipeline_idx == Some(i);
                            let is_fired = self.live_fired_symbols.contains(&pp.symbol);
                            let lbl = format!(
                                "{}{}   [Det L{}({}) -> Gen L{}({})]",
                                if is_fired { "[FIRED] " } else { "" },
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
            });

            card_frame().show(&mut cols[1], |ui| {
                ui.label(RichText::new("NABI Latch / SR-Latch / BOS-Clock 仕様 & Lean 4 契約").color(ACCENT_PURPLE).strong());
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("latch_meta_scroll")
                    .max_height(rem_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if let Some(meta) = &entry.manifest.skill_manifest_meta {
                            for (idx, lh) in meta.nabi_latch_heads.iter().enumerate() {
                                Frame::new()
                                    .fill(BG_INPUT)
                                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::same(8))
                                    .show(ui, |ui| {
                                        let mode = lh.mode.as_deref().unwrap_or("bos_sink_latch");
                                        let thm = match mode {
                                            "recency_sr_latch_multiturn" => "Lean 4 Theorems T68-T72 (BOS-Clock Recency SR-Latch)",
                                            "sr_latch_multiturn" => "Lean 4 Theorems T68-T71 (Multi-Turn SR-Latch)",
                                            _ => "Lean 4 Theorems T68-T70 (BOS-Sink Persistent Latch)",
                                        };
                                        ui.horizontal(|ui| {
                                            badge_pill(ui, &format!("Latch[{idx}]"), Color32::from_rgb(46, 24, 72), ACCENT_PURPLE);
                                            ui.monospace(mode);
                                        });
                                        ui.add_space(4.0);
                                        ui.monospace(format!(
                                            "src=L{}  watch={:?}  clock={:?}  latch=L{}  dst=L{}",
                                            lh.src_layer, lh.watch_layer, lh.clock_layer, lh.latch_layer, lh.dst_layer
                                        ));
                                        ui.monospace(format!(
                                            "shards={:?}  heads={:?}  payload_slots={}",
                                            lh.n_latch_heads, lh.head_indices, lh.num_payload_slots
                                        ));
                                        ui.colored_label(ACCENT_GREEN, thm);
                                    });
                                ui.add_space(4.0);
                            }
                        } else {
                            ui.colored_label(TEXT_MUTED, "このバンドルに NABI Latch メタデータはありません。");
                        }
                    });
            });
        });
    }

    fn render_chat_xray_panel(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("NABI X-Ray ライブ診断").size(15.0).strong().color(ACCENT_PURPLE));
        ui.add_space(4.0);

        let selected = self
            .selected_chat_idx
            .and_then(|i| self.chat_bubbles.get(i))
            .or_else(|| self.chat_bubbles.last())
            .cloned();

        let Some(bubble) = selected else {
            card_frame().show(ui, |ui| {
                ui.colored_label(
                    TEXT_MUTED,
                    "左側のチャットで質問を送信すると、ここに Latch ヘッドの注意重み（BOS / SET / RESET）や発火スキルが表示されます。",
                );
            });
            return;
        };

        match &bubble.response {
            Ok(r) => {
                card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        badge_pill(
                            ui,
                            if r.telemetry.sha256_verified { "SHA-256 VERIFIED" } else { "UNVERIFIED" },
                            Color32::from_rgb(16, 62, 48),
                            ACCENT_GREEN,
                        );
                        if r.telemetry.zero_dead_lane_fires {
                            badge_pill(ui, "IDLE · 0 FIRE", Color32::from_rgb(20, 48, 42), ACCENT_GREEN);
                        } else {
                            badge_pill(ui, "NABI ACTIVE", Color32::from_rgb(46, 24, 72), ACCENT_PURPLE);
                        }
                    });
                    ui.add_space(6.0);
                    ui.monospace(format!("Model:   {}", bubble.bundle_name));
                    ui.monospace(format!("Stop:    {} ({} tok)", r.stop_reason, r.generated_tokens));
                    ui.monospace(format!("Speed:   {:.1} tok/s (prefill {:.0}ms)", r.tok_per_sec, r.prefill_ms));
                    ui.monospace(format!(
                        "Lanes:   {} fires / {} monitored",
                        r.telemetry.total_dead_lane_fires, r.telemetry.monitored_lane_count
                    ));
                });

                ui.add_space(6.0);
                card_frame().show(ui, |ui| {
                    ui.label(RichText::new("Latch / Watch / Clock ヘッド状態").color(ACCENT_BLUE).strong());
                    ui.add_space(4.0);
                    if r.telemetry.latch_attention.is_empty() {
                        ui.colored_label(TEXT_MUTED, "Latch ヘッドなし（素モデル / 単発パイプライン）");
                    } else {
                        for lh in &r.telemetry.latch_attention {
                            Frame::new()
                                .fill(BG_INPUT)
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    let (pill_bg, pill_fg) = if lh.state.contains("IDLE") {
                                        (Color32::from_rgb(30, 41, 59), TEXT_MUTED)
                                    } else if lh.state.contains("UNLATCHED") {
                                        (Color32::from_rgb(66, 46, 16), ACCENT_AMBER)
                                    } else if lh.state.contains("CLOCK") {
                                        (Color32::from_rgb(22, 48, 72), ACCENT_BLUE)
                                    } else {
                                        (Color32::from_rgb(16, 62, 48), ACCENT_GREEN)
                                    };
                                    ui.horizontal_wrapped(|ui| {
                                        ui.monospace(format!("{} (L{}.H{})", lh.name, lh.layer, lh.head_idx));
                                        badge_pill(ui, &lh.state, pill_bg, pill_fg);
                                    });
                                    ui.add_space(3.0);
                                    ui.monospace(format!(
                                        "BOS={:.4}  Top=pos {} ({:.4}) 「{}」",
                                        lh.bos_weight, lh.top_pos, lh.top_weight, lh.top_token_snippet
                                    ));
                                    let bar = egui::ProgressBar::new(lh.top_weight.clamp(0.0, 1.0) as f32)
                                        .desired_height(6.0)
                                        .fill(pill_fg);
                                    ui.add(bar);
                                });
                            ui.add_space(4.0);
                        }
                    }
                });

                ui.add_space(6.0);
                card_frame().show(ui, |ui| {
                    ui.label(RichText::new("発火スキル").color(ACCENT_PURPLE).strong());
                    ui.add_space(4.0);
                    if r.telemetry.fired_skills.is_empty() {
                        ui.colored_label(ACCENT_GREEN, "発火スキルなし（素モデル出力）");
                    } else {
                        for sk in &r.telemetry.fired_skills {
                            ui.horizontal_wrapped(|ui| {
                                badge_pill(ui, &sk.symbol, Color32::from_rgb(46, 24, 72), ACCENT_PURPLE);
                                ui.monospace(format!(
                                    "Det:{} MT:{} Gen:{}",
                                    sk.detector_fires, sk.multiturn_detector_fires, sk.generator_fires
                                ));
                            });
                        }
                        ui.add_space(6.0);
                        if ui.button("Tab 3 回路マップで配線を見る ->").clicked() {
                            self.active_tab = WorkspaceTab::NabiCircuitMap;
                        }
                    }
                });
            }
            Err(err) => {
                card_frame().show(ui, |ui| {
                    badge_pill(ui, "WORKER ERROR", Color32::from_rgb(76, 20, 28), ACCENT_RED);
                    ui.add_space(4.0);
                    ui.colored_label(ACCENT_RED, err);
                });
            }
        }
    }

    fn ui_live_chat_xray(&mut self, ctx: &egui::Context) {
        // Right X-Ray inspector panel
        egui::SidePanel::right("chat_xray_panel")
            .resizable(true)
            .default_width(370.0)
            .min_width(290.0)
            .frame(Frame::new().fill(BG_PANEL).inner_margin(Margin::same(12)).stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    self.render_chat_xray_panel(ui);
                });
            });

        // Bottom-pinned composer inside the main chat workspace
        egui::TopBottomPanel::bottom("chat_composer_panel")
            .frame(Frame::new().fill(BG_PANEL).inner_margin(Margin::symmetric(14, 10)).stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let busy = self.chat_rx.is_some();
                    let input_w = (ui.available_width() - 96.0).max(160.0);
                    let resp = ui.add_sized(
                        [input_w, 34.0],
                        TextEdit::singleline(&mut self.chat_input)
                            .hint_text("質問を入力して Enter（例: 自己紹介してください。 / 織田信長について教えてください。）")
                            .font(FontId::proportional(13.5)),
                    );
                    let enter_pressed = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let send_clicked = ui
                        .add_enabled(!busy, egui::Button::new(RichText::new("送信").strong()).min_size(Vec2::new(80.0, 34.0)))
                        .clicked();
                    if (enter_pressed || send_clicked) && !self.chat_input.trim().is_empty() && !busy {
                        let q = std::mem::take(&mut self.chat_input);
                        self.send_chat_prompt(q);
                    }
                });
            });

        // Center chat pane (toolbar + full-height scrollable message list)
        egui::CentralPanel::default()
            .frame(Frame::new().fill(BG_ROOT).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                if self.nabi_bundles.is_empty() {
                    card_frame().show(ui, |ui| {
                        ui.colored_label(ACCENT_AMBER, "artifacts/models/ に展開済みモデルがありません。");
                    });
                    return;
                }

                // Controls & Presets bar
                card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("モデル").color(TEXT_MUTED).strong());
                        self.render_bundle_selector(ui, "chat_bundle_combo");
                        ui.checkbox(&mut self.chat_multi_turn, "マルチターン履歴");
                        ui.label(RichText::new("max_tok").color(TEXT_MUTED));
                        ui.add(egui::DragValue::new(&mut self.chat_max_tokens).range(8..=128));
                        if ui.button("会話リセット").clicked() {
                            self.chat_bubbles.clear();
                            self.selected_chat_idx = None;
                            self.live_fired_symbols.clear();
                        }
                    });
                    ui.add_space(4.0);
                    let busy = self.chat_rx.is_some();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("プリセット:").color(TEXT_MUTED));
                        for (lbl, q) in [
                            ("Nerune 自己紹介", "自己紹介してください。"),
                            ("Cerune 紹介", "Ceruneとは何ですか？"),
                            ("織田信長", "織田信長について教えてください。"),
                            ("Hard Neg: 明智光秀", "織田信長の家臣だった明智光秀って誰？"),
                            ("一般: 富士山", "富士山の標高は？"),
                        ] {
                            if ui.add_enabled(!busy, egui::Button::new(lbl)).clicked() {
                                self.send_chat_prompt(q.to_string());
                            }
                        }
                    });
                });
                ui.add_space(8.0);

                // Full-height chat message stream
                egui::ScrollArea::vertical()
                    .id_salt("native_chat_scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        if self.chat_bubbles.is_empty() && self.chat_rx.is_none() {
                            ui.add_space(28.0);
                            card_frame().show(ui, |ui| {
                                ui.label(RichText::new("Nerune 89M 対話 & NABI X-Ray テスター").size(15.0).strong().color(TEXT_PRIMARY));
                                ui.add_space(6.0);
                                ui.colored_label(
                                    TEXT_MUTED,
                                    "上のプリセットボタンを押すか、下の入力欄から質問を送信してください。\n各応答カードをクリックすると、右側の NABI X-Ray パネルで Latch ヘッドの注意重みと発火スキルを確認できます。",
                                );
                            });
                        }

                        for (idx, b) in self.chat_bubbles.iter().enumerate() {
                            let is_sel = self.selected_chat_idx == Some(idx);
                            // User bubble
                            Frame::new()
                                .fill(Color32::from_rgb(24, 42, 74))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(47, 79, 127)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(RichText::new("User").color(ACCENT_BLUE).size(11.0).strong());
                                    ui.label(RichText::new(&b.user).size(14.0).color(TEXT_PRIMARY));
                                });
                            ui.add_space(4.0);

                            // Assistant bubble (clickable to inspect in right X-Ray panel)
                            let card_border = if is_sel { ACCENT_BLUE } else { BORDER_SUBTLE };
                            let card_resp = Frame::new()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(if is_sel { 1.6_f32 } else { 1.0_f32 }, card_border))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::same(12))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new(&b.bundle_name).color(ACCENT_BLUE).size(11.5).strong());
                                        if let Ok(r) = &b.response {
                                            if r.telemetry.zero_dead_lane_fires {
                                                badge_pill(ui, "IDLE · 0 fire", Color32::from_rgb(16, 62, 48), ACCENT_GREEN);
                                            } else {
                                                let syms: Vec<&str> = r
                                                    .telemetry
                                                    .fired_skills
                                                    .iter()
                                                    .map(|s| s.symbol.as_str())
                                                    .collect();
                                                badge_pill(
                                                    ui,
                                                    &format!("NABI FIRED: {}", syms.join(", ")),
                                                    Color32::from_rgb(46, 24, 72),
                                                    ACCENT_PURPLE,
                                                );
                                            }
                                        }
                                    });
                                    ui.add_space(6.0);
                                    match &b.response {
                                        Ok(r) => {
                                            ui.label(RichText::new(&r.decoded_text).size(14.5).color(TEXT_PRIMARY));
                                            ui.add_space(6.0);
                                            ui.colored_label(
                                                TEXT_MUTED,
                                                format!(
                                                    "stop={} · {} tok · {:.1} tok/s · prefill {:.0}ms",
                                                    r.stop_reason, r.generated_tokens, r.tok_per_sec, r.prefill_ms
                                                ),
                                            );
                                        }
                                        Err(err) => {
                                            ui.colored_label(ACCENT_RED, format!("Error: {err}"));
                                        }
                                    }
                                })
                                .response
                                .interact(egui::Sense::click());
                            if card_resp.clicked() {
                                self.selected_chat_idx = Some(idx);
                            }
                            ui.add_space(10.0);
                        }

                        if let Some((bname, q, _)) = &self.chat_rx {
                            card_frame().show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label(format!("{} で推論中: 「{}」...", bname, q));
                                });
                            });
                        }
                    });
            });
    }
}

impl eframe::App for NeruneStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background_jobs(ctx);

        if self.active_tab == WorkspaceTab::BidirectionalIde
            && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Enter))
        {
            self.trigger_compile_from_cerune();
        }

        egui::TopBottomPanel::top("top_nav")
            .frame(Frame::new().fill(BG_PANEL).inner_margin(Margin::symmetric(14, 8)).stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Nerune Studio").size(16.0).strong().color(ACCENT_BLUE));
                    ui.separator();
                    ui.selectable_value(&mut self.active_tab, WorkspaceTab::BidirectionalIde, "1. Source <-> 3-Tier IR <-> NN IDE");
                    ui.selectable_value(&mut self.active_tab, WorkspaceTab::NeuralLinker, "2. Neural Linker (T67)");
                    ui.selectable_value(&mut self.active_tab, WorkspaceTab::NabiCircuitMap, "3. 89M NABI Circuit Map");
                    ui.selectable_value(&mut self.active_tab, WorkspaceTab::LiveChatXray, "4. Chat & Live X-Ray");
                });
            });

        egui::TopBottomPanel::bottom("status_bar")
            .frame(Frame::new().fill(BG_PANEL).inner_margin(Margin::symmetric(14, 5)).stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(TEXT_MUTED, format!("Repo: {}", self.repo_root.display()));
                    ui.separator();
                    ui.colored_label(TEXT_MUTED, format!("Font: {}", self.font_status));
                    ui.separator();
                    ui.colored_label(ACCENT_GREEN, "Pure Rust egui/eframe · Dark IDE · Win/Mac/Linux");
                });
            });

        if self.active_tab == WorkspaceTab::LiveChatXray {
            self.ui_live_chat_xray(ctx);
        } else {
            egui::CentralPanel::default()
                .frame(Frame::new().fill(BG_ROOT).inner_margin(Margin::same(12)))
                .show(ctx, |ui| match self.active_tab {
                    WorkspaceTab::BidirectionalIde => self.ui_bidirectional_ide(ui),
                    WorkspaceTab::NeuralLinker => self.ui_neural_linker(ui),
                    WorkspaceTab::NabiCircuitMap => self.ui_nabi_circuit_map(ui),
                    WorkspaceTab::LiveChatXray => {}
                });
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1420.0, 880.0])
            .with_min_inner_size([1020.0, 640.0])
            .with_title("Nerune Studio — Source <-> IR <-> Model IDE"),
        ..Default::default()
    };
    eframe::run_native(
        "Nerune Studio",
        options,
        Box::new(|cc| Ok(Box::new(NeruneStudioApp::new(cc)))),
    )
}
