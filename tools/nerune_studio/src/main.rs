//! Nerune Studio — Cross-Platform Pure Rust Native Desktop IDE & Visualizer.
//!
//! Features:
//!   - Top-right vector gear button opening Display & Theme Settings (Dark / Light, UI scale,
//!     code font size, status bar toggle).
//!   - Fully responsive layouts adapting smoothly across window widths & heights with zero clipping.
//!   - 4 integrated workspaces:
//!       1. `Source <-> 3-Tier IR <-> NN IDE` (in-process Rust compiler, live 2D CPWL geometry, DAG, weights)
//!       2. `Neural Linker (T67)` (2-module `.ciir` linking + analytic l1-Farkas verification)
//!       3. `89M NABI Circuit Map` (12-layer Transformer heads/FFN pools + SHA-256 independent audit)
//!       4. `Chat & Live X-Ray` (89M chat + live Latch attention inspector linked to Tab 3)

mod engine;
mod fonts;
mod viz;

use std::collections::HashSet;
use std::f32::consts::TAU;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, RichText, Sense, Stroke,
    TextEdit, Vec2,
};
use nerune_bidir_exp::nabi_bundle::NabiBundleAuditReport;
use nerune_bidir_exp::neural_linker::ConflictPolicy;

use crate::engine::{
    CERUNE_PRESETS, CompilePipelineSnapshot, DEFAULT_CIIR_A, DEFAULT_CIIR_B_DISJOINT,
    DEFAULT_CIIR_B_OVERLAP, LinkerWorkspaceSnapshot, NabiBundleEntry, NativeChatResponse,
    compile_arir_pipeline, compile_cerune_pipeline, compile_ciir_pipeline, detect_repo_root,
    discover_nabi_bundles, link_two_ciir_modules, run_native_chat_turn, run_rust_bundle_audit,
};
use crate::viz::VizTheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiThemeMode {
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy)]
struct AppPalette {
    is_dark: bool,
    bg_root: Color32,
    bg_panel: Color32,
    bg_card: Color32,
    bg_input: Color32,
    border: Color32,
    text_primary: Color32,
    text_muted: Color32,
    accent_blue: Color32,
    accent_green: Color32,
    accent_purple: Color32,
    accent_amber: Color32,
    accent_red: Color32,
    pill_green_bg: Color32,
    pill_purple_bg: Color32,
    pill_amber_bg: Color32,
    pill_red_bg: Color32,
    pill_blue_bg: Color32,
    user_bubble_bg: Color32,
    user_bubble_border: Color32,
}

impl AppPalette {
    fn from_mode(mode: UiThemeMode) -> Self {
        match mode {
            UiThemeMode::Dark => Self {
                is_dark: true,
                bg_root: Color32::from_rgb(11, 15, 23),
                bg_panel: Color32::from_rgb(16, 22, 34),
                bg_card: Color32::from_rgb(20, 28, 44),
                bg_input: Color32::from_rgb(10, 14, 22),
                border: Color32::from_rgb(38, 50, 74),
                text_primary: Color32::from_rgb(230, 237, 247),
                text_muted: Color32::from_rgb(148, 163, 184),
                accent_blue: Color32::from_rgb(96, 165, 250),
                accent_green: Color32::from_rgb(52, 211, 153),
                accent_purple: Color32::from_rgb(192, 132, 252),
                accent_amber: Color32::from_rgb(251, 191, 36),
                accent_red: Color32::from_rgb(248, 113, 113),
                pill_green_bg: Color32::from_rgb(16, 62, 48),
                pill_purple_bg: Color32::from_rgb(46, 24, 72),
                pill_amber_bg: Color32::from_rgb(66, 46, 16),
                pill_red_bg: Color32::from_rgb(76, 20, 28),
                pill_blue_bg: Color32::from_rgb(22, 48, 84),
                user_bubble_bg: Color32::from_rgb(24, 42, 74),
                user_bubble_border: Color32::from_rgb(47, 79, 127),
            },
            UiThemeMode::Light => Self {
                is_dark: false,
                bg_root: Color32::from_rgb(241, 245, 249),
                bg_panel: Color32::from_rgb(248, 250, 252),
                bg_card: Color32::from_rgb(255, 255, 255),
                bg_input: Color32::from_rgb(248, 250, 252),
                border: Color32::from_rgb(203, 213, 225),
                text_primary: Color32::from_rgb(15, 23, 42),
                text_muted: Color32::from_rgb(71, 85, 105),
                accent_blue: Color32::from_rgb(37, 99, 235),
                accent_green: Color32::from_rgb(5, 150, 105),
                accent_purple: Color32::from_rgb(124, 58, 237),
                accent_amber: Color32::from_rgb(180, 83, 9),
                accent_red: Color32::from_rgb(220, 38, 38),
                pill_green_bg: Color32::from_rgb(209, 250, 229),
                pill_purple_bg: Color32::from_rgb(243, 232, 255),
                pill_amber_bg: Color32::from_rgb(254, 243, 199),
                pill_red_bg: Color32::from_rgb(254, 226, 226),
                pill_blue_bg: Color32::from_rgb(219, 234, 254),
                user_bubble_bg: Color32::from_rgb(219, 234, 254),
                user_bubble_border: Color32::from_rgb(147, 197, 253),
            },
        }
    }

    fn viz(&self) -> VizTheme {
        if self.is_dark {
            VizTheme::dark()
        } else {
            VizTheme::light()
        }
    }

    fn card_frame(&self) -> Frame {
        Frame::new()
            .fill(self.bg_card)
            .stroke(Stroke::new(1.0_f32, self.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
    }
}

fn apply_theme(ctx: &egui::Context, mode: UiThemeMode, zoom_factor: f32) {
    let pal = AppPalette::from_mode(mode);
    let mut visuals = if pal.is_dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.panel_fill = pal.bg_root;
    visuals.window_fill = pal.bg_panel;
    visuals.extreme_bg_color = pal.bg_input;
    visuals.faint_bg_color = pal.bg_card;
    visuals.override_text_color = Some(pal.text_primary);
    visuals.selection.bg_fill = if pal.is_dark {
        Color32::from_rgb(37, 99, 235)
    } else {
        Color32::from_rgb(191, 219, 254)
    };
    visuals.selection.stroke = Stroke::new(1.0_f32, pal.accent_blue);
    visuals.widgets.noninteractive.bg_fill = pal.bg_panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, pal.border);
    visuals.widgets.inactive.bg_fill = if pal.is_dark {
        Color32::from_rgb(26, 35, 54)
    } else {
        Color32::from_rgb(241, 245, 249)
    };
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, pal.border);
    visuals.widgets.hovered.bg_fill = if pal.is_dark {
        Color32::from_rgb(35, 48, 74)
    } else {
        Color32::from_rgb(226, 232, 240)
    };
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, pal.accent_blue);
    visuals.widgets.active.bg_fill = if pal.is_dark {
        Color32::from_rgb(37, 99, 235)
    } else {
        Color32::from_rgb(191, 219, 254)
    };

    let egui_theme = if pal.is_dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    let pref = if pal.is_dark {
        egui::ThemePreference::Dark
    } else {
        egui::ThemePreference::Light
    };
    ctx.options_mut(|o| o.theme_preference = pref);
    ctx.set_theme(egui_theme);
    ctx.set_visuals_of(egui_theme, visuals.clone());
    ctx.set_visuals(visuals);
    ctx.set_zoom_factor(zoom_factor.clamp(0.8, 1.4));

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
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

/// Draws a crisp vector gear icon button (never depends on OS emoji/symbol fonts).
fn draw_gear_button(ui: &mut egui::Ui, active: bool, pal: AppPalette) -> egui::Response {
    let size = Vec2::new(28.0, 28.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter_at(rect);

    let bg = if active {
        pal.pill_blue_bg
    } else if resp.hovered() {
        if pal.is_dark {
            Color32::from_rgb(35, 48, 74)
        } else {
            Color32::from_rgb(226, 232, 240)
        }
    } else {
        Color32::TRANSPARENT
    };
    let stroke_col = if active || resp.hovered() {
        pal.accent_blue
    } else {
        pal.text_muted
    };
    painter.rect_filled(rect, CornerRadius::same(6), bg);
    if active || resp.hovered() {
        painter.rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0_f32, pal.border),
            egui::StrokeKind::Outside,
        );
    }

    let c = rect.center();
    let r_inner = 3.2_f32;
    let r_mid = 6.2_f32;
    let r_outer = 9.0_f32;
    let teeth = 8;
    for i in 0..teeth {
        let ang = (i as f32) * TAU / (teeth as f32);
        let p0 = Pos2::new(c.x + ang.cos() * r_mid, c.y + ang.sin() * r_mid);
        let p1 = Pos2::new(c.x + ang.cos() * r_outer, c.y + ang.sin() * r_outer);
        painter.line_segment([p0, p1], Stroke::new(2.2_f32, stroke_col));
    }
    painter.circle_stroke(c, r_mid, Stroke::new(1.8_f32, stroke_col));
    painter.circle_stroke(c, r_inner, Stroke::new(1.4_f32, stroke_col));
    resp.on_hover_text("表示・テーマ設定")
}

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

struct NeruneStudioApp {
    repo_root: PathBuf,
    font_status: String,
    active_tab: WorkspaceTab,

    // --- Display & Theme Settings (Gear Panel) ---
    settings_open: bool,
    theme_mode: UiThemeMode,
    ui_zoom: f32,
    code_font_size: f32,
    show_status_bar: bool,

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
        let theme_mode = UiThemeMode::Dark;
        let ui_zoom = 1.0_f32;
        apply_theme(&cc.egui_ctx, theme_mode, ui_zoom);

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
            font_status: font_path
                .map(|s| s.replace('\\', "/"))
                .unwrap_or_else(|| "default ASCII font".to_string()),
            active_tab: WorkspaceTab::BidirectionalIde,
            settings_open: false,
            theme_mode,
            ui_zoom,
            code_font_size: 12.0,
            show_status_bar: true,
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

    fn pal(&self) -> AppPalette {
        AppPalette::from_mode(self.theme_mode)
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

    fn render_bundle_selector(&mut self, ui: &mut egui::Ui, id_salt: &str, max_w: f32) {
        if self.nabi_bundles.is_empty() {
            return;
        }
        egui::ComboBox::from_id_salt(id_salt)
            .width(max_w.clamp(200.0, 360.0))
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

    fn render_settings_window(&mut self, ctx: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let mut open = self.settings_open;
        let mut theme_changed = false;
        let pal = self.pal();
        egui::Window::new("表示・テーマ設定")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(300.0)
            .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-14.0, 48.0))
            .show(ctx, |ui| {
                ui.label(RichText::new("カラーテーマ").color(pal.text_muted).strong());
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(self.theme_mode == UiThemeMode::Dark, "Dark")
                        .clicked()
                    {
                        self.theme_mode = UiThemeMode::Dark;
                        theme_changed = true;
                    }
                    if ui
                        .selectable_label(self.theme_mode == UiThemeMode::Light, "Light")
                        .clicked()
                    {
                        self.theme_mode = UiThemeMode::Light;
                        theme_changed = true;
                    }
                });

                ui.separator();
                ui.label(RichText::new("UI スケール").color(pal.text_muted).strong());
                ui.horizontal(|ui| {
                    let s = ui.add(
                        egui::Slider::new(&mut self.ui_zoom, 0.85..=1.30)
                            .step_by(0.05)
                            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
                    );
                    if s.changed() {
                        theme_changed = true;
                    }
                    if ui.button("100%").clicked() {
                        self.ui_zoom = 1.0;
                        theme_changed = true;
                    }
                });

                ui.separator();
                ui.label(RichText::new("コード文字サイズ").color(pal.text_muted).strong());
                ui.add(egui::Slider::new(&mut self.code_font_size, 10.5..=16.0).step_by(0.5));

                ui.separator();
                ui.checkbox(&mut self.show_status_bar, "下部ステータスバーを表示");
            });
        self.settings_open = open;
        if theme_changed {
            apply_theme(ctx, self.theme_mode, self.ui_zoom);
        }
    }

    fn render_ide_col_source(&mut self, ui: &mut egui::Ui, pal: AppPalette, col_w: f32, total_h: f32) {
        let card_pad = 22.0_f32;
        let gap = 6.0_f32;
        let summary_outer = 166.0_f32;
        let summary_inner = (summary_outer - card_pad).max(120.0);
        let editor_outer = (total_h - summary_outer - gap).max(190.0);
        let editor_inner = (editor_outer - card_pad).max(160.0);

        pal.card_frame().show(ui, |ui| {
            ui.set_min_height(editor_inner);
            ui.label(RichText::new("1. Cerune Source (.ceru)").size(13.5).strong().color(pal.accent_blue));
            ui.add_space(4.0);
            let inner_h = (editor_inner - 28.0).max(120.0);
            egui::ScrollArea::vertical()
                .id_salt("src_scroll")
                .max_height(inner_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add_sized(
                        Vec2::new((col_w - 28.0).max(160.0), inner_h),
                        TextEdit::multiline(&mut self.cerune_source)
                            .font(FontId::monospace(self.code_font_size))
                            .code_editor(),
                    );
                });
        });

        ui.add_space(gap);
        pal.card_frame().show(ui, |ui| {
            ui.set_min_height(summary_inner);
            match &self.compile_result {
                Ok(snap) => {
                    ui.horizontal_wrapped(|ui| {
                        badge_pill(ui, "PASS <= 1e-12", pal.pill_green_bg, pal.accent_green);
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
                        "IR Summary:      S2 {} rules -> S1 {} planes -> Rev {}",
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
                    badge_pill(ui, "COMPILE ERROR", pal.pill_red_bg, pal.accent_red);
                    ui.add_space(4.0);
                    ui.colored_label(pal.accent_red, err);
                }
            }
        });
    }

    fn render_ide_col_ir(&mut self, ui: &mut egui::Ui, pal: AppPalette, col_w: f32, total_h: f32) {
        let card_pad = 22.0_f32;
        let gap = 6.0_f32;
        let dag_outer = (total_h * 0.34).clamp(168.0, 224.0);
        let dag_inner = (dag_outer - card_pad).max(140.0);
        let ir_outer = (total_h - dag_outer - gap).max(190.0);
        let ir_inner = (ir_outer - card_pad).max(160.0);

        pal.card_frame().show(ui, |ui| {
            ui.set_min_height(ir_inner);
            ui.label(RichText::new("2. 3-Tier IR (S2 / S1 / S0) & 逆抽出").size(13.5).strong().color(pal.accent_purple));
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ArirS2, "S2 .arir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::CiirS1, "S1 .ciir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::OpirS0, "S0 .opir");
                ui.selectable_value(&mut self.ir_view_tab, IrViewTab::ReverseCerune, "逆抽出 .ceru");
                match self.ir_view_tab {
                    IrViewTab::ArirS2 => {
                        if ui.button("再コンパイル").clicked() {
                            self.trigger_compile_from_arir();
                        }
                    }
                    IrViewTab::CiirS1 => {
                        if ui.button("リフト & 再コンパイル").clicked() {
                            self.trigger_compile_from_ciir();
                        }
                    }
                    _ => {}
                }
            });
            let inner_h = (ir_inner - 56.0).max(110.0);
            let box_sz = Vec2::new((col_w - 28.0).max(160.0), inner_h);
            match self.ir_view_tab {
                IrViewTab::ArirS2 => {
                    egui::ScrollArea::vertical().id_salt("arir_scroll").max_height(inner_h).auto_shrink([false, false]).show(ui, |ui| {
                        ui.add_sized(
                            box_sz,
                            TextEdit::multiline(&mut self.editable_arir)
                                .font(FontId::monospace(self.code_font_size - 0.5))
                                .code_editor(),
                        );
                    });
                }
                IrViewTab::CiirS1 => {
                    egui::ScrollArea::vertical().id_salt("ciir_scroll").max_height(inner_h).auto_shrink([false, false]).show(ui, |ui| {
                        ui.add_sized(
                            box_sz,
                            TextEdit::multiline(&mut self.editable_ciir)
                                .font(FontId::monospace(self.code_font_size - 0.5))
                                .code_editor(),
                        );
                    });
                }
                IrViewTab::OpirS0 => {
                    if let Ok(snap) = &self.compile_result {
                        let mut txt = snap.opir_text.clone();
                        egui::ScrollArea::vertical().id_salt("opir_scroll").max_height(inner_h).auto_shrink([false, false]).show(ui, |ui| {
                            ui.add_sized(
                                box_sz,
                                TextEdit::multiline(&mut txt)
                                    .font(FontId::monospace(self.code_font_size - 1.0))
                                    .interactive(false),
                            );
                        });
                    }
                }
                IrViewTab::ReverseCerune => {
                    if let Ok(snap) = &self.compile_result {
                        let mut txt = snap.reconstructed_cerune.clone();
                        egui::ScrollArea::vertical().id_salt("rev_scroll").max_height(inner_h).auto_shrink([false, false]).show(ui, |ui| {
                            ui.add_sized(
                                box_sz,
                                TextEdit::multiline(&mut txt)
                                    .font(FontId::monospace(self.code_font_size - 0.5))
                                    .interactive(false),
                            );
                        });
                    }
                }
            }
        });

        ui.add_space(gap);
        if let Ok(snap) = &self.compile_result {
            pal.card_frame().show(ui, |ui| {
                ui.set_min_height(dag_inner);
                ui.label(RichText::new("S0 .opir Tensor DAG").color(pal.text_muted).strong());
                ui.add_space(2.0);
                viz::draw_opir_dag(ui, &snap.opir, (dag_inner - 26.0).max(110.0), pal.viz());
            });
        }
    }

    fn render_ide_col_model(&mut self, ui: &mut egui::Ui, pal: AppPalette, col_w: f32, total_h: f32) {
        let model_inner = (total_h - 22.0).max(320.0);
        pal.card_frame().show(ui, |ui| {
            ui.set_min_height(model_inner);
            ui.label(RichText::new("3. Model Geometry & Weights").size(13.5).strong().color(pal.accent_green));
            ui.add_space(4.0);
            if let Ok(snap) = &self.compile_result {
                let side = (col_w - 36.0)
                    .min((model_inner * 0.45).max(175.0))
                    .clamp(175.0, 310.0);
                ui.vertical_centered(|ui| {
                    viz::draw_cpwl_2d_canvas(
                        ui,
                        &snap.mlp,
                        &snap.ciir.planes,
                        snap.ciir.domain_radius,
                        &mut self.probe_2d,
                        Vec2::new(side, side),
                        pal.viz(),
                    );
                });
                ui.add_space(8.0);
                ui.label(RichText::new("ReLU MLP Weights (W1 | b1 | w2)").color(pal.text_muted).strong());
                let hm_h = (model_inner - side - 102.0).max(110.0);
                viz::draw_weight_heatmap(
                    ui,
                    &snap.mlp,
                    snap.affine_units,
                    snap.hinge_units,
                    hm_h,
                    pal.viz(),
                );
            }
        });
    }

    fn ui_bidirectional_ide(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal();
        pal.card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("プリセット").color(pal.text_muted).strong());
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
                ui.label(RichText::new("fn").color(pal.text_muted));
                ui.add(TextEdit::singleline(&mut self.fn_name).desired_width(110.0));
                ui.label(RichText::new("R").color(pal.text_muted));
                ui.add(egui::DragValue::new(&mut self.domain_radius).speed(0.05).range(0.2..=5.0));
                ui.label(RichText::new("Dead").color(pal.text_muted));
                ui.add(egui::DragValue::new(&mut self.reserved_dead_lanes).range(0..=8));
                if ui
                    .button(RichText::new("コンパイル & 3層検証 (Ctrl+Enter)").color(pal.accent_green).strong())
                    .clicked()
                {
                    self.trigger_compile_from_cerune();
                }
            });
        });
        ui.add_space(6.0);

        let avail_w = ui.available_width();
        let avail_h = ui.available_height().max(420.0);

        if avail_w >= 960.0 {
            let col_w = ((avail_w - 20.0) / 3.0).max(260.0);
            ui.columns(3, |cols| {
                self.render_ide_col_source(&mut cols[0], pal, col_w, avail_h);
                self.render_ide_col_ir(&mut cols[1], pal, col_w, avail_h);
                self.render_ide_col_model(&mut cols[2], pal, col_w, avail_h);
            });
        } else {
            // Responsive stacked layout for narrow windows
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                self.render_ide_col_source(ui, pal, avail_w, 420.0);
                ui.add_space(8.0);
                self.render_ide_col_ir(ui, pal, avail_w, 460.0);
                ui.add_space(8.0);
                self.render_ide_col_model(ui, pal, avail_w, 520.0);
            });
        }
    }

    fn ui_neural_linker(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal();
        pal.card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Neural Linker プリセット").color(pal.text_muted).strong());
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
                ui.label(RichText::new("ポリシー").color(pal.text_muted));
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
                if ui.button(RichText::new("リンク実行").color(pal.accent_green).strong()).clicked() {
                    self.trigger_link();
                }
            });
        });
        ui.add_space(6.0);

        let avail_w = ui.available_width();
        let avail_h = ui.available_height().max(400.0);
        let render_left = |ui: &mut egui::Ui, a: &mut String, b: &mut String, fs: f32, w: f32| {
            let each_h = ((avail_h - 90.0) * 0.5).clamp(140.0, 260.0);
            pal.card_frame().show(ui, |ui| {
                ui.label(RichText::new("Object A (.ciir)").color(pal.accent_blue).strong());
                ui.add_sized(
                    Vec2::new((w - 28.0).max(200.0), each_h),
                    TextEdit::multiline(a).font(FontId::monospace(fs)).code_editor(),
                );
                ui.add_space(8.0);
                ui.label(RichText::new("Object B (.ciir)").color(pal.accent_purple).strong());
                ui.add_sized(
                    Vec2::new((w - 28.0).max(200.0), each_h),
                    TextEdit::multiline(b).font(FontId::monospace(fs)).code_editor(),
                );
            });
        };

        let render_right = |ui: &mut egui::Ui, res: &Result<LinkerWorkspaceSnapshot, String>, rad: f64, probe: &mut [f64; 2], w: f32| {
            pal.card_frame().show(ui, |ui| {
                ui.set_min_height((avail_h - 20.0).max(320.0));
                ui.label(RichText::new("リンク検証 & 合成ジオメトリ").size(14.0).strong().color(pal.accent_green));
                ui.add_space(4.0);
                match res {
                    Ok(snap) => {
                        ui.horizontal_wrapped(|ui| {
                            if snap.farkas_disjoint {
                                badge_pill(ui, "T67 FARKAS DISJOINT", pal.pill_green_bg, pal.accent_green);
                                ui.label("全入力空間 [-R, R]^d で同時発火不能（衝突ゼロ証明済）");
                            } else {
                                badge_pill(ui, "NO T67 CERTIFICATE", pal.pill_amber_bg, pal.accent_amber);
                                ui.label("発火領域が重なる可能性あり");
                            }
                        });
                        ui.add_space(8.0);
                        match &snap.link_result {
                            Ok(r) => {
                                ui.monospace(format!(
                                    "Link PASS · max_err={:.2e} · joint_leakage={:.2e} · hidden_dim={}",
                                    r.report.max_abs_err_all,
                                    r.report.max_abs_leakage_on_joint_invariant,
                                    r.allocator.model.hidden_dim
                                ));
                                ui.add_space(8.0);
                                let mut combined = snap.obj_a.planes.clone();
                                combined.extend(snap.obj_b.planes.clone());
                                let side = (w - 40.0).min(avail_h - 150.0).clamp(200.0, 360.0);
                                ui.vertical_centered(|ui| {
                                    viz::draw_cpwl_2d_canvas(
                                        ui,
                                        &r.allocator.model,
                                        &combined,
                                        rad,
                                        probe,
                                        Vec2::new(side, side),
                                        pal.viz(),
                                    );
                                });
                            }
                            Err(err) => {
                                badge_pill(ui, "FAIL-CLOSED REJECTED", pal.pill_red_bg, pal.accent_red);
                                ui.add_space(4.0);
                                ui.colored_label(pal.accent_red, err);
                                ui.add_space(4.0);
                                ui.colored_label(
                                    pal.text_muted,
                                    "重なりを許容して線形合成したい場合は「AllowAdditive」に切り替えてください。",
                                );
                            }
                        }
                    }
                    Err(e) => {
                        ui.colored_label(pal.accent_red, format!("Parse error: {e}"));
                    }
                }
            });
        };

        if avail_w >= 880.0 {
            let half_w = (avail_w - 16.0) * 0.5;
            ui.columns(2, |cols| {
                render_left(&mut cols[0], &mut self.linker_ciir_a, &mut self.linker_ciir_b, self.code_font_size, half_w);
                render_right(&mut cols[1], &self.linker_result, self.linker_radius, &mut self.linker_probe_2d, half_w);
            });
        } else {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                render_left(ui, &mut self.linker_ciir_a, &mut self.linker_ciir_b, self.code_font_size, avail_w);
                ui.add_space(8.0);
                render_right(ui, &self.linker_result, self.linker_radius, &mut self.linker_probe_2d, avail_w);
            });
        }
    }

    fn ui_nabi_circuit_map(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal();
        if self.nabi_bundles.is_empty() {
            pal.card_frame().show(ui, |ui| {
                ui.colored_label(
                    pal.accent_amber,
                    format!(
                        "展開済みバンドルが見つかりません（検索先: {}）",
                        self.repo_root.join("artifacts").join("models").display().to_string().replace('\\', "/")
                    ),
                );
            });
            return;
        }

        let avail_w = ui.available_width();
        pal.card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("89M バンドル").color(pal.text_muted).strong());
                self.render_bundle_selector(ui, "nabi_bundle_combo", avail_w * 0.32);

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
        pal.card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                badge_pill(ui, &entry.badge, pal.pill_purple_bg, pal.accent_purple);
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
                                pal.pill_green_bg,
                                pal.accent_green,
                            );
                        }
                        Err(err) => {
                            badge_pill(ui, "AUDIT FAILED", pal.pill_red_bg, pal.accent_red);
                            ui.colored_label(pal.accent_red, err);
                        }
                    }
                }
            });
            ui.add_space(6.0);
            viz::draw_nabi_circuit_map(ui, &entry, self.selected_pipeline_idx, &self.live_fired_symbols, pal.viz());
        });
        ui.add_space(6.0);

        let rem_h = (ui.available_height() - 26.0).max(140.0);
        ui.columns(2, |cols| {
            pal.card_frame().show(&mut cols[0], |ui| {
                ui.label(RichText::new("リンク済みスキル（クリックで配線ハイライト）").color(pal.accent_blue).strong());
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

            pal.card_frame().show(&mut cols[1], |ui| {
                ui.label(RichText::new("NABI Latch / SR-Latch / BOS-Clock 仕様 & Lean 4 契約").color(pal.accent_purple).strong());
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("latch_meta_scroll")
                    .max_height(rem_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if let Some(meta) = &entry.manifest.skill_manifest_meta {
                            for (idx, lh) in meta.nabi_latch_heads.iter().enumerate() {
                                Frame::new()
                                    .fill(pal.bg_input)
                                    .stroke(Stroke::new(1.0_f32, pal.border))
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
                                            badge_pill(ui, &format!("Latch[{idx}]"), pal.pill_purple_bg, pal.accent_purple);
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
                                        ui.colored_label(pal.accent_green, thm);
                                    });
                                ui.add_space(4.0);
                            }
                        } else {
                            ui.colored_label(pal.text_muted, "このバンドルに NABI Latch メタデータはありません。");
                        }
                    });
            });
        });
    }

    fn render_chat_xray_panel(&mut self, ui: &mut egui::Ui) {
        let pal = self.pal();
        ui.label(RichText::new("NABI X-Ray ライブ診断").size(14.5).strong().color(pal.accent_purple));
        ui.add_space(4.0);

        let selected = self
            .selected_chat_idx
            .and_then(|i| self.chat_bubbles.get(i))
            .or_else(|| self.chat_bubbles.last())
            .cloned();

        let Some(bubble) = selected else {
            pal.card_frame().show(ui, |ui| {
                ui.colored_label(
                    pal.text_muted,
                    "応答を生成すると、ここに Latch ヘッドの注意重み（BOS / SET / RESET）や発火スキルが表示されます。",
                );
            });
            return;
        };

        match &bubble.response {
            Ok(r) => {
                pal.card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        badge_pill(
                            ui,
                            if r.telemetry.sha256_verified { "SHA-256 VERIFIED" } else { "UNVERIFIED" },
                            pal.pill_green_bg,
                            pal.accent_green,
                        );
                        if r.telemetry.zero_dead_lane_fires {
                            badge_pill(ui, "IDLE · 0 FIRE", pal.pill_green_bg, pal.accent_green);
                        } else {
                            badge_pill(ui, "NABI ACTIVE", pal.pill_purple_bg, pal.accent_purple);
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
                pal.card_frame().show(ui, |ui| {
                    ui.label(RichText::new("Latch / Watch / Clock ヘッド状態").color(pal.accent_blue).strong());
                    ui.add_space(4.0);
                    if r.telemetry.latch_attention.is_empty() {
                        ui.colored_label(pal.text_muted, "Latch ヘッドなし（素モデル / 単発パイプライン）");
                    } else {
                        for lh in &r.telemetry.latch_attention {
                            Frame::new()
                                .fill(pal.bg_input)
                                .stroke(Stroke::new(1.0_f32, pal.border))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    let (pill_bg, pill_fg) = if lh.state.contains("IDLE") {
                                        (pal.bg_card, pal.text_muted)
                                    } else if lh.state.contains("UNLATCHED") {
                                        (pal.pill_amber_bg, pal.accent_amber)
                                    } else if lh.state.contains("CLOCK") {
                                        (pal.pill_blue_bg, pal.accent_blue)
                                    } else {
                                        (pal.pill_green_bg, pal.accent_green)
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
                pal.card_frame().show(ui, |ui| {
                    ui.label(RichText::new("発火スキル").color(pal.accent_purple).strong());
                    ui.add_space(4.0);
                    if r.telemetry.fired_skills.is_empty() {
                        ui.colored_label(pal.accent_green, "発火スキルなし（素モデル出力）");
                    } else {
                        for sk in &r.telemetry.fired_skills {
                            ui.horizontal_wrapped(|ui| {
                                badge_pill(ui, &sk.symbol, pal.pill_purple_bg, pal.accent_purple);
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
                pal.card_frame().show(ui, |ui| {
                    badge_pill(ui, "WORKER ERROR", pal.pill_red_bg, pal.accent_red);
                    ui.add_space(4.0);
                    ui.colored_label(pal.accent_red, err);
                });
            }
        }
    }

    fn ui_live_chat_xray(&mut self, ctx: &egui::Context) {
        let pal = self.pal();
        let screen_w = ctx.screen_rect().width();
        let xray_w = (screen_w * 0.29).clamp(260.0, 380.0);

        // Right X-Ray inspector panel (proportional responsive width)
        egui::SidePanel::right("chat_xray_panel")
            .resizable(true)
            .default_width(xray_w)
            .min_width(240.0)
            .max_width((screen_w * 0.45).max(300.0))
            .frame(
                Frame::new()
                    .fill(pal.bg_panel)
                    .inner_margin(Margin::same(12))
                    .stroke(Stroke::new(1.0_f32, pal.border)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    self.render_chat_xray_panel(ui);
                });
            });

        // Bottom-pinned composer (clean, NO example prompt text!)
        egui::TopBottomPanel::bottom("chat_composer_panel")
            .frame(
                Frame::new()
                    .fill(pal.bg_panel)
                    .inner_margin(Margin::symmetric(14, 10))
                    .stroke(Stroke::new(1.0_f32, pal.border)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let busy = self.chat_rx.is_some();
                    let input_w = (ui.available_width() - 94.0).max(140.0);
                    let resp = ui.add_sized(
                        [input_w, 34.0],
                        TextEdit::singleline(&mut self.chat_input)
                            .font(FontId::proportional(13.5)),
                    );
                    let enter_pressed = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let send_clicked = ui
                        .add_enabled(
                            !busy,
                            egui::Button::new(RichText::new("送信").strong()).min_size(Vec2::new(80.0, 34.0)),
                        )
                        .clicked();
                    if (enter_pressed || send_clicked) && !self.chat_input.trim().is_empty() && !busy {
                        let q = std::mem::take(&mut self.chat_input);
                        self.send_chat_prompt(q);
                    }
                });
            });

        // Center chat pane
        egui::CentralPanel::default()
            .frame(Frame::new().fill(pal.bg_root).inner_margin(Margin::same(12)))
            .show(ctx, |ui| {
                if self.nabi_bundles.is_empty() {
                    pal.card_frame().show(ui, |ui| {
                        ui.colored_label(pal.accent_amber, "artifacts/models/ に展開済みモデルがありません。");
                    });
                    return;
                }

                let avail_w = ui.available_width();
                pal.card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("モデル").color(pal.text_muted).strong());
                        self.render_bundle_selector(ui, "chat_bundle_combo", avail_w * 0.42);
                        ui.checkbox(&mut self.chat_multi_turn, "マルチターン履歴");
                        ui.label(RichText::new("max_tok").color(pal.text_muted));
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
                        ui.label(RichText::new("プリセット").color(pal.text_muted));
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

                egui::ScrollArea::vertical()
                    .id_salt("native_chat_scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for (idx, b) in self.chat_bubbles.iter().enumerate() {
                            let is_sel = self.selected_chat_idx == Some(idx);
                            Frame::new()
                                .fill(pal.user_bubble_bg)
                                .stroke(Stroke::new(1.0_f32, pal.user_bubble_border))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(RichText::new("User").color(pal.accent_blue).size(11.0).strong());
                                    ui.label(RichText::new(&b.user).size(14.0).color(pal.text_primary));
                                });
                            ui.add_space(4.0);

                            let card_border = if is_sel { pal.accent_blue } else { pal.border };
                            let card_resp = Frame::new()
                                .fill(pal.bg_card)
                                .stroke(Stroke::new(if is_sel { 1.6_f32 } else { 1.0_f32 }, card_border))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::same(12))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new(&b.bundle_name).color(pal.accent_blue).size(11.5).strong());
                                        if let Ok(r) = &b.response {
                                            if r.telemetry.zero_dead_lane_fires {
                                                badge_pill(ui, "IDLE · 0 fire", pal.pill_green_bg, pal.accent_green);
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
                                                    pal.pill_purple_bg,
                                                    pal.accent_purple,
                                                );
                                            }
                                        }
                                    });
                                    ui.add_space(6.0);
                                    match &b.response {
                                        Ok(r) => {
                                            ui.label(RichText::new(&r.decoded_text).size(14.5).color(pal.text_primary));
                                            ui.add_space(6.0);
                                            ui.colored_label(
                                                pal.text_muted,
                                                format!(
                                                    "stop={} · {} tok · {:.1} tok/s · prefill {:.0}ms",
                                                    r.stop_reason, r.generated_tokens, r.tok_per_sec, r.prefill_ms
                                                ),
                                            );
                                        }
                                        Err(err) => {
                                            ui.colored_label(pal.accent_red, format!("Error: {err}"));
                                        }
                                    }
                                })
                                .response
                                .interact(Sense::click());
                            if card_resp.clicked() {
                                self.selected_chat_idx = Some(idx);
                            }
                            ui.add_space(10.0);
                        }

                        if let Some((bname, q, _)) = &self.chat_rx {
                            pal.card_frame().show(ui, |ui| {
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
        let pal = self.pal();

        if self.active_tab == WorkspaceTab::BidirectionalIde
            && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Enter))
        {
            self.trigger_compile_from_cerune();
        }

        // Top Navigation Bar with right-aligned vector Gear Settings button
        egui::TopBottomPanel::top("top_nav")
            .frame(
                Frame::new()
                    .fill(pal.bg_panel)
                    .inner_margin(Margin::symmetric(14, 7))
                    .stroke(Stroke::new(1.0_f32, pal.border)),
            )
            .show(ctx, |ui| {
                let row_w = ui.available_width();
                let gear_reserve = 38.0_f32;
                ui.horizontal_top(|ui| {
                    ui.allocate_ui(Vec2::new((row_w - gear_reserve).max(160.0), 0.0), |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Nerune Studio").size(15.5).strong().color(pal.accent_blue));
                            ui.separator();
                            ui.selectable_value(&mut self.active_tab, WorkspaceTab::BidirectionalIde, "1. Source <-> 3-Tier IR <-> NN IDE");
                            ui.selectable_value(&mut self.active_tab, WorkspaceTab::NeuralLinker, "2. Neural Linker (T67)");
                            ui.selectable_value(&mut self.active_tab, WorkspaceTab::NabiCircuitMap, "3. 89M NABI Circuit Map");
                            ui.selectable_value(&mut self.active_tab, WorkspaceTab::LiveChatXray, "4. Chat & Live X-Ray");
                        });
                    });
                    ui.with_layout(Layout::right_to_left(egui::Align::Min), |ui| {
                        if draw_gear_button(ui, self.settings_open, pal).clicked() {
                            self.settings_open = !self.settings_open;
                        }
                    });
                });
            });

        if self.show_status_bar {
            egui::TopBottomPanel::bottom("status_bar")
                .frame(
                    Frame::new()
                        .fill(pal.bg_panel)
                        .inner_margin(Margin::symmetric(14, 5))
                        .stroke(Stroke::new(1.0_f32, pal.border)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let repo_clean = self.repo_root.display().to_string().replace('\\', "/");
                        ui.colored_label(pal.text_muted, format!("Repo: {repo_clean}"));
                        ui.separator();
                        ui.colored_label(pal.text_muted, format!("Font: {}", self.font_status));
                        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                            let mode_lbl = if pal.is_dark { "Dark" } else { "Light" };
                            ui.colored_label(
                                pal.accent_green,
                                format!("Pure Rust egui/eframe · {mode_lbl} · {:.0}%", self.ui_zoom * 100.0),
                            );
                        });
                    });
                });
        }

        if self.active_tab == WorkspaceTab::LiveChatXray {
            self.ui_live_chat_xray(ctx);
        } else {
            egui::CentralPanel::default()
                .frame(Frame::new().fill(pal.bg_root).inner_margin(Margin::same(10)))
                .show(ctx, |ui| match self.active_tab {
                    WorkspaceTab::BidirectionalIde => self.ui_bidirectional_ide(ui),
                    WorkspaceTab::NeuralLinker => self.ui_neural_linker(ui),
                    WorkspaceTab::NabiCircuitMap => self.ui_nabi_circuit_map(ui),
                    WorkspaceTab::LiveChatXray => {}
                });
        }

        self.render_settings_window(ctx);
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1420.0, 880.0])
            .with_min_inner_size([720.0, 520.0])
            .with_title("Nerune Studio — Source <-> IR <-> Model IDE"),
        ..Default::default()
    };
    eframe::run_native(
        "Nerune Studio",
        options,
        Box::new(|cc| Ok(Box::new(NeruneStudioApp::new(cc)))),
    )
}
