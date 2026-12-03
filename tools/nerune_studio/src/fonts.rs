//! Cross-platform Japanese/CJK font loader for egui (Windows / macOS / Linux).
//!
//! Inserts a unified Japanese+Latin Gothic font at index 0 of both Proportional and
//! Monospace families so ASCII and Japanese glyphs share the exact same baseline and
//! vertical metrics, while retaining egui's bundled fonts as fallback for math/symbol glyphs.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};

const PROPORTIONAL_CANDIDATES: &[&str] = &[
    // Windows (Universal Design Gothic & Meiryo have clean unified Latin+Japanese baselines)
    r"C:\Windows\Fonts\BIZ-UDGothicR.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\YuGothR.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    // macOS
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    // Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
];

/// Configures `egui` with unified-baseline Japanese/Latin fonts when available on the host OS.
pub fn configure_cjk_fonts(ctx: &egui::Context) -> Option<String> {
    let mut fonts = FontDefinitions::default();
    for &path_str in PROPORTIONAL_CANDIDATES {
        let p = Path::new(path_str);
        if p.exists() {
            if let Ok(bytes) = fs::read(p) {
                let key = "nerune_os_cjk".to_string();
                fonts
                    .font_data
                    .insert(key.clone(), Arc::new(FontData::from_owned(bytes)));
                // Insert at index 0 so both ASCII and Japanese share the exact same baseline.
                fonts
                    .families
                    .entry(FontFamily::Proportional)
                    .or_default()
                    .insert(0, key.clone());
                fonts
                    .families
                    .entry(FontFamily::Monospace)
                    .or_default()
                    .insert(0, key);
                ctx.set_fonts(fonts);
                return Some(path_str.to_string());
            }
        }
    }
    None
}
