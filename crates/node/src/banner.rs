//! Terminal boot banner (native inline Kitty/iTerm2 PNG with Braille fallback)
//! and Reth-style aligned startup summary for `nockchain-rs`.

use std::io::{self, IsTerminal, Write};

use base64::Engine;

use crate::banner_art::{
    BANNER_CLI_PNG, BRAILLE_COMPACT_ANSI, BRAILLE_COMPACT_PLAIN, BRAILLE_WIDE_ANSI,
    BRAILLE_WIDE_PLAIN, COMPACT_COLS, LAMBDA_BRAILLE_MARK, LAMBDA_CLI_PNG, WIDE_COLS,
};

const MOTTO_WIDE: &str = "Q U I D Q U I D   C O R R U M P I   P O T E S T ,   C O R R U M P E T U R .";
const MOTTO_COMPACT: &str = "QUIDQUID CORRUMPI POTEST, CORRUMPETUR.";

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum GraphicsProtocol {
    Kitty,
    ITerm2,
    None,
}

fn detect_graphics_protocol() -> GraphicsProtocol {
    // Never emit inline graphics escape sequences over tmux, screen, or SSH tunnels.
    if std::env::var_os("TMUX").is_some()
        || std::env::var_os("STY").is_some()
        || std::env::var_os("SSH_CONNECTION").is_some()
        || std::env::var_os("SSH_TTY").is_some()
    {
        return GraphicsProtocol::None;
    }

    if std::env::var_os("KITTY_WINDOW_ID").is_some()
        || std::env::var_os("GHOSTTY_RESOURCES_DIR").is_some()
    {
        return GraphicsProtocol::Kitty;
    }
    if let Ok(term) = std::env::var("TERM") {
        if term.contains("kitty") || term.contains("ghostty") {
            return GraphicsProtocol::Kitty;
        }
    }
    if let Ok(prog) = std::env::var("TERM_PROGRAM") {
        if prog.eq_ignore_ascii_case("ghostty") || prog.eq_ignore_ascii_case("WezTerm") {
            return GraphicsProtocol::Kitty;
        }
        if prog.eq_ignore_ascii_case("iTerm.app") {
            return GraphicsProtocol::ITerm2;
        }
    }
    GraphicsProtocol::None
}

fn color_enabled() -> bool {
    std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM")
            .map(|t| t != "dumb")
            .unwrap_or(true)
}

fn terminal_cols() -> usize {
    crossterm::terminal::size()
        .map(|(w, _)| usize::from(w))
        .unwrap_or(100)
}

fn pad_center(text: &str, visual_width: usize, canvas_width: usize) -> String {
    if canvas_width <= visual_width {
        return text.to_string();
    }
    let left = (canvas_width - visual_width) / 2;
    format!("{}{}", " ".repeat(left), text)
}

fn emit_kitty_png(out: &mut impl Write, png_bytes: &[u8], cols: usize, rows: usize, left_pad: usize) -> io::Result<()> {
    let encoded = base64::engine::general_purpose::STANDARD.encode(png_bytes);
    let chunks: Vec<&[u8]> = encoded.as_bytes().chunks(4096).collect();
    if left_pad > 0 {
        write!(out, "{}", " ".repeat(left_pad))?;
    }
    for (idx, chunk) in chunks.iter().enumerate() {
        let more = usize::from(idx + 1 < chunks.len());
        let payload = std::str::from_utf8(chunk).unwrap_or("");
        if idx == 0 {
            write!(
                out,
                "\x1b_Ga=T,f=100,t=d,c={cols},r={rows},q=2,m={more};{payload}\x1b\\"
            )?;
        } else {
            write!(out, "\x1b_Gm={more};{payload}\x1b\\")?;
        }
    }
    writeln!(out)
}

fn emit_iterm2_png(out: &mut impl Write, png_bytes: &[u8], cols: usize, left_pad: usize) -> io::Result<()> {
    let encoded = base64::engine::general_purpose::STANDARD.encode(png_bytes);
    if left_pad > 0 {
        write!(out, "{}", " ".repeat(left_pad))?;
    }
    writeln!(
        out,
        "\x1b]1337;File=inline=1;width={cols};preserveAspectRatio=1;size={}:{encoded}\x07",
        png_bytes.len()
    )
}

/// Render the `nockchain-rs` boot banner to stderr when running on an interactive TTY.
///
/// Uses native inline graphics (Kitty/Ghostty/WezTerm/iTerm2) when supported and falls back
/// cleanly to the 208x88 HD Unicode Braille silverplate relief everywhere else.
pub fn print_boot_banner(no_banner: bool, json_logs: bool) {
    if no_banner || json_logs || !io::stderr().is_terminal() {
        return;
    }

    let color = color_enabled();
    let cols = terminal_cols();
    let proto = if color {
        detect_graphics_protocol()
    } else {
        GraphicsProtocol::None
    };

    let wide = cols >= WIDE_COLS + 2;
    let canvas_w = if wide { WIDE_COLS } else { COMPACT_COLS.min(cols) };
    let ivory = if color { "\x1b[1;38;2;242;232;208m" } else { "" };
    let silver = if color { "\x1b[38;2;196;190;176m" } else { "" };
    let muted = if color { "\x1b[38;2;130;134;142m" } else { "" };
    let rule_col = if color { "\x1b[38;2;72;76;86m" } else { "" };
    let reset = if color { "\x1b[0m" } else { "" };

    let mut out = io::stderr().lock();
    let _ = writeln!(out);

    match proto {
        GraphicsProtocol::Kitty => {
            let img_cols = canvas_w.min(92);
            let img_rows = (img_cols / 6).max(11);
            let left_pad = canvas_w.saturating_sub(img_cols) / 2;
            let _ = emit_kitty_png(&mut out, BANNER_CLI_PNG, img_cols, img_rows, left_pad);
        }
        GraphicsProtocol::ITerm2 => {
            let img_cols = canvas_w.min(92);
            let left_pad = canvas_w.saturating_sub(img_cols) / 2;
            let _ = emit_iterm2_png(&mut out, BANNER_CLI_PNG, img_cols, left_pad);
        }
        GraphicsProtocol::None => {
            let lines = match (wide, color) {
                (true, true) => BRAILLE_WIDE_ANSI,
                (true, false) => BRAILLE_WIDE_PLAIN,
                (false, true) => BRAILLE_COMPACT_ANSI,
                (false, false) => BRAILLE_COMPACT_PLAIN,
            };
            let _ = writeln!(out, "{rule_col}{}{reset}", "─".repeat(canvas_w));
            for line in lines {
                let _ = writeln!(out, "{line}");
            }
            let _ = writeln!(out, "{rule_col}{}{reset}", "─".repeat(canvas_w));
        }
    }

    let _ = writeln!(out);
    let motto = if canvas_w >= MOTTO_WIDE.len() {
        MOTTO_WIDE
    } else {
        MOTTO_COMPACT
    };
    let _ = writeln!(
        out,
        "{ivory}{}{reset}",
        pad_center(motto, motto.len(), canvas_w)
    );

    let title = format!("nockchain-rs  v{}", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(
        out,
        "\n{silver}{}{reset}",
        pad_center(&title, title.len(), canvas_w)
    );

    match proto {
        GraphicsProtocol::Kitty => {
            let _ = writeln!(out);
            let by_lbl = "by";
            let _ = writeln!(
                out,
                "{muted}{}{reset}",
                pad_center(by_lbl, by_lbl.len(), canvas_w)
            );
            let logo_cols = 14;
            let left_pad = canvas_w.saturating_sub(logo_cols) / 2;
            let _ = emit_kitty_png(&mut out, LAMBDA_CLI_PNG, logo_cols, 2, left_pad);
        }
        GraphicsProtocol::ITerm2 => {
            let _ = writeln!(out);
            let by_lbl = "by";
            let _ = writeln!(
                out,
                "{muted}{}{reset}",
                pad_center(by_lbl, by_lbl.len(), canvas_w)
            );
            let logo_cols = 14;
            let left_pad = canvas_w.saturating_sub(logo_cols) / 2;
            let _ = emit_iterm2_png(&mut out, LAMBDA_CLI_PNG, logo_cols, left_pad);
        }
        GraphicsProtocol::None => {
            // Centered 3-row colophon: `by  <6-col Braille (λ)>  Lambda / Collective` (visual width 22)
            let colophon_w = 22;
            let pad = " ".repeat(canvas_w.saturating_sub(colophon_w) / 2);
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "{pad}    {ivory}{}{reset}  {silver}Lambda{reset}",
                LAMBDA_BRAILLE_MARK[0]
            );
            let _ = writeln!(
                out,
                "{pad}{muted}by{reset}  {ivory}{}{reset}  {silver}Collective{reset}",
                LAMBDA_BRAILLE_MARK[1]
            );
            let _ = writeln!(
                out,
                "{pad}    {ivory}{}{reset}",
                LAMBDA_BRAILLE_MARK[2]
            );
        }
    }

    let _ = writeln!(out);
    let _ = out.flush();
}

/// Structured startup metadata rendered in a clean Reth-style aligned key/value table.
pub struct StartupSummary {
    pub network: String,
    pub peer_id: String,
    pub tip_height: Option<u64>,
    pub storage_mode: String,
    pub durability: String,
    pub data_dir: String,
    pub ai_backend: String,
    pub ai_concurrency: usize,
    pub p2p_listen: String,
    pub grpc_addr: String,
    pub private_grpc_addr: Option<String>,
    pub http_addr: String,
    pub mining_enabled: bool,
}

/// Print a restrained, Reth-style startup summary block (suppressed for JSON logs or non-TTY).
pub fn print_startup_summary(info: &StartupSummary, json_logs: bool) {
    if json_logs || !io::stderr().is_terminal() {
        return;
    }
    let color = color_enabled();
    let cols = terminal_cols().clamp(72, WIDE_COLS);
    let rule_col = if color { "\x1b[38;2;72;76;86m" } else { "" };
    let key_col = if color { "\x1b[38;2;138;144;156m" } else { "" };
    let val_col = if color { "\x1b[38;2;226;228;232m" } else { "" };
    let warn_col = if color { "\x1b[38;2;224;175;104m" } else { "" };
    let reset = if color { "\x1b[0m" } else { "" };

    let tip_str = match info.tip_height {
        Some(h) => format!("{h}"),
        None => "genesis (0)".to_string(),
    };
    let priv_str = info
        .private_grpc_addr
        .as_deref()
        .unwrap_or("disabled");

    let mut out = io::stderr().lock();
    let _ = writeln!(out, "{rule_col}{}{reset}", "─".repeat(cols));
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}nockchain-rs v{}{reset}",
        "version",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {warn_col}initial public release; independent external security audit pending{reset}",
        "notice"
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}{}{reset}  {key_col}tip{reset} {val_col}{tip_str}{reset}",
        "network", info.network
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}{}{reset}",
        "peer_id", info.peer_id
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}{} ({})  dir={}{reset}",
        "storage", info.storage_mode, info.durability, info.data_dir
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}{}  ai_concurrency={}{reset}",
        "verifier", info.ai_backend, info.ai_concurrency
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}{}{reset}",
        "p2p", info.p2p_listen
    );
    let _ = writeln!(
        out,
        "  {key_col}{:<12}{reset} {val_col}public={}  private={}  http={}{reset}",
        "endpoints", info.grpc_addr, priv_str, info.http_addr
    );
    if info.mining_enabled {
        let _ = writeln!(
            out,
            "  {key_col}{:<12}{reset} {val_col}enabled{reset}",
            "mining"
        );
    }
    let _ = writeln!(out, "{rule_col}{}{reset}\n", "─".repeat(cols));
    let _ = out.flush();
}
