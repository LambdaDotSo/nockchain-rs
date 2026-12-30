//! Restrained interactive terminal dashboard (`--tui`) backed by `ratatui` + `crossterm`.
//!
//! Designed with monochrome/ivory hairline typography and zero visual clutter.

use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use nockr_mempool::Mempool;
use nockr_p2p::P2pHandle;
use nockr_storage::NockrStore;
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Row, Table, Wrap};
use ratatui::Terminal;
use tokio::sync::watch;

const LOG_BUFFER_CAP: usize = 200;

/// Shared bounded log ring buffer used to display live `tracing` output inside `--tui`.
#[derive(Clone, Default)]
pub struct TuiLogBuffer {
    inner: Arc<Mutex<VecDeque<String>>>,
}

impl TuiLogBuffer {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(VecDeque::with_capacity(LOG_BUFFER_CAP))),
        }
    }

    pub fn push_line(&self, line: String) {
        let mut guard = self.inner.lock();
        if guard.len() >= LOG_BUFFER_CAP {
            guard.pop_front();
        }
        guard.push_back(line);
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.inner.lock().iter().cloned().collect()
    }
}

pub struct TuiLogWriter {
    buf: Vec<u8>,
    ring: TuiLogBuffer,
}

impl Write for TuiLogWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for TuiLogWriter {
    fn drop(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        let s = String::from_utf8_lossy(&self.buf)
            .trim_end_matches(&['\r', '\n'][..])
            .to_string();
        if !s.is_empty() {
            self.ring.push_line(s);
        }
    }
}

#[derive(Clone)]
pub struct TuiMakeWriter {
    ring: TuiLogBuffer,
}

impl TuiMakeWriter {
    pub fn new(ring: TuiLogBuffer) -> Self {
        Self { ring }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for TuiMakeWriter {
    type Writer = TuiLogWriter;

    fn make_writer(&'a self) -> Self::Writer {
        TuiLogWriter {
            buf: Vec::with_capacity(160),
            ring: self.ring.clone(),
        }
    }
}

/// Static configuration shown in the TUI metadata table.
pub struct TuiContext {
    pub store: Arc<NockrStore>,
    pub mempool: Arc<Mempool>,
    pub p2p: P2pHandle,
    pub ai_backend: String,
    pub storage_mode: String,
    pub durability: String,
    pub grpc_addr: String,
    pub http_addr: String,
    pub logs: TuiLogBuffer,
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, LeaveAlternateScreen);
    }
}

/// Run the interactive terminal dashboard until the user presses `q` / `Ctrl+C`
/// or an external shutdown signal arrives on `shutdown_rx`.
pub fn run_tui_blocking(
    ctx: TuiContext,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let started = Instant::now();
    let border_style = Style::default().fg(Color::DarkGray);
    let title_style = Style::default()
        .fg(Color::Rgb(235, 226, 200))
        .add_modifier(Modifier::BOLD);
    let key_style = Style::default().fg(Color::Gray);
    let val_style = Style::default().fg(Color::White);

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let _ = shutdown_rx.has_changed();

        let p2p_stats = ctx.p2p.stats();
        let st_stats = ctx.store.stats().unwrap_or_default();
        let mempool_len = ctx.mempool.stats().tx_count;
        let uptime = started.elapsed().as_secs();
        let tip_h = st_stats.tip_height.unwrap_or(0);
        let target_h = p2p_stats.sync_progress.highest_seen_height;
        let ratio = if target_h > 0 {
            (tip_h as f64 / target_h as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bps = p2p_stats.sync_progress.last_batch_blocks_per_sec;
        let eta_str = if target_h > tip_h && bps > 0.1 {
            format_duration(((target_h - tip_h) as f64 / bps) as u64)
        } else if target_h > 0 && tip_h >= target_h {
            "synced".to_string()
        } else {
            "calculating".to_string()
        };
        let tip_hash = st_stats
            .tip_hash
            .map(|d| d.to_base58())
            .unwrap_or_else(|| "none".to_string());
        let logs = ctx.logs.snapshot();

        terminal.draw(|f| {
            let area = f.area();
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(3),
                    Constraint::Length(9),
                    Constraint::Min(6),
                ])
                .split(area);

            // Header bar
            let hdr_text = Line::from(vec![
                Span::styled(
                    format!(" nockchain-rs v{} ", env!("CARGO_PKG_VERSION")),
                    title_style,
                ),
                Span::styled(" audit pending ", Style::default().fg(Color::Yellow)),
                Span::styled(" | ", border_style),
                Span::styled(format!("peer {} ", truncate_mid(&p2p_stats.local_peer_id, 18)), key_style),
                Span::styled(" | ", border_style),
                Span::styled(format!("uptime {} ", format_duration(uptime)), key_style),
                Span::styled(" | ", border_style),
                Span::styled("q: quit", key_style),
            ]);
            let header = Paragraph::new(hdr_text).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(border_style),
            );
            f.render_widget(header, chunks[0]);

            // Sync progress bar
            let gauge_label = format!(
                "{} / {}  ({:.2}%)  {:.1} blk/s  stage: {:?}  eta: {}",
                format_u64(tip_h),
                format_u64(target_h),
                ratio * 100.0,
                bps,
                p2p_stats.sync_progress.stage,
                eta_str
            );
            let gauge = Gauge::default()
                .block(
                    Block::default()
                        .title(Span::styled(" Sync ", title_style))
                        .borders(Borders::ALL)
                        .border_style(border_style),
                )
                .gauge_style(Style::default().fg(Color::Rgb(218, 208, 182)).bg(Color::Rgb(32, 35, 42)))
                .ratio(ratio)
                .label(gauge_label);
            f.render_widget(gauge, chunks[1]);

            // 2-column telemetry
            let mid = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
                .split(chunks[2]);

            let left_rows = vec![
                Row::new(vec![
                    Span::styled("tip_hash", key_style),
                    Span::styled(truncate_mid(&tip_hash, 30), val_style),
                ]),
                Row::new(vec![
                    Span::styled("live_utxos", key_style),
                    Span::styled(format_u64(st_stats.live_utxo_count), val_style),
                ]),
                Row::new(vec![
                    Span::styled("disk_total", key_style),
                    Span::styled(
                        format!(
                            "{}  (mdbx {}, zstd {:.2}x)",
                            format_bytes(st_stats.total_disk_bytes),
                            format_bytes(st_stats.mdbx_file_bytes),
                            st_stats.compression_ratio
                        ),
                        val_style,
                    ),
                ]),
                Row::new(vec![
                    Span::styled("storage", key_style),
                    Span::styled(format!("{} / {}", ctx.storage_mode, ctx.durability), val_style),
                ]),
                Row::new(vec![
                    Span::styled("mempool", key_style),
                    Span::styled(format!("{mempool_len} pending txs"), val_style),
                ]),
            ];
            let left_table = Table::new(
                left_rows,
                [Constraint::Length(13), Constraint::Min(20)],
            )
            .block(
                Block::default()
                    .title(Span::styled(" Chain & Storage ", title_style))
                    .borders(Borders::ALL)
                    .border_style(border_style),
            );
            f.render_widget(left_table, mid[0]);

            let right_rows = vec![
                Row::new(vec![
                    Span::styled("peers", key_style),
                    Span::styled(
                        format!(
                            "{} mainnet / {} connected",
                            p2p_stats.mainnet_peers, p2p_stats.connected_peers
                        ),
                        if p2p_stats.mainnet_peers > 0 {
                            Style::default().fg(Color::Green)
                        } else {
                            Style::default().fg(Color::Yellow)
                        },
                    ),
                ]),
                Row::new(vec![
                    Span::styled("ai_pow", key_style),
                    Span::styled(ctx.ai_backend.clone(), val_style),
                ]),
                Row::new(vec![
                    Span::styled("grpc", key_style),
                    Span::styled(ctx.grpc_addr.clone(), val_style),
                ]),
                Row::new(vec![
                    Span::styled("http", key_style),
                    Span::styled(ctx.http_addr.clone(), val_style),
                ]),
                Row::new(vec![
                    Span::styled("committed", key_style),
                    Span::styled(
                        format_u64(p2p_stats.sync_progress.blocks_committed_total),
                        val_style,
                    ),
                ]),
            ];
            let right_table = Table::new(
                right_rows,
                [Constraint::Length(12), Constraint::Min(20)],
            )
            .block(
                Block::default()
                    .title(Span::styled(" Network & Verifier ", title_style))
                    .borders(Borders::ALL)
                    .border_style(border_style),
            );
            f.render_widget(right_table, mid[1]);

            // Logs pane
            let visible_rows = chunks[3].height.saturating_sub(2) as usize;
            let start = logs.len().saturating_sub(visible_rows);
            let log_lines: Vec<Line> = logs[start..]
                .iter()
                .map(|l| {
                    let st = if l.contains("ERROR") {
                        Style::default().fg(Color::Red)
                    } else if l.contains("WARN") {
                        Style::default().fg(Color::Yellow)
                    } else {
                        Style::default().fg(Color::Gray)
                    };
                    Line::from(Span::styled(l.as_str(), st))
                })
                .collect();
            let log_widget = Paragraph::new(log_lines)
                .wrap(Wrap { trim: false })
                .block(
                    Block::default()
                        .title(Span::styled(" Log ", title_style))
                        .borders(Borders::ALL)
                        .border_style(border_style),
                );
            f.render_widget(log_widget, chunks[3]);
        })?;

        if event::poll(Duration::from_millis(200))? {
            if let Event::Key(k) = event::read()? {
                if k.code == KeyCode::Char('q')
                    || k.code == KeyCode::Esc
                    || (k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL))
                {
                    break;
                }
            }
        }
    }

    Ok(())
}

fn format_u64(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn format_bytes(b: u64) -> String {
    let mib = b as f64 / (1024.0 * 1024.0);
    if mib >= 1024.0 {
        format!("{:.2} GiB", mib / 1024.0)
    } else {
        format!("{mib:.1} MiB")
    }
}

fn format_duration(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h {m:02}m")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

fn truncate_mid(s: &str, max_len: usize) -> String {
    if s.len() <= max_len || max_len < 7 {
        return s.to_string();
    }
    let keep = (max_len - 3) / 2;
    format!("{}...{}", &s[..keep], &s[s.len() - keep..])
}
