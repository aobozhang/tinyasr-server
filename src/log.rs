//! Minimal leveled logger for a container-friendly stderr stream. Set `LOG_LEVEL` or `RUST_LOG`
//! to `error`, `warn`, `info` (default) or `debug`.

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const ERROR: u8 = 0;
pub const WARN: u8 = 1;
pub const INFO: u8 = 2;
pub const DEBUG: u8 = 3;

static LEVEL: AtomicU8 = AtomicU8::new(INFO);

pub fn init() {
    let raw = std::env::var("LOG_LEVEL")
        .or_else(|_| std::env::var("RUST_LOG"))
        .unwrap_or_default();
    let level = match raw.trim().to_ascii_lowercase().as_str() {
        "error" | "0" => ERROR,
        "warn" | "1" => WARN,
        "debug" | "3" => DEBUG,
        "info" | "2" | "" => INFO,
        _ => INFO,
    };
    LEVEL.store(level, Ordering::Relaxed);
}

pub fn enabled(level: u8) -> bool {
    level <= LEVEL.load(Ordering::Relaxed)
}

fn timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!(
        "{:02}:{:02}:{:02}Z",
        (secs / 3600) % 24,
        (secs / 60) % 60,
        secs % 60
    )
}

pub fn emit(level: u8, label: &str, message: std::fmt::Arguments<'_>) {
    if enabled(level) {
        eprintln!("{} {label:<5} {message}", timestamp());
    }
}

macro_rules! log_error {
    ($($arg:tt)*) => { $crate::log::emit($crate::log::ERROR, "ERROR", format_args!($($arg)*)) };
}
macro_rules! log_warn {
    ($($arg:tt)*) => { $crate::log::emit($crate::log::WARN, "WARN", format_args!($($arg)*)) };
}
macro_rules! log_info {
    ($($arg:tt)*) => { $crate::log::emit($crate::log::INFO, "INFO", format_args!($($arg)*)) };
}
macro_rules! log_debug {
    ($($arg:tt)*) => { $crate::log::emit($crate::log::DEBUG, "DEBUG", format_args!($($arg)*)) };
}

pub(crate) use {log_debug, log_error, log_info, log_warn};
