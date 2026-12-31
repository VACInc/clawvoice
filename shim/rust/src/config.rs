use std::{env, str::FromStr};
pub fn env(key: &str, default: &str) -> String {
    env::var(format!("RTSHIM_{key}")).unwrap_or_else(|_| default.into())
}
pub fn num<T: FromStr>(key: &str, default: T) -> T {
    env(key, "").trim().parse().unwrap_or(default)
}
pub fn enabled(key: &str) -> bool {
    !matches!(
        env(key, "1").trim().to_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}
pub const STT: &str = "http://127.0.0.1:31411/v1/audio/transcriptions";
pub const TTS: &str = "http://127.0.0.1:31420/tts";
