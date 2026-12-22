//! Only these exact local contracts support the buffered fast paths.
use crate::config::{STT, TTS};
use reqwest::RequestBuilder;

pub fn apply(req: RequestBuilder, hint: Option<&'static str>) -> RequestBuilder {
    match hint {
        Some(value) => req.header("X-Tars-Audio", value),
        None => req,
    }
}

pub fn stt(url: &str, model: &str) -> Option<&'static str> {
    // The shim always sends 24 kHz, mono PCM16 WAV.
    (url == STT && model == "whisper-1").then_some("pcm24-v1")
}
pub fn tts(url: &str, voice: &str, speed: f64) -> Option<&'static str> {
    (url == TTS && voice == "tars.wav" && speed == 1.15).then_some("atempo-v1")
}

#[test]
fn only_local_defaults_get_hints() {
    assert_eq!(stt(STT, "whisper-1"), Some("pcm24-v1"));
    assert_eq!(tts(TTS, "tars.wav", 1.15), Some("atempo-v1"));
    assert!(stt(STT, "other").is_none());
    assert!(stt(TTS, "whisper-1").is_none());
    assert!(tts(STT, "tars.wav", 1.15).is_none());
    assert!(tts(TTS, "other", 1.15).is_none());
    assert!(tts(TTS, "tars.wav", 1.0).is_none());
}
