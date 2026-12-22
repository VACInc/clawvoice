use crate::{audio_hint, config::*, names, phone::Filter, protocol::content};
use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{
    Client,
    multipart::{Form, Part},
};
use serde_json::{Value as V, json};
use tokio::{
    sync::{
        mpsc::{Receiver, Sender},
        watch,
    },
    time::{Duration, Instant, sleep},
};
pub async fn transcribe(client: &Client, pcm: &[u8], model: &str) -> Result<String> {
    let mut wav = b"RIFF".to_vec();
    let size = pcm.len() as u32;
    wav.extend((size + 36).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(24000u32.to_le_bytes());
    wav.extend(48000u32.to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend(size.to_le_bytes());
    wav.extend(pcm);
    let form = Form::new().text("model", model.to_owned()).part(
        "file",
        Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")?,
    );
    let url = env("STT_URL", STT);
    let req = client
        .post(&url)
        .timeout(Duration::from_secs(30))
        .multipart(form);
    let req = audio_hint::apply(req, audio_hint::stt(&url, model));
    let body = req.send().await?.error_for_status()?.json::<V>().await?;
    Ok(names::fix(
        ["text", "transcript", "transcription"]
            .iter()
            .find_map(|k| body[*k].as_str())
            .unwrap_or("")
            .trim(),
    ))
}
#[derive(Default)]
struct Stripper {
    buf: Vec<u8>,
    ready: bool,
}
impl Stripper {
    fn feed(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        self.buf.extend(data);
        if !self.ready {
            ensure!(self.buf.len() < 1024 * 1024, "invalid wav header");
            if self.buf.len() < 12 {
                return Ok(vec![]);
            }
            if self.buf.starts_with(b"RIFF") && &self.buf[8..12] == b"WAVE" {
                let mut pos = 12;
                loop {
                    if self.buf.len() < pos + 8 {
                        return Ok(vec![]);
                    }
                    if &self.buf[pos..pos + 4] == b"data" {
                        self.buf.drain(..pos + 8);
                        break;
                    }
                    let len = u32::from_le_bytes(self.buf[pos + 4..pos + 8].try_into()?) as usize;
                    pos += 8 + len + len % 2;
                }
            }
            self.ready = true
        }
        let n = self.buf.len() / 2 * 2;
        Ok(self.buf.drain(..n).collect())
    }
}
async fn synth(
    client: &Client,
    mut sentences: Receiver<String>,
    tx: Sender<Vec<u8>>,
) -> Result<()> {
    let url = env("TTS_URL", TTS);
    let voice = env("VOICE", "tars.wav");
    let speed = num("SPEED", 1.15);
    while let Some(s) = sentences.recv().await {
        let text = names::pronounce(&s);
        if text.is_empty() {
            continue;
        }
        let req = client.post(&url).json(&json!({
            "text": text, "predefined_voice_id": voice, "speed": speed,
            "cfg_weight": num("CFG_WEIGHT", 0.4),
            "exaggeration": num("EXAGGERATION", 1.0),
            "stream": true
        }));
        let req = audio_hint::apply(req, audio_hint::tts(&url, &voice, speed));
        let mut res = req.send().await?.error_for_status()?;
        let mut stripper = Stripper::default();
        while let Some(data) = res.chunk().await? {
            for chunk in data.chunks(4096) {
                let pcm = stripper.feed(chunk)?;
                if !pcm.is_empty() {
                    tx.send(pcm).await?
                }
            }
        }
        if stripper.ready && !stripper.buf.is_empty() {
            tx.send(stripper.buf).await?;
        }
    }
    Ok(())
}
pub struct Playback<'a> {
    pub response: &'a str,
    pub item: &'a str,
    pub phone: bool,
    pub input: watch::Receiver<Option<Instant>>,
    pub events: &'a Sender<V>,
}
impl Playback<'_> {
    pub async fn run(&self, client: &Client, sentences: Receiver<String>) -> Result<()> {
        let (tx, rx) = tokio::sync::mpsc::channel(32);
        tokio::try_join!(synth(client, sentences, tx), self.play(rx))?;
        Ok(())
    }
    async fn play(&self, mut rx: Receiver<Vec<u8>>) -> Result<()> {
        let mut encoder = Filter::default();
        let mut wire = vec![];
        let mut until = Instant::now();
        let mut start = None;
        let mut sent = 0usize;
        let lead = Duration::from_millis(num("PHONE_OUTPUT_LEAD_MS", 300));
        let stall = Duration::from_millis(num("PHONE_INPUT_STALL_MS", 250));
        let hold = Duration::from_millis(num("PHONE_STALL_HOLD_MAX_MS", 6000));
        let talk_lead = std::env::var("VOICE_SHIM_OUTPUT_LEAD_SECONDS")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(1.5);
        loop {
            let chunk = rx.recv().await;
            let done = chunk.is_none();
            if let Some(pcm) = chunk {
                if !self.phone {
                    let elapsed = start
                        .get_or_insert_with(Instant::now)
                        .elapsed()
                        .as_secs_f64();
                    let delay = sent as f64 / 48000. - elapsed - talk_lead;
                    if delay > 0. {
                        sleep(Duration::try_from_secs_f64(delay)?).await
                    }
                    sent += pcm.len();
                    self.send(&pcm).await?;
                    continue;
                }
                ensure!(pcm.len().is_multiple_of(2), "partial PCM sample");
                wire.extend(encoder.down(&pcm));
            } else if !wire.is_empty() {
                wire.resize(wire.len().next_multiple_of(160), 255)
            }
            while wire.len() >= 160 {
                let held = Instant::now();
                while self.input.borrow().is_some_and(|t| t.elapsed() > stall)
                    && held.elapsed() < hold
                {
                    sleep(Duration::from_millis(20)).await
                }
                let delay = until
                    .saturating_duration_since(Instant::now())
                    .saturating_sub(lead);
                if !delay.is_zero() {
                    sleep(delay).await;
                    continue;
                }
                self.send(&wire[..160]).await?;
                wire.drain(..160);
                until = until.max(Instant::now()) + Duration::from_millis(20)
            }
            if done {
                break;
            }
        }
        Ok(())
    }
    async fn send(&self, wire: &[u8]) -> Result<()> {
        let mut e = content(self.response, self.item, "audio.delta");
        e["delta"] = json!(STANDARD.encode(wire));
        self.events.send(e).await?;
        Ok(())
    }
}
#[test]
fn split_header() {
    let mut s = Stripper::default();
    assert!(s.feed(b"RIFF....WAVEda").unwrap().is_empty());
    assert_eq!(s.feed(b"ta....abc").unwrap(), b"ab");
    assert_eq!(s.feed(b"d").unwrap(), b"cd")
}

#[cfg(test)]
mod pacing {
    use super::*;
    use tokio::sync::mpsc;
    use tokio::time::advance;

    #[tokio::test(start_paused = true)]
    async fn no_catch_up_after_input_stall() {
        let (input, rx) = watch::channel(Some(Instant::now()));
        let (tx, mut events) = mpsc::channel(128);
        let (pcm, frames) = mpsc::channel(2);
        pcm.send(vec![0; 960 * 60 + 2]).await.unwrap();
        drop(pcm);
        let worker = tokio::spawn(async move {
            Playback {
                response: "r",
                item: "i",
                phone: true,
                input: rx,
                events: &tx,
            }
            .play(frames)
            .await
        });
        tokio::task::yield_now().await;
        assert_eq!(events.len(), 16);
        advance(Duration::from_millis(800)).await;
        tokio::task::yield_now().await;
        assert_eq!(events.len(), 16);
        input.send_replace(Some(Instant::now()));
        advance(Duration::from_millis(20)).await;
        tokio::task::yield_now().await;
        assert_eq!(events.len(), 32);
        input.send_replace(None);
        worker.await.unwrap().unwrap();
        assert_eq!(events.len(), 61);
        while let Some(e) = events.recv().await {
            let frame = STANDARD.decode(e["delta"].as_str().unwrap()).unwrap();
            assert_eq!(frame, vec![255; 160]);
        }
    }
}
