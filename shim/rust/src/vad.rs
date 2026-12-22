use crate::config::*;
use anyhow::{Result, ensure};
use ort::{session::Session, value::Tensor};
use std::sync::{Arc, Mutex};
/// Shared CPU session. Each connection keeps its own recurrent tensors and level history.
pub type Model = Arc<Mutex<Session>>;
pub fn load() -> Result<Model> {
    let lib = std::env::var("ORT_DYLIB_PATH").unwrap_or_else(|_| "libonnxruntime.so".into());
    let runtime = ort::init_from(lib)?.build()?;
    let session = Session::builder(&runtime)?
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .commit_from_file(env("SILERO_MODEL", "models/silero_vad.onnx"))?;
    Ok(Arc::new(Mutex::new(session)))
}
#[derive(Default)]
struct Turn {
    pending: Vec<u8>,
    state: Vec<f32>,
    context: Vec<f32>,
    elapsed: u64,
    speech: bool,
    quiet: u64,
    last: u64,
    voiced: u64,
    candidate: u64,
    start: u64,
    duration: u64,
    levels: Vec<f64>,
}
pub struct Vad {
    model: Option<Model>,
    turn: Turn,
    power: Vec<f64>,
    ambient: f64,
    previous: f64,
    age: u64,
    threshold: f64,
    pub silence: u64,
    ratio: f64,
    drop_ratio: f64,
    min: u64,
    cap: u64,
    pub probability: f32,
}
fn median(levels: &[f64]) -> f64 {
    if levels.is_empty() {
        return 0.;
    }
    let mut a = levels.to_vec();
    a.sort_unstable_by(f64::total_cmp);
    (a[a.len() / 2] + a[(a.len() - 1) / 2]) / 2.
}
impl Vad {
    pub fn new(model: Option<Model>) -> Self {
        let threshold = if model.is_some() {
            num("SILERO_THRESHOLD", 0.5_f64).clamp(0.05, 0.95)
        } else {
            0.5
        };
        let mut v = Self {
            model,
            threshold,
            turn: Turn::default(),
            power: vec![],
            ambient: 0.,
            previous: 0.,
            age: 0,
            silence: num("VAD_SILENCE_MS", 500),
            ratio: num("VAD_LOUDNESS_RATIO", 0.),
            drop_ratio: num("VAD_TURN_DROP_RATIO", 0.),
            min: num("VAD_MIN_SPEECH_MS", 200),
            cap: num("VAD_MAX_TURN_MS", 3000),
            probability: 0.,
        };
        v.reset();
        v
    }
    /// Clear only the current turn. Ambient and previous-turn estimates persist across commits.
    pub fn reset(&mut self) {
        self.turn = Turn {
            state: vec![0.; 256],
            context: vec![0.; 64],
            ..Default::default()
        }
    }
    pub fn voiced(&self) -> u64 {
        self.turn.voiced
    }
    pub fn speech_end(&self) -> Option<u64> {
        self.turn.speech.then_some(self.turn.last)
    }
    pub fn candidate_start(&self) -> Option<u64> {
        (self.turn.candidate > 0).then_some(self.turn.start)
    }
    pub fn threshold(&mut self, t: f64) {
        if self.model.is_none() {
            self.threshold = t.clamp(0., 1.)
        }
    }
    fn infer(&mut self, block: &[f32]) -> Result<f32> {
        let t = &mut self.turn;
        let mut x = t.context.clone();
        // Linear interpolation at 0, 1.5, 3, ... matches the 24 -> 16 kHz input to Silero v5.
        for s in block.chunks_exact(3) {
            x.extend([s[0], (s[1] + s[2]) * 0.5])
        }
        t.context.copy_from_slice(&x[512..]);
        let mut model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing model"))?
            .lock()
            .map_err(|_| anyhow::anyhow!("model unavailable"))?;
        let out = model.run(ort::inputs![
            "input" => Tensor::from_array(([1,576],x))?,
            "state" => Tensor::from_array(([2,1,128],t.state.clone()))?,
            "sr" => Tensor::from_array(([] as [usize;0],vec![16000i64]))?
        ])?;
        ensure!(out.len() >= 2, "invalid model");
        t.state = out[1].try_extract_tensor::<f32>()?.1.to_vec();
        Ok(*out[0]
            .try_extract_tensor::<f32>()?
            .1
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty probability"))?)
    }
    pub fn feed(&mut self, pcm: &[u8]) -> Result<Vec<(bool, u64)>> {
        let mut buf = std::mem::take(&mut self.turn.pending);
        buf.extend(pcm);
        let mut events = vec![];
        let step = if self.model.is_some() { 1536 } else { 960 };
        let mut frames = buf.chunks_exact(step);
        for frame in &mut frames {
            let block: Vec<_> = frame
                .chunks_exact(2)
                .map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32768.)
                .collect();
            let power = block.iter().map(|x| (x * x) as f64).sum::<f64>() / block.len() as f64;
            if self.model.is_none() {
                let t = &mut self.turn;
                if power.sqrt() * 32768. >= (150. + 1500. * self.threshold).max(300.) {
                    if !t.speech {
                        events.push((true, t.elapsed))
                    }
                    t.speech = true;
                    t.voiced += 20;
                    t.quiet = 0;
                    t.last = t.elapsed + 20;
                } else if t.speech {
                    t.quiet += 20;
                    if t.quiet >= self.silence {
                        events.push((false, t.last));
                        t.speech = false;
                        t.quiet = 0;
                    }
                }
                t.elapsed += 20;
                continue;
            }
            self.probability = self.infer(&block)?;
            self.power.push(power);
            if self.power.len() > 5 {
                self.power.remove(0);
            }
            let rms = (self.power.iter().sum::<f64>() / self.power.len() as f64).sqrt();
            self.advance(self.probability as f64, rms, &mut events);
        }
        self.turn.pending = frames.remainder().to_vec();
        Ok(events)
    }
    fn advance(&mut self, p: f64, rms: f64, events: &mut Vec<(bool, u64)>) {
        let t = &mut self.turn;
        let high = p >= self.threshold;
        let low = p >= (self.threshold - 0.15).max(0.01);
        let gate = self.ambient * self.ratio;
        let loud = rms >= gate && (self.drop_ratio <= 0. || rms >= self.previous * 0.6);
        if !t.speech {
            if self.ratio > 0. && self.age < 512 {
                if low {
                    self.ambient = self.ambient.max(rms)
                }
            } else if high && loud {
                if t.candidate == 0 {
                    t.start = t.elapsed;
                    t.levels.clear()
                }
                t.candidate += 32;
                t.levels.push(rms);
                if t.candidate >= self.min {
                    t.speech = true;
                    t.duration = t.candidate;
                    t.voiced += t.candidate;
                    t.last = t.elapsed + 32;
                    events.push((true, t.start))
                }
            } else {
                self.ambient *= 0.992;
                if low {
                    self.ambient = self.ambient.max(rms)
                }
                if !low || !loud {
                    t.candidate = 0
                }
            }
        } else {
            t.duration += 32;
            let floor = if t.levels.len() >= 16 && self.drop_ratio > 0. {
                median(&t.levels[t.levels.len().saturating_sub(47)..]) * self.drop_ratio
            } else {
                0.
            };
            if low && rms >= floor && rms >= gate * 0.6 {
                t.quiet = 0;
                t.last = t.elapsed + 32;
                if high {
                    t.voiced += 32;
                    t.levels.push(rms)
                }
            } else {
                t.quiet += 32
            }
            if t.quiet >= self.silence || (self.cap > 0 && t.duration >= self.cap) {
                events.push((false, t.last));
                self.previous = median(&t.levels);
                t.speech = false;
                t.quiet = 0;
                t.candidate = 0;
            }
        }
        if !t.speech {
            self.previous *= 0.9968
        }
        t.elapsed += 32;
        self.age += 32;
    }
}
#[test]
fn energy() {
    let mut v = Vad::new(None);
    assert_eq!(v.feed(&[42; 960]).unwrap(), [(true, 0)]);
    assert_eq!(v.feed(&[0; 24000]).unwrap(), [(false, 20)])
}
#[test]
fn cap() {
    let mut v = Vad::new(None);
    v.cap = 320;
    v.min = 64;
    let mut e = vec![];
    for _ in 0..10 {
        v.advance(0.9, 0.1, &mut e)
    }
    assert_eq!(e, [(true, 0), (false, 320)])
}
