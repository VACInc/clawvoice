use std::{f64::consts::PI, sync::LazyLock};
fn decode(b: u8) -> f64 {
    let u = !b;
    let m = ((((u & 15) as i32 * 8 + 132) << ((u >> 4) & 7)) - 132) as f64;
    if u & 128 != 0 { -m } else { m }
}
fn encode(x: i16) -> u8 {
    let v = (x as i32) >> 2;
    let m = v.unsigned_abs().min(8158) + 33;
    let s = m.ilog2() - 5;
    let bits = if s >= 8 {
        127
    } else {
        s * 16 + ((m >> (s + 1)) & 15)
    };
    bits as u8 ^ if v < 0 { 127 } else { 255 }
}
// 3.6 kHz Hamming-windowed sinc at 24 kHz, normalized to unit DC gain.
static TAPS: LazyLock<[f64; 97]> = LazyLock::new(|| {
    let h: [f64; 97] = std::array::from_fn(|i| {
        let n = i as f64 - 48.;
        if i == 48 {
            0.3
        } else {
            (0.3 * PI * n).sin() / (PI * n) * (0.54 + 0.46 * (PI * n / 48.).cos())
        }
    });
    let sum = h.iter().sum::<f64>();
    h.map(|v| v / sum)
});
/// One per direction. Keep the last 96 samples and the decimation phase between packets.
pub struct Filter {
    history: [f64; 96],
    phase: usize,
}
impl Default for Filter {
    fn default() -> Self {
        Self {
            history: [0.; 96],
            phase: 0,
        }
    }
}
impl Filter {
    fn process(&mut self, input: impl Iterator<Item = f64>, step: usize) -> Vec<i16> {
        let mut buf = self.history.to_vec();
        buf.extend(input);
        self.history.copy_from_slice(&buf[buf.len() - 96..]);
        let start = self.phase;
        self.phase = (start + step - (buf.len() - 96) % step) % step;
        buf.windows(97)
            .skip(start)
            .step_by(step)
            .map(|w| {
                w.iter()
                    .zip(TAPS.iter())
                    .map(|(x, t)| x * t)
                    .sum::<f64>()
                    .round_ties_even() as i16
            })
            .collect()
    }
    pub fn up(&mut self, data: &[u8]) -> Vec<u8> {
        self.process(data.iter().flat_map(|b| [decode(*b) * 3., 0., 0.]), 1)
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect()
    }
    pub fn down(&mut self, data: &[u8]) -> Vec<u8> {
        self.process(
            data.chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64),
            3,
        )
        .into_iter()
        .map(encode)
        .collect()
    }
}
#[test]
fn streams() {
    let data: Vec<_> = (0..=255).collect();
    for &b in &data {
        assert_eq!(encode(decode(b) as i16), if b == 127 { 255 } else { b })
    }
    let pcm = Filter::default().up(&data);
    assert_eq!(pcm.len(), 1536);
    let mut f = Filter::default();
    assert_eq!(
        Filter::default().down(&pcm),
        pcm.chunks(14).flat_map(|b| f.down(b)).collect::<Vec<_>>()
    )
}
