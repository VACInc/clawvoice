//! Offline differential driver for compare.py. Never opens sockets.
use anyhow::{Result, ensure};
use serde_json::json;
use std::{io::Read, time::Instant};
use tars_realtime_shim::{names, phone::Filter, vad};

fn main() -> Result<()> {
    let mut data = vec![];
    std::io::stdin().read_to_end(&mut data)?;
    let mode = std::env::args().nth(1).unwrap_or_default();
    if mode == "text" {
        for line in serde_json::from_slice::<Vec<String>>(&data)? {
            println!("{}", json!([names::fix(&line), names::pronounce(&line)]));
        }
        return Ok(());
    }
    let model = vad::load()?;
    let mut times = vec![];
    let bench = mode == "bench";
    let count = if bench { 11 } else { 1 };
    let size = if bench { 1536 } else { 960 };
    ensure!(data.len() >= size, "fixture too short");
    for n in 0..count {
        let mut v = vad::Vad::new(Some(model.clone()));
        for frame in data.chunks_exact(size) {
            let now = Instant::now();
            let events = v.feed(frame)?;
            if n == 0 {
                println!("{}", json!([v.probability, events, v.voiced()]))
            } else {
                times.push(now.elapsed().as_nanos());
            }
        }
    }
    if bench {
        times.sort_unstable();
        let mut up = Filter::default();
        let mut down = Filter::default();
        let frame = &data[..160];
        let now = Instant::now();
        for _ in 0..5000 {
            std::hint::black_box(down.down(&up.up(frame)));
        }
        let rate = 5000. / now.elapsed().as_secs_f64();
        eprintln!(
            "Rust us {:?}, {:.0} frames/s",
            [50, 95, 99].map(|p| times[times.len() * p / 100] as f64 / 1000.),
            rate
        );
    }
    Ok(())
}
