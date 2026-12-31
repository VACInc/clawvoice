use crate::config::*;
use anyhow::{Result, ensure};
use serde_json::{Value as V, json};
pub fn id(prefix: &str) -> String {
    format!(
        "{}_{}",
        prefix,
        &uuid::Uuid::new_v4().simple().to_string()[..24]
    )
}
pub fn error(msg: &str, code: &str, event: &V) -> V {
    let mut e = json!({"type":"error","error":{"type":"server_error","code":code,"message":msg}});
    if let Some(i) = event["event_id"].as_str() {
        e["error"]["event_id"] = json!(i)
    }
    e
}
pub fn response(r: &str, status: &str, items: Vec<V>) -> V {
    let kind = if status == "in_progress" {
        "response.created"
    } else {
        "response.done"
    };
    let details = match status {
        "failed" => json!({"type":"server_error"}),
        "cancelled" => json!({"type":"cancelled"}),
        _ => V::Null,
    };
    json!({"type":kind,"response":{
        "id":r, "object":"realtime.response", "status":status,
        "status_details":details, "output":items,"created_at":chrono::Utc::now().timestamp()
    }})
}
pub fn item_event(r: &str, item: &V, stage: &str) -> V {
    json!({"type":format!("response.output_item.{stage}"),"response_id":r,"output_index":0,"item_id":item["id"],"item":item})
}
pub fn content(r: &str, i: &str, kind: &str) -> V {
    json!({"type":format!("response.{kind}"),"response_id":r,"output_index":0,"content_index":0,"item_id":i})
}
fn format(v: &V, side: &str) -> Result<(&'static str, V)> {
    let kind = v
        .as_str()
        .or_else(|| v["type"].as_str())
        .or_else(|| v["format"].as_str())
        .unwrap_or("")
        .trim()
        .to_lowercase();
    match kind.as_str() {
        "ulaw" | "audio/pcmu" | "g711_ulaw" => {
            return Ok(("g711_ulaw", json!({"type":"audio/pcmu"})));
        }
        "pcm16" | "linear16" | "audio/pcm" => {
            if let Some(rate) = ["rate", "sample_rate", "sampleRate"]
                .iter()
                .find_map(|k| v.get(*k))
            {
                ensure!(
                    rate == 24000 || rate == "24000",
                    "unsupported {side} audio format pcm16@{rate}; use pcm16@24000 or g711_ulaw@8000"
                )
            }
        }
        _ => {}
    }
    Ok(("pcm16", json!({"type":"audio/pcm","rate":24000})))
}
pub fn session(model: &str) -> V {
    let voice = env("VOICE", "tars.wav");
    let td = json!({"type":"server_vad","threshold":0.5,"silence_duration_ms":num("VAD_SILENCE_MS",500),"create_response":true});
    let stt = json!({"model":"whisper-1"});
    let pcm = json!({"type":"audio/pcm","rate":24000});
    json!({
        "id":id("sess"), "object":"realtime.session", "model":model, "instructions":"",
        "modalities":["text","audio"], "output_modalities":["audio"], "voice":voice,
        "input_audio_format":"pcm16", "output_audio_format":"pcm16",
        "input_audio_transcription":stt, "turn_detection":td,
        "audio":{
            "input":{"format":pcm,"transcription":stt,"turn_detection":td},
            "output":{"format":pcm,"voice":voice}
        },
        "tools":[], "tool_choice":"auto"
    })
}
pub fn update(doc: &mut V, s: &V) -> Result<()> {
    let mut d = doc.clone();
    for k in ["model", "instructions", "tool_choice"] {
        if s[k].is_string() {
            d[k] = s[k].clone()
        }
    }
    if s.get("instructions") == Some(&V::Null) {
        d["instructions"] = json!("")
    }
    if let Some(tools) = s["tools"].as_array() {
        d["tools"] = V::Array(tools.iter().filter(|t| t.is_object()).cloned().collect())
    }
    for side in ["input", "output"] {
        let key = format!("{side}_audio_format");
        if let Some(v) = s.get(&key).or_else(|| s["audio"][side].get("format")) {
            let (name, spec) = format(v, side)?;
            d[&key] = json!(name);
            d["audio"][side]["format"] = spec;
        }
    }
    let input = &s["audio"]["input"];
    if let Some(v) = s
        .get("input_audio_transcription")
        .or_else(|| input.get("transcription"))
    {
        let val = if v.is_object() { v.clone() } else { V::Null };
        d["input_audio_transcription"] = val.clone();
        d["audio"]["input"]["transcription"] = val
    }
    if let Some(td) = s["turn_detection"]
        .as_object()
        .or_else(|| input["turn_detection"].as_object())
    {
        for (k, v) in td {
            d["turn_detection"][k] = v.clone()
        }
        d["audio"]["input"]["turn_detection"] = d["turn_detection"].clone();
        ensure!(
            d["turn_detection"]["threshold"].is_number()
                && d["turn_detection"]["silence_duration_ms"].is_u64(),
            "invalid turn detection"
        );
    }
    *doc = d;
    Ok(())
}
pub fn text(v: &V) -> String {
    if let Some(s) = v.as_str() {
        return s.into();
    }
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| match p["type"].as_str() {
            Some("input_text" | "text") => p["text"].as_str(),
            _ => p["transcript"].as_str(),
        })
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .into()
}
#[test]
fn formats() {
    let mut d = session("local");
    update(
        &mut d,
        &json!({"audio":{"input":{"format":{"type":"audio/pcmu"}}}}),
    )
    .unwrap();
    assert_eq!(d["input_audio_format"], "g711_ulaw");
    let old = d.clone();
    assert!(
        update(
            &mut d,
            &json!({"output_audio_format":{"type":"pcm16","rate":8000}})
        )
        .is_err()
    );
    assert_eq!(d, old)
}
