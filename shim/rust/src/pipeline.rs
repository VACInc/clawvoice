use crate::chat::Backend;
use crate::{audio::Playback, config::*, local_tools as ha, protocol::*};
use anyhow::{Result, ensure};
use reqwest::Client;
use serde_json::{Value as V, json};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use tokio::{
    sync::{
        mpsc::{self, Sender},
        watch,
    },
    time::Instant,
};

fn tools(doc: &V, local: bool) -> Result<Vec<V>> {
    let mut all = doc["tools"].as_array().cloned().unwrap_or_default();
    if local && !all.iter().any(|t| t["name"] == "home_assistant") {
        all.push(serde_json::from_str(include_str!("ha.json"))?)
    }
    let mut functions = Vec::new();
    for t in all {
        if t["function"].is_object() {
            functions.push(t);
        } else if t["type"] == "function" && t["name"].as_str().is_some_and(|x| !x.is_empty()) {
            let parameters = t
                .get("parameters")
                .or_else(|| t.get("input_schema"))
                .cloned()
                .unwrap_or_else(|| json!({"type":"object","properties":{}}));
            functions.push(json!({"type":"function","function":{
                "name": t["name"],
                "description": t["description"].as_str().unwrap_or(""),
                "parameters": parameters
            }}));
        }
    }
    Ok(functions)
}
fn boundary(s: &str) -> Option<usize> {
    let mut bracket = false;
    for (i, ch) in s.char_indices() {
        if ch == '[' {
            bracket = true
        }
        if ch == ']' {
            bracket = false
        }
        if bracket || !".!?".contains(ch) {
            continue;
        }
        let tail = s[i..]
            .trim_start_matches(['.', '!', '?'])
            .trim_start_matches(['"', '\'', ')', ']', '}', '”', '’']);
        if tail.is_empty() || tail.starts_with(char::is_whitespace) {
            return Some(s.len() - tail.len());
        }
    }
    None
}
fn args(r: &str, t: &V, delta: Option<&str>) -> V {
    let mut e = json!({"response_id":r,"item_id":t["id"],"call_id":t["call_id"],"name":t["name"]});
    if let Some(d) = delta {
        e["type"] = json!("response.function_call_arguments.delta");
        e["delta"] = json!(d)
    } else {
        e["type"] = json!("response.function_call_arguments.done");
        e["arguments"] = t["arguments"].clone()
    }
    e
}
fn chat_call(t: &V) -> V {
    let args = t["arguments"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or("{}");
    json!({"id":t["call_id"],"type":"function","function":{"name":t["name"],"arguments":args}})
}
async fn tool_delta(calls: &mut BTreeMap<u64, V>, call: &V, r: &str, tx: &Sender<V>) -> Result<()> {
    let index = call["index"].as_u64().unwrap_or(0);
    let fresh = !calls.contains_key(&index);
    let t = calls.entry(index).or_insert_with(|| {
        let i = id("item");
        json!({"type":"function_call","id":i,"call_id":i,"name":"","arguments":""})
    });
    if let Some(i) = call["id"].as_str().filter(|s| !s.is_empty()) {
        t["call_id"] = json!(i)
    }
    let f = &call["function"];
    if let Some(name) = f["name"].as_str().filter(|s| !s.is_empty()) {
        t["name"] = json!(name)
    }
    let local = t["name"] == "home_assistant";
    // Python emits the added item after accumulating this fragment.
    let fragment = f["arguments"].as_str().filter(|s| !s.is_empty());
    if let (Some(delta), V::String(a)) = (fragment, &mut t["arguments"]) {
        a.push_str(delta);
    }
    if !local {
        if fresh {
            tx.send(item_event(r, t, "added")).await?;
        }
        if let Some(delta) = fragment {
            tx.send(args(r, t, Some(delta))).await?;
        }
    }
    Ok(())
}

pub type Ledger = Arc<Mutex<Vec<V>>>;

pub struct Pipeline {
    pub client: Client,
    pub home: ha::HomeAssistant,
    pub primary: Backend,
    pub fallback: Option<Backend>,
    pub doc: V,
    pub history: Vec<V>,
    pub ledger: Ledger,
    pub response: String,
    pub events: Sender<V>,
    pub input: watch::Receiver<Option<Instant>>,
}
struct Stream<'a> {
    pipe: &'a Pipeline,
    assistant: V,
    text: String,
    pending: String,
    sentences: Sender<String>,
    calls: BTreeMap<u64, V>,
    started: bool,
}
impl Stream<'_> {
    async fn line(&mut self, raw: &[u8]) -> Result<bool> {
        let s = String::from_utf8_lossy(raw);
        let line = s.trim().strip_prefix("data:").unwrap_or(s.trim()).trim();
        if line == "[DONE]" {
            return Ok(true);
        }
        let Ok(v) = serde_json::from_str::<V>(line) else {
            return Ok(false);
        };
        ensure!(v["error"].is_null(), "chat error");
        let c = &v["choices"][0];
        let d = &c["delta"];
        let m = &c["message"];
        let r = &self.pipe.response;
        let tx = &self.pipe.events;
        if !c["finish_reason"].is_null() {
            self.started = true
        }
        if let Some(text) = d["content"]
            .as_str()
            .or_else(|| m["content"].as_str())
            .filter(|s| !s.is_empty())
        {
            self.started = true;
            if self.text.is_empty() {
                tx.send(item_event(r, &self.assistant, "added")).await?
            }
            self.text += text;
            self.pending += text;
            let mut e = content(
                r,
                self.assistant["id"].as_str().unwrap_or(""),
                "audio_transcript.delta",
            );
            e["delta"] = json!(text);
            tx.send(e).await?;
            while let Some(n) = boundary(&self.pending) {
                let sentence = self.pending.drain(..n).collect::<String>();
                self.sentences.send(sentence.trim().into()).await?
            }
        }
        for call in d["tool_calls"]
            .as_array()
            .or_else(|| m["tool_calls"].as_array())
            .into_iter()
            .flatten()
            .filter(|x| x.is_object())
        {
            self.started = true;
            tool_delta(&mut self.calls, call, r, tx).await?;
        }
        Ok(false)
    }
    async fn once(&mut self, backend: &Backend, payload: V) -> Result<()> {
        let mut res = backend.stream(payload).await?;
        let mut buf = Vec::new();
        let mut total = 0usize;
        while let Some(chunk) = res.chunk().await? {
            total += chunk.len();
            ensure!(total <= 4 * 1024 * 1024, "chat stream too large");
            for part in chunk.split_inclusive(|b| *b == b'\n') {
                buf.extend_from_slice(part);
                if part.ends_with(b"\n") {
                    if self.line(&buf).await? {
                        return Ok(());
                    }
                    buf.clear()
                }
            }
        }
        ensure!(self.line(&buf).await? || self.started, "empty chat stream");
        Ok(())
    }
    async fn chat(mut self) -> Result<(V, String, Vec<V>)> {
        let p = self.pipe;
        let local = ha::available();
        let functions = tools(&p.doc, local)?;
        let mut external = vec![];
        for round in 0..3 {
            let offset = self.text.len();
            let system = ha::system(
                p.doc["instructions"].as_str().unwrap_or(""),
                local,
                p.doc["tools"].as_array().is_some_and(|t| !t.is_empty()),
            );
            let mut input = vec![json!({"role":"system","content":system})];
            input.extend_from_slice(&p.history);
            input.extend_from_slice(&p.ledger.lock().unwrap());
            let mut body = json!({
                "messages": input, "stream": true,
                "temperature": num("LLM_TEMPERATURE",0.6),
                "max_tokens": num("LLM_MAX_TOKENS",240),
                "chat_template_kwargs": {"thinking":false,"enable_thinking":false}
            });
            if !functions.is_empty() {
                body["tools"] = json!(functions);
                body["tool_choice"] = json!("auto")
            }
            self.started = false;
            if let Err(e) = self.once(&p.primary, body.clone()).await {
                // Never replay text or tools once a stream has started.
                match &p.fallback {
                    Some(fallback) if !self.started => {
                        eprintln!(
                            "primary LLM failed before first event cause={:?}, using fallback",
                            crate::server::cause(&e)
                        );
                        self.once(fallback, body).await?;
                    }
                    _ => return Err(e),
                }
            }
            let (calls, others): (Vec<_>, Vec<_>) = std::mem::take(&mut self.calls)
                .into_values()
                .partition(|t| t["name"] == "home_assistant");
            external = others;
            if calls.is_empty() || !external.is_empty() || round == 2 {
                break;
            }
            // Publish a complete round before any await can interrupt it.
            let first = {
                let mut ledger = p.ledger.lock().unwrap();
                ledger.push(json!({
                    "role":"assistant", "content": self.text[offset..].trim(),
                    "tool_calls":calls.iter().map(chat_call).collect::<Vec<_>>()
                }));
                let first = ledger.len();
                let pending = json!({"ok":false,"error":"not run"}).to_string();
                for t in &calls {
                    ledger
                        .push(json!({"role":"tool","tool_call_id":t["call_id"],"content":pending}));
                }
                first
            };
            for (index, t) in calls.iter().enumerate() {
                let a: V =
                    serde_json::from_str(t["arguments"].as_str().unwrap_or("")).unwrap_or_default();
                p.ledger.lock().unwrap()[first + index]["content"] = V::String(
                    json!({"ok":false,"error":"outcome unknown, interrupted: check state before repeating"}).to_string(),
                );
                let result = p
                    .home
                    .execute(&p.client, a["command"].as_str().unwrap_or(""))
                    .await;
                p.ledger.lock().unwrap()[first + index]["content"] = V::String(result.to_string());
            }
        }
        if !self.pending.trim().is_empty() {
            self.sentences.send(self.pending.trim().into()).await?
        }
        Ok((self.assistant, self.text, external))
    }
}
impl Pipeline {
    pub async fn run(&self) -> Result<(Vec<V>, Option<V>)> {
        let r = &self.response;
        let i = id("item");
        let tx = &self.events;
        let assistant = json!({"id":i,"type":"message","role":"assistant","content":[{"type":"audio","transcript":""}]});
        let (sentences, rx) = mpsc::channel(16);
        let stream = Stream {
            pipe: self,
            assistant,
            text: String::new(),
            pending: String::new(),
            sentences,
            calls: BTreeMap::new(),
            started: false,
        };
        let playback = Playback {
            response: r,
            item: &i,
            phone: self.doc["output_audio_format"] == "g711_ulaw",
            input: self.input.clone(),
            events: tx,
        };
        let ((mut assistant, text, calls), ()) =
            tokio::try_join!(stream.chat(), playback.run(&self.client, rx))?;
        let mut out = vec![];
        let transcript = text.trim();
        assistant["content"][0]["transcript"] = json!(transcript);
        if calls.is_empty() || !transcript.is_empty() {
            if text.is_empty() {
                tx.send(item_event(r, &assistant, "added")).await?
            }
            tx.send(content(r, &i, "audio.done")).await?;
            let mut e = content(r, &i, "audio_transcript.done");
            e["transcript"] = json!(transcript);
            tx.send(e).await?;
            tx.send(item_event(r, &assistant, "done")).await?;
            out.push(assistant)
        }
        let mut msg = json!({"role":"assistant","content":transcript});
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls.iter().map(chat_call).collect::<Vec<_>>())
        }
        let history = (!calls.is_empty() || !transcript.is_empty()).then_some(msg);
        for t in calls {
            tx.send(args(r, &t, None)).await?;
            tx.send(item_event(r, &t, "done")).await?;
            tx.send(json!({"type":"conversation.item.done","item_id":t["id"],"item":t}))
                .await?;
            out.push(t)
        }
        Ok((out, history))
    }
}
#[test]
fn sentences() {
    assert_eq!(boundary("[sad!] 3.5! Next"), Some(11));
    assert_eq!(boundary("no cut"), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn added_item_includes_first_argument_fragment() {
        let (events, mut output) = mpsc::channel(3);
        let mut calls = BTreeMap::new();
        let chunk = json!({"index":0,"id":"call","function":{"name":"lookup","arguments":"{"}});
        tool_delta(&mut calls, &chunk, "resp", &events)
            .await
            .unwrap();
        assert_eq!(output.try_recv().unwrap()["item"]["arguments"], "{");
        assert_eq!(output.try_recv().unwrap()["delta"], "{");
        let tail = json!({"index":0,"function":{"arguments":"}"}});
        tool_delta(&mut calls, &tail, "resp", &events)
            .await
            .unwrap();
        assert_eq!(output.try_recv().unwrap()["delta"], "}");
        assert_eq!(calls[&0]["arguments"], "{}");
    }
}
