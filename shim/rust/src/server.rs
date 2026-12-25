use crate::{
    audio,
    chat::{self, Backend},
    config::*,
    local_tools::HomeAssistant,
    phone::Filter,
    pipeline::{Ledger, Pipeline},
    protocol::*,
    vad::{self, Vad},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{
        Query, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    serve::ListenerExt,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::Client;
use serde_json::{Value as V, json};
use std::{collections::HashMap, sync::Arc};
use tokio::{
    signal::unix::{SignalKind, signal},
    sync::{Semaphore, mpsc, watch},
    task::JoinHandle,
    time::Instant,
};
// reqwest also reports a reply cut off part-way as a decode error.
fn unparsable(e: &reqwest::Error) -> bool {
    let mut source = std::error::Error::source(e);
    while let Some(e) = source {
        if e.is::<serde_json::Error>() {
            return true;
        }
        source = e.source();
    }
    false
}

// Safe for logs: names the failure without backend bodies or conversation text.
pub(crate) fn cause(e: &anyhow::Error) -> String {
    let Some(e) = e.downcast_ref::<reqwest::Error>() else {
        return e
            .downcast_ref::<std::io::Error>()
            .map_or("pipeline".into(), |e| format!("{:?}", e.kind()));
    };
    if let Some(status) = e.status() {
        format!("http {}", status.as_u16())
    } else if e.is_timeout() {
        "timeout".into()
    } else if e.is_connect() {
        "connect".into()
    } else if unparsable(e) {
        "invalid response".into()
    } else {
        "connection lost".into()
    }
}

const MAX_SESSIONS: u32 = 32;
const LIMIT: usize = 16 * 1024 * 1024;

fn speech_skip(start_ms: u64, padding_ms: u64, dropped: u64) -> usize {
    // VAD timestamps still include silence evicted since the last reset.
    (start_ms.saturating_sub(padding_ms) * 48).saturating_sub(dropped) as usize
}

fn silence_trim(buffered: usize, incoming: usize, candidate_skip: Option<usize>) -> usize {
    if buffered + incoming <= LIMIT {
        return 0;
    }
    let keep = (60 * 48000).min(LIMIT.saturating_sub(incoming));
    let trim = (buffered - keep).next_multiple_of(2).min(buffered);
    let bounded = trim.min(candidate_skip.unwrap_or(trim)) & !1;
    // A candidate can stay undecided. It must not block later audio.
    if buffered - bounded + incoming <= LIMIT {
        bounded
    } else {
        trim
    }
}

#[derive(Clone)]
struct App {
    slots: Arc<Semaphore>,
    chat: Client,
    model: Option<vad::Model>,
    client: Client,
}
pub async fn serve() -> Result<()> {
    let model = if env("VAD", "silero").trim().eq_ignore_ascii_case("silero") {
        vad::load()
            .map_err(|e| eprintln!("Silero unavailable, falling back to energy: {e}"))
            .ok()
    } else {
        None
    };
    let state = App {
        chat: chat::client()?,
        slots: Arc::new(Semaphore::new(MAX_SESSIONS as usize)),
        model,
        client: Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
    };
    let mut router = Router::new().route(
        "/healthz",
        get(|| async { Json(json!({"ok":true,"service":"tars-realtime-shim"})) }),
    );
    for path in ["/v1/realtime", "/openai/realtime", "/openai/v1/realtime"] {
        router = router.route(path, get(connect))
    }
    let listener = tokio::net::TcpListener::bind((
        env("HOST", "127.0.0.1"),
        env("PORT", "8820").parse::<u16>()?,
    ))
    .await?;
    let mut terminate = signal(SignalKind::terminate())?;
    eprintln!(
        "Listening on {} silero={}",
        listener.local_addr()?,
        state.model.is_some()
    );
    // Avoid delayed ACK stalls between the upgrade and session.created, or
    // between short audio packets on a full-duplex phone connection.
    let listener = listener.tap_io(|tcp| {
        if let Err(err) = tcp.set_nodelay(true) {
            eprintln!("TCP_NODELAY: {err}");
        }
    });
    let slots = state.slots.clone();
    axum::serve(listener, router.with_state(state))
        .with_graceful_shutdown(async move {
            terminate.recv().await;
        })
        .await?;
    // Axum detaches upgraded sockets. Each one keeps a permit until its
    // session ends. Give clients the same 60s drain window as aiohttp.
    if tokio::time::timeout(
        std::time::Duration::from_secs(60),
        slots.acquire_many(MAX_SESSIONS),
    )
    .await
    .is_err()
    {
        eprintln!("WebSocket shutdown timed out");
    }
    Ok(())
}
async fn connect(
    ws: WebSocketUpgrade,
    State(app): State<App>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Ok(slot) = app.slots.clone().try_acquire_owned() else {
        eprintln!("rejected: {MAX_SESSIONS} sessions are already open");
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let model = ["model", "deployment"]
        .iter()
        .find_map(|k| q.get(*k).filter(|s| !s.is_empty()))
        .map_or("local", String::as_str);
    let doc = session(model);
    ws.max_message_size(LIMIT)
        .max_frame_size(LIMIT)
        .on_upgrade(move |socket| async move {
            let _slot = slot;
            let primary = env(
                "LLM_URL",
                "http://127.0.0.1:31320/v1/chat/completions",
            );
            let fallback = env(
                "LLM_FALLBACK_URL",
                "http://127.0.0.1:8006/v1/chat/completions",
            );
            let mut s = Session {
                fallback: (!fallback.is_empty() && fallback != primary)
                    .then(|| Backend::new(&app.chat, fallback)),
                primary: Backend::new(&app.chat, primary),
                socket,
                debug: matches!(
                    env("DEBUG", "").trim().to_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                ),
                home: HomeAssistant::default(),
                doc,
                client: app.client,
                vad: Vad::new(app.model),
                audio: vec![],
                dropped: 0,
                decoder: Filter::default(),
                history: vec![],
                active: None,
                input: watch::channel(None).0,
            };
            eprintln!("connect session={}", s.doc["id"]);
            let result = s.run().await;
            eprintln!(
                "disconnect session={} clean={}",
                s.doc["id"],
                result.is_ok()
            );
        })
}
// Each response owns its queue. Dropping it on barge-in discards every unsent delta.
struct Active {
    id: String,
    rx: mpsc::Receiver<V>,
    ledger: Ledger,
    task: JoinHandle<Result<(Vec<V>, Option<V>)>>,
}
impl Drop for Active {
    fn drop(&mut self) {
        self.task.abort()
    }
}
struct Session {
    socket: WebSocket,
    debug: bool,
    home: HomeAssistant,
    primary: Backend,
    fallback: Option<Backend>,
    doc: V,
    client: Client,
    vad: Vad,
    audio: Vec<u8>,
    dropped: u64,
    decoder: Filter,
    history: Vec<V>,
    active: Option<Active>,
    input: watch::Sender<Option<Instant>>,
}
fn noise(text: &str, voiced: u64) -> bool {
    let s: String = text
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || " '".contains(*c))
        .collect();
    s.trim().is_empty()
        || (voiced < num("NOISE_MAX_VOICED_MS", 1500)
            && matches!(
                s.trim(),
                "you"
                    | "thank you"
                    | "thanks for watching"
                    | "thank you for watching"
                    | "uh"
                    | "um"
                    | "hmm"
                    | "mm"
                    | "mhm"
                    | "huh"
                    | "ah"
                    | "oh"
            ))
}
impl Session {
    async fn send(&mut self, mut v: V) -> Result<()> {
        v["event_id"] = json!(id("evt"));
        let payload = v.to_string();
        if self.debug {
            eprintln!(
                "out session={} type={} bytes={}",
                self.doc["id"],
                v["type"],
                payload.len()
            )
        }
        self.socket.send(Message::Text(payload.into())).await?;
        Ok(())
    }
    async fn run(&mut self) -> Result<()> {
        self.send(json!({"type":"session.created","session":self.doc}))
            .await?;
        loop {
            tokio::select! {
                msg = self.socket.recv() => match msg {
                    Some(Ok(Message::Text(s))) => self.incoming(&s).await?,
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                    _ => continue,
                },
                event = async {
                    match self.active.as_mut() {
                        Some(a) => a.rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => match event {
                    Some(v) => self.send(v).await?,
                    None => self.finish().await?,
                }
            }
        }
        Ok(())
    }

    async fn incoming(&mut self, raw: &str) -> Result<()> {
        let event = match serde_json::from_str::<V>(raw) {
            Ok(e) if e.is_object() => e,
            _ => {
                return self
                    .send(error(
                        "invalid JSON event: event must be a JSON object",
                        "server_error",
                        &V::Null,
                    ))
                    .await;
            }
        };
        if self.debug {
            eprintln!("in session={} bytes={}", self.doc["id"], raw.len());
        }
        let handled = self.handle(&event).await;
        if let Err(e) = handled {
            // The type is client text. Log only the names this server knows.
            let kind = match event["type"].as_str() {
                Some("input_audio_buffer.append" | "input_audio_buffer.commit") => "speech input",
                Some("session.update") => "session update",
                Some("conversation.item.create") => "conversation item",
                Some("response.create") => "response",
                _ => "other",
            };
            eprintln!(
                "event failed session={} event={kind:?} cause={:?}",
                self.doc["id"],
                cause(&e)
            );
            let msg = if e.is::<reqwest::Error>() {
                "backend request failed".into()
            } else {
                e.to_string()
            };
            self.send(error(&msg, "server_error", &event)).await?;
            self.check_history()?;
        }
        Ok(())
    }

    fn check_history(&self) -> Result<()> {
        ensure!(
            self.history.len() <= 512
                && self
                    .history
                    .iter()
                    .map(|m| m.to_string().len())
                    .sum::<usize>()
                    <= LIMIT,
            "conversation limit exceeded"
        );
        Ok(())
    }

    async fn finish(&mut self) -> Result<()> {
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        let result = (&mut active.task).await;
        self.history.append(&mut active.ledger.lock().unwrap());
        match result {
            Ok(Ok((items, message))) => {
                self.history.extend(message);
                self.send(response(&active.id, "completed", items)).await?;
            }
            failure => {
                let cause = match &failure {
                    Ok(Err(e)) => cause(e),
                    _ => "worker".into(),
                };
                eprintln!("response failed session={} cause={cause:?}", self.doc["id"]);
                self.send(error("response failed", "server_error", &V::Null))
                    .await?;
                self.send(response(&active.id, "failed", vec![])).await?;
            }
        }
        self.check_history()
    }
    async fn start(&mut self, e: &V) -> Result<()> {
        if self.active.is_some() {
            return self
                .send(error(
                    "Conversation already has an active response in progress:",
                    "active_response",
                    e,
                ))
                .await;
        }
        let r = id("resp");
        self.send(response(&r, "in_progress", vec![])).await?;
        let (events, rx) = mpsc::channel(2);
        let ledger = Ledger::default();
        let pipe = Pipeline {
            home: self.home.clone(),
            primary: self.primary.clone(),
            fallback: self.fallback.clone(),
            client: self.client.clone(),
            doc: self.doc.clone(),
            history: self.history.clone(),
            ledger: ledger.clone(),
            response: r.clone(),
            events,
            input: self.input.subscribe(),
        };
        self.active = Some(Active {
            id: r,
            rx,
            ledger,
            task: tokio::spawn(async move { pipe.run().await }),
        });
        Ok(())
    }
    async fn cancel(&mut self, e: &V) -> Result<()> {
        let Some(active) = self.active.take() else {
            return self
                .send(error(
                    "Cancellation failed: no active response found",
                    "no_active_response",
                    e,
                ))
                .await;
        };
        let mut active = active;
        active.task.abort();
        let _ = (&mut active.task).await;
        self.history.append(&mut active.ledger.lock().unwrap());
        let r = active.id.clone();
        drop(active);
        self.send(response(&r, "cancelled", vec![])).await?;
        self.send(json!({"type":"response.cancelled","response_id":r,"response":{"id":r,"status":"cancelled"}})).await?;
        self.check_history()
    }
    async fn handle(&mut self, e: &V) -> Result<()> {
        match e["type"].as_str().unwrap_or("unknown") {
            "session.update" => {
                update(&mut self.doc, &e["session"])?;
                if self.doc["input_audio_format"] == "pcm16" {
                    self.decoder = Filter::default()
                }
                let td = &self.doc["turn_detection"];
                self.vad.threshold(td["threshold"].as_f64().unwrap_or(0.5));
                self.vad.silence = td["silence_duration_ms"].as_u64().unwrap_or(500);
                self.send(json!({"type":"session.updated","session":self.doc}))
                    .await
            }
            "input_audio_buffer.append" => self.append(e).await,
            "input_audio_buffer.clear" => {
                self.audio.clear();
                self.dropped = 0;
                self.vad.reset();
                self.send(json!({"type":"input_audio_buffer.cleared"}))
                    .await
            }
            "input_audio_buffer.commit" => self.commit().await,
            "response.create" => self.start(e).await,
            "response.cancel" => self.cancel(e).await,
            "conversation.item.truncate" => {
                self.send(json!({"type":"conversation.item.truncated","item_id":e["item_id"]}))
                    .await
            }
            "conversation.item.create" => {
                let mut item = e["item"].clone();
                ensure!(item.is_object(), "conversation.item.create missing item");
                if item.get("id").is_none() {
                    item["id"] = json!(id("item"))
                }
                if item["type"] == "message" && item["role"] == "user" {
                    self.history
                        .push(json!({"role":"user","content":text(&item["content"])}))
                }
                if item["type"] == "function_call_output" {
                    let call = &item["call_id"];
                    ensure!(
                        call.as_str().is_some_and(|s| !s.is_empty()),
                        "function_call_output missing call_id"
                    );
                    let output = &item["output"];
                    let value = output
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| output.to_string());
                    if let Some(m) = self
                        .history
                        .iter_mut()
                        .rev()
                        .find(|m| m["role"] == "tool" && m["tool_call_id"] == *call)
                    {
                        m["content"] = json!(value)
                    } else {
                        self.history
                            .push(json!({"role":"tool","tool_call_id":call,"content":value}))
                    }
                }
                self.created(item).await
            }
            kind => {
                self.send(error(
                    &format!("unsupported event type: {kind}"),
                    "unsupported_event",
                    e,
                ))
                .await
            }
        }
    }
    async fn created(&mut self, item: V) -> Result<()> {
        self.check_history()?;
        self.send(json!({"type":"conversation.item.created","item_id":item["id"],"item":item}))
            .await
    }
    async fn append(&mut self, e: &V) -> Result<()> {
        let mut pcm = STANDARD.decode(
            e["audio"]
                .as_str()
                .context("input_audio_buffer.append missing audio")?,
        )?;
        let phone = self.doc["input_audio_format"] == "g711_ulaw";
        let incoming = pcm.len() * if phone { 6 } else { 1 };
        ensure!(incoming <= LIMIT, "audio buffer full");
        if self.audio.len() + incoming > LIMIT {
            if let Some(ms) = self.vad.speech_end() {
                self.stop(ms).await?;
            } else {
                let candidate = self
                    .vad
                    .candidate_start()
                    .map(|ms| speech_skip(ms, num("VAD_PREFIX_PADDING_MS", 300), self.dropped));
                let trim = silence_trim(self.audio.len(), incoming, candidate);
                self.audio.drain(..trim);
                self.dropped += trim as u64;
            }
        }
        if phone {
            self.input.send_replace(Some(Instant::now()));
        }
        // A whole buffered utterance can arrive in one append. Let the runtime
        // service other sockets while a large frame is transcoded and scored.
        let large = pcm.len() > if phone { 1600 } else { 9600 };
        let mut process = || {
            if phone {
                pcm = self.decoder.up(&pcm);
            }
            self.audio.extend(&pcm);
            self.vad.feed(&pcm)
        };
        let events = if large {
            tokio::task::block_in_place(process)
        } else {
            process()
        }?;
        for (start, ms) in events {
            if start {
                let skip = speech_skip(ms, num("VAD_PREFIX_PADDING_MS", 300), self.dropped);
                self.audio.drain(..self.audio.len().min(skip));
                self.send(json!({"type":"input_audio_buffer.speech_started","audio_start_ms":ms}))
                    .await?;
                if self.active.is_some() {
                    self.cancel(e).await?
                }
            } else {
                self.stop(ms).await?
            }
        }
        Ok(())
    }
    async fn stop(&mut self, ms: u64) -> Result<()> {
        self.send(json!({"type":"input_audio_buffer.speech_stopped","audio_end_ms":ms}))
            .await?;
        self.commit().await
    }
    async fn commit(&mut self) -> Result<()> {
        if self.audio.is_empty() {
            return self
                .send(json!({"type":"input_audio_buffer.committed","item_id":null}))
                .await;
        }
        let i = id("item");
        let pcm = std::mem::take(&mut self.audio);
        let voiced = self.vad.voiced();
        eprintln!(
            "turn session={} voiced_ms={voiced} audio_ms={}",
            self.doc["id"],
            pcm.len() / 48
        );
        self.dropped = 0;
        self.vad.reset();
        self.send(json!({"type":"input_audio_buffer.committed","item_id":i}))
            .await?;
        let stt = &self.doc["input_audio_transcription"];
        let enabled = !stt.is_null();
        let transcript = if enabled {
            audio::transcribe(
                &self.client,
                &pcm,
                stt["model"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("whisper-1"),
            )
            .await?
        } else {
            String::new()
        };
        self.created(json!({
            "type":"message", "id":i, "role":"user",
            "content":[{"type":"input_audio","transcript":transcript}]
        }))
        .await?;
        if enabled {
            self.send(json!({
                "type":"conversation.item.input_audio_transcription.completed",
                "item_id":i,"content_index":0,"transcript":transcript
            }))
            .await?;
            if noise(&transcript, voiced) {
                return Ok(());
            }
        }
        self.history
            .push(json!({"role":"user","content":transcript}));
        self.check_history()?;
        if self.doc["turn_detection"]["create_response"] != false {
            self.start(&V::Null).await?
        }
        Ok(())
    }
}
#[test]
fn noise_gate() {
    assert!(noise("Thank you!", 1499));
    assert!(!noise("Thank you!", 1500));
    assert!(noise("...", 2200))
}

#[test]
fn silence_overflow_preserves_padded_candidate() {
    let dropped = 120_000 * 48;
    let onset = 400_000;
    let candidate = speech_skip(onset, 300, dropped);
    let trim = silence_trim(LIMIT, 960, Some(candidate));
    assert_eq!(trim, (280_000 - 300) * 48);
    assert_eq!(speech_skip(onset, 300, dropped + trim as u64), 0);
    assert_eq!(silence_trim(LIMIT - 960, 960, None), 0);
    assert_eq!(silence_trim(LIMIT, 960, None), LIMIT - 60 * 48000);
    assert_eq!(silence_trim(LIMIT, LIMIT - 3, None), LIMIT - 2);
    assert_eq!(silence_trim(LIMIT, 960, Some(0)), LIMIT - 60 * 48000);
}

#[cfg(test)]
mod cause_tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn dropped_reply_is_not_an_invalid_one() {
        for (length, status, expected) in [
            (90, "200 OK", "connection lost"),
            (4, "200 OK", "invalid response"),
            (4, "503 Unavailable", "http 503"),
        ] {
            let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
                .await
                .unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let _ = socket.read(&mut [0; 1024]).await;
                let reply = format!("HTTP/1.1 {status}\r\nContent-Length: {length}\r\n\r\nhtml");
                socket.write_all(reply.as_bytes()).await.unwrap();
            });
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let reply = async {
                client
                    .get(url)
                    .send()
                    .await?
                    .error_for_status()?
                    .json()
                    .await
            };
            let failure: Result<serde_json::Value, reqwest::Error> = reply.await;
            assert_eq!(super::cause(&failure.unwrap_err().into()), expected);
        }
    }
}
