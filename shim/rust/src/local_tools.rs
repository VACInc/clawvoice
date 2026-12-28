use crate::{config::*, patterns::BLOCKS};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use tokio::{
    process::Command,
    time::{Duration, timeout},
};
fn helper() -> String {
    env(
        "HA_SECRET_HELPER",
        "/opt/clawvoice/scripts/read-ha-token.sh",
    )
}
fn url() -> String {
    env("HA_URL", "http://homeassistant.local:8123")
        .trim_end_matches('/')
        .into()
}
pub fn available() -> bool {
    enabled("HA_ENABLED")
        && !url().is_empty()
        && (std::env::var("HA_TOKEN").is_ok_and(|s| !s.trim().is_empty())
            || std::path::Path::new(&helper()).is_file())
}
pub fn system(instructions: &str, ha: bool, external: bool) -> String {
    let now = chrono::Utc::now().with_timezone(&chrono_tz::America::New_York);
    let mut text = if instructions.is_empty() {
        String::new()
    } else {
        format!("{instructions}\n\n")
    };
    text += &format!(
        "Runtime rules:\n- Current local date and time: {} (America/New_York). Answer time/date questions directly using this clock.",
        now.format("%A, %B %-d, %Y, %-I:%M %p %Z")
    );
    if ha {
        text += "\n- For smart-home lights, switches, fans, scenes, thermostat, or home sensor state, call the `home_assistant` tool directly instead of `openclaw_agent_consult`."
    }
    if external {
        text += "\n- CRITICAL TOOL RULE: Never say 'Let me check that for you' or promise to look something up without emitting an actual function tool call in the SAME response. When you need OpenClaw context, reminders, tasks, calendar, email, music/Spotify, web info, or deeper work, emit `openclaw_agent_consult` immediately."
    }
    text
}
fn blocked(command: &str) -> Option<String> {
    if command.trim().is_empty() {
        return Some("Empty Home Assistant command.".into());
    }
    for (label, pattern) in BLOCKS {
        if fancy_regex::Regex::new(pattern)
            .expect("constant")
            .is_match(command)
            .unwrap_or(true)
        {
            return Some(format!(
                "Blocked voice-only Home Assistant action ({label}). Security-sensitive or destructive actions require OpenClaw consult with text approval."
            ));
        }
    }
    None
}
#[derive(Clone, Default)]
pub struct HomeAssistant {
    auth: std::sync::Arc<tokio::sync::OnceCell<String>>,
}

async fn load_auth() -> Result<String> {
    let mut credential = std::env::var("HA_TOKEN").unwrap_or_default();
    if credential.trim().is_empty() {
        let mut cmd = Command::new(helper());
        for (k, _) in std::env::vars_os() {
            if matches!(
                k.to_string_lossy().to_lowercase().as_str(),
                "http_proxy" | "https_proxy" | "all_proxy"
            ) {
                cmd.env_remove(k);
            }
        }
        let out = timeout(Duration::from_secs(10), cmd.kill_on_drop(true).output()).await??;
        ensure!(out.status.success(), "helper failed");
        credential = String::from_utf8(out.stdout)?;
    }
    ensure!(!credential.trim().is_empty(), "empty credential");
    Ok(credential.trim().to_owned())
}

impl HomeAssistant {
    async fn request(&self, client: &reqwest::Client, command: &str) -> Result<Value> {
        let credential = self.auth.get_or_try_init(load_auth).await?;
        let body = json!({
            "text":command.trim(), "language":"en",
            "agent_id":env("HA_AGENT_ID","conversation.home_assistant")
        });
        let res = client
            .post(format!("{}/api/conversation/process", url()))
            .timeout(Duration::from_secs(4))
            .bearer_auth(credential)
            .json(&body)
            .send()
            .await?;
        if !res.status().is_success() {
            return Ok(
                json!({"ok":false,"error":format!("Home Assistant HTTP {}",res.status().as_u16())}),
            );
        }
        let data = res.json::<Value>().await?;
        let response = &data["response"];
        let kind = response["response_type"].as_str().unwrap_or_default();
        let speech = response["speech"]["plain"]["speech"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Done.");
        Ok(json!({"ok":kind!="error","response_type":kind,"speech":speech}))
    }
    pub async fn execute(&self, client: &reqwest::Client, command: &str) -> Value {
        if let Some(reason) = blocked(command) {
            return json!({"ok":false,"blocked":true,"error":reason});
        }
        if !available() {
            return json!({"ok":false,"error":"Local Home Assistant tool is not configured."});
        }
        self.request(client, command)
            .await
            .unwrap_or_else(|_| json!({"ok":false,"error":"Home Assistant request failed"}))
    }
}
#[test]
fn sensitive() {
    for s in [
        "unlock",
        "disarm",
        "open the garage",
        "garage open",
        "disable alarm",
        "delete",
        "factory reset",
        "",
    ] {
        assert!(blocked(s).is_some())
    }
    assert!(blocked("set office lights").is_none())
}
