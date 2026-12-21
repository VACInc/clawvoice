//! The connection pool is shared. Model discovery is scoped to one Realtime session.
use crate::config::num;
use anyhow::{Context, Result};
use reqwest::{Client, Response, Url};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::sync::OnceCell;

pub fn client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .connect_timeout(Duration::try_from_secs_f64(num("LLM_CONNECT_TIMEOUT", 3.))?)
        .read_timeout(Duration::try_from_secs_f64(num(
            "LLM_FIRST_BYTE_TIMEOUT",
            8.,
        ))?)
        .build()?)
}

fn models_url(url: &str) -> Result<Url> {
    let mut models = Url::parse(url)?;
    let path = models.path().trim_end_matches('/');
    let prefix = path
        .strip_suffix("/chat/completions")
        .or_else(|| path.strip_suffix("/completions"))
        .unwrap_or(path);
    models.set_path(&format!("{prefix}/models"));
    models.set_query(None);
    models.set_fragment(None);
    Ok(models)
}

#[derive(Clone)]
pub struct Backend {
    client: Client,
    url: String,
    model: Arc<OnceCell<String>>,
}
impl Backend {
    pub fn new(client: &Client, url: String) -> Self {
        Self {
            client: client.clone(),
            url,
            model: Arc::default(),
        }
    }

    async fn discover(&self) -> Result<String> {
        let body = self
            .client
            .get(models_url(&self.url)?)
            .timeout(Duration::from_secs(10))
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        Ok(body["data"][0]["id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .context("missing model")?
            .to_owned())
    }

    pub async fn stream(&self, mut payload: Value) -> Result<Response> {
        payload["model"] = json!(self.model.get_or_try_init(|| self.discover()).await?);
        Ok(self
            .client
            .post(&self.url)
            .json(&payload)
            .send()
            .await?
            .error_for_status()?)
    }
}

#[test]
fn discovery_path() {
    for suffix in ["", "/", "/chat/completions?model=other", "/completions/"] {
        let url = format!("https://example.org/v1{suffix}");
        assert_eq!(
            models_url(&url).unwrap().as_str(),
            "https://example.org/v1/models"
        );
    }
}
