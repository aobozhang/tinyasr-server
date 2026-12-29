use crate::subtitles::Cue;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::Duration;

const MAX_CUES_PER_REQUEST: usize = 40;
const MAX_CHARS_PER_REQUEST: usize = 3000;

#[derive(Clone, Debug)]
pub struct TranslationConfig {
    pub default_target: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub reasoning_effort: String,
    pub timeout_seconds: u64,
}

impl TranslationConfig {
    pub fn from_env() -> Self {
        fn value(key: &str, fallback: &str) -> String {
            std::env::var(key)
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| fallback.to_string())
        }
        let timeout = value("WHISPER_TRANSLATE_TIMEOUT_SECONDS", "120")
            .parse::<u64>()
            .unwrap_or(120)
            .clamp(10, 600);
        Self {
            default_target: value("WHISPER_TRANSLATE_TARGET", "").to_lowercase(),
            base_url: value("WHISPER_TRANSLATE_BASE_URL", "https://api.deepseek.com"),
            api_key: value("WHISPER_TRANSLATE_API_KEY", ""),
            model: value("WHISPER_TRANSLATE_MODEL", "deepseek-flash"),
            reasoning_effort: value("WHISPER_TRANSLATE_REASONING_EFFORT", "none"),
            timeout_seconds: timeout,
        }
    }

    pub fn is_configured(&self) -> bool {
        !self.base_url.trim().is_empty() && !self.model.trim().is_empty()
    }
}

/// Resolves the request's `target_language` against the configured default. `none`/`off`/`source`
/// explicitly disable translation even when a default is configured.
pub fn resolve_target(requested: Option<&str>, default: &str) -> Option<String> {
    let raw = requested.unwrap_or("").trim().to_lowercase();
    if matches!(raw.as_str(), "none" | "off" | "source") {
        return None;
    }
    if raw.is_empty() {
        return (!default.is_empty()).then(|| default.to_string());
    }
    Some(raw.replace('_', "-"))
}

pub fn is_valid_target(target: &str) -> bool {
    let mut parts = target.split('-');
    let first = parts.next().unwrap_or("");
    if !(2..=3).contains(&first.len()) || !first.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    match parts.next() {
        None => true,
        Some(region) => {
            (2..=8).contains(&region.len())
                && region
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                && parts.next().is_none()
        }
    }
}

fn language_name(target: &str) -> &str {
    match target {
        "zh" | "zh-cn" | "zh-hans" => "Simplified Chinese",
        "zh-tw" | "zh-hant" => "Traditional Chinese",
        "en" => "English",
        "ja" => "Japanese",
        "ko" => "Korean",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "ru" => "Russian",
        other => other,
    }
}

pub fn batch_cues(indexed: &[(usize, String)]) -> Vec<Vec<(usize, String)>> {
    let mut batches = Vec::new();
    let mut current: Vec<(usize, String)> = Vec::new();
    let mut characters = 0usize;
    for (index, text) in indexed {
        let size = text.chars().count();
        if !current.is_empty()
            && (current.len() >= MAX_CUES_PER_REQUEST || characters + size > MAX_CHARS_PER_REQUEST)
        {
            batches.push(std::mem::take(&mut current));
            characters = 0;
        }
        characters += size;
        current.push((*index, text.clone()));
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

pub struct Translator {
    config: TranslationConfig,
    client: reqwest::Client,
}

impl Translator {
    pub fn new(config: TranslationConfig) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_seconds))
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        Ok(Self { config, client })
    }

    pub fn config(&self) -> &TranslationConfig {
        &self.config
    }

    pub fn default_target(&self) -> &str {
        &self.config.default_target
    }

    /// One translated string per cue, keeping order. Empty cues stay empty.
    pub async fn translate(&self, cues: &[Cue], target: &str) -> Result<Vec<String>, String> {
        if !self.config.is_configured() {
            return Err(
                "Translation is not configured. Set WHISPER_TRANSLATE_BASE_URL and WHISPER_TRANSLATE_MODEL."
                    .into(),
            );
        }
        let mut result = vec![String::new(); cues.len()];
        let indexed: Vec<(usize, String)> = cues
            .iter()
            .enumerate()
            .filter_map(|(index, cue)| {
                let text = cue.text.trim();
                (!text.is_empty()).then(|| (index, text.to_string()))
            })
            .collect();
        if indexed.is_empty() {
            return Ok(result);
        }
        let mut merged: Vec<(usize, String)> = Vec::new();
        for batch in batch_cues(&indexed) {
            merged.extend(self.translate_batch(&batch, target).await?);
        }
        for (index, text) in merged {
            if let Some(slot) = result.get_mut(index) {
                *slot = text;
            }
        }
        Ok(result)
    }

    fn request_body(&self, batch: &[(usize, String)], target: &str) -> Value {
        let name = language_name(target);
        let system = format!(
            "You are a professional subtitle translator. Translate each subtitle cue into {name}. \
             Keep the meaning, tone, names and numbers. Do not merge, split, drop or add cues. \
             Reply with only a JSON object of the form {{\"translations\":[{{\"id\":1,\"text\":\"translated text\"}}]}} \
             that contains every input id exactly once."
        );
        let payload: Vec<Value> = batch
            .iter()
            .map(|(index, text)| json!({"id": index + 1, "text": text}))
            .collect();
        let user = format!(
            "Translate these subtitle cues into {name}:\n{}",
            serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into())
        );
        let mut body = json!({
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": 4096,
        });
        if !self.config.reasoning_effort.is_empty() {
            body["reasoning_effort"] = json!(self.config.reasoning_effort);
        }
        body
    }

    async fn post(&self, body: &Value) -> Result<String, String> {
        let url = format!("{}/chat/completions", self.config.base_url.trim_end_matches('/'));
        let mut request = self.client.post(&url).json(body);
        if !self.config.api_key.is_empty() {
            request = request.bearer_auth(&self.config.api_key);
        }
        let response = request
            .send()
            .await
            .map_err(|e| format!("translation request failed: {}", e.without_url()))?;
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            let detail: String = text.chars().take(400).collect();
            let detail = if self.config.api_key.is_empty() {
                detail
            } else {
                detail.replace(&self.config.api_key, "***")
            };
            return Err(format!(
                "translation endpoint returned HTTP {}: {}",
                status.as_u16(),
                detail.trim()
            ));
        }
        let root: Value = serde_json::from_str(&text)
            .map_err(|_| "unexpected translation response".to_string())?;
        root["choices"][0]["message"]["content"]
            .as_str()
            .map(|content| content.to_string())
            .ok_or_else(|| "unexpected translation response".to_string())
    }

    async fn attempt(
        &self,
        body: &Value,
        batch: &[(usize, String)],
    ) -> Result<Vec<(usize, String)>, String> {
        let content = self.post(body).await?;
        parse_translations(&content, batch)
    }

    async fn translate_batch(
        &self,
        batch: &[(usize, String)],
        target: &str,
    ) -> Result<Vec<(usize, String)>, String> {
        let body = self.request_body(batch, target);
        let mut last = self.attempt(&body, batch).await;
        if last.is_err() {
            tokio::time::sleep(Duration::from_millis(600)).await;
            last = self.attempt(&body, batch).await;
        }
        match last {
            Ok(values) => Ok(values),
            Err(error) => {
                if batch.len() > 1 {
                    // Split the batch so a single bad cue cannot poison the whole block.
                    let middle = batch.len() / 2;
                    let mut left = Box::pin(self.translate_batch(&batch[..middle], target)).await?;
                    let right = Box::pin(self.translate_batch(&batch[middle..], target)).await?;
                    left.extend(right);
                    Ok(left)
                } else {
                    Err(error)
                }
            }
        }
    }
}

fn strip_fences(content: &str) -> String {
    let mut text = content.trim();
    if text.starts_with("```") {
        if let Some(newline) = text.find('\n') {
            text = &text[newline + 1..];
        }
        if let Some(closing) = text.rfind("```") {
            text = &text[..closing];
        }
    }
    text.trim().to_string()
}

/// Parses `{"translations":[{"id":..,"text":".."}]}` and requires every batch id exactly once.
fn parse_translations(content: &str, batch: &[(usize, String)]) -> Result<Vec<(usize, String)>, String> {
    let text = strip_fences(content);
    let start = text
        .find('{')
        .ok_or("model reply did not contain a JSON object")?;
    let end = text
        .rfind('}')
        .ok_or("model reply did not contain a JSON object")?;
    if start >= end {
        return Err("model reply did not contain a JSON object".into());
    }
    let root: Value = serde_json::from_str(&text[start..=end])
        .map_err(|_| "model reply was not a translations JSON object".to_string())?;
    let entries = root
        .get("translations")
        .and_then(|value| value.as_array())
        .ok_or("model reply was not a translations JSON object")?;
    let mut map: HashMap<i64, String> = HashMap::new();
    for entry in entries {
        let id = entry
            .get("id")
            .and_then(|value| {
                value
                    .as_i64()
                    .or_else(|| value.as_str().and_then(|s| s.parse().ok()))
            })
            .ok_or("malformed translation entry")?;
        let text = entry
            .get("text")
            .and_then(|value| value.as_str())
            .ok_or("malformed translation entry")?
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(format!("empty translation for cue {id}"));
        }
        if map.insert(id, text).is_some() {
            return Err(format!("duplicate cue id {id}"));
        }
    }
    if map.len() != batch.len() {
        return Err("model reply did not cover every cue".into());
    }
    let mut out = Vec::with_capacity(batch.len());
    for (index, _) in batch {
        let id = (*index as i64) + 1;
        let text = map
            .remove(&id)
            .ok_or("model reply did not cover every cue")?;
        out.push((*index, text));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(ids: &[usize]) -> Vec<(usize, String)> {
        ids.iter().map(|id| (*id, format!("cue {id}"))).collect()
    }

    #[test]
    fn resolve_target_handles_overrides_and_default() {
        assert_eq!(resolve_target(None, "zh"), Some("zh".into()));
        assert_eq!(resolve_target(Some(" ZH-cn "), ""), Some("zh-cn".into()));
        assert_eq!(resolve_target(Some("zh_LOCAL"), ""), Some("zh-local".into()));
        assert_eq!(resolve_target(Some("none"), "zh"), None);
        assert_eq!(resolve_target(Some("source"), "zh"), None);
        assert_eq!(resolve_target(None, ""), None);
    }

    #[test]
    fn validates_target_codes() {
        assert!(is_valid_target("zh"));
        assert!(is_valid_target("zh-cn"));
        assert!(is_valid_target("eng"));
        assert!(!is_valid_target("../x"));
        assert!(!is_valid_target("e"));
        assert!(!is_valid_target("en-us-extra"));
        assert!(!is_valid_target("zh/"));
    }

    #[test]
    fn batches_by_count_and_characters() {
        let short: Vec<(usize, String)> = (0..45).map(|i| (i, "a".into())).collect();
        let batches = batch_cues(&short);
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].len(), 40);

        let long: Vec<(usize, String)> = vec![
            (0, "x".repeat(2000)),
            (1, "y".repeat(2000)),
        ];
        assert_eq!(batch_cues(&long).len(), 2);
    }

    #[test]
    fn request_body_carries_model_target_and_cues() {
        let translator_config = TranslationConfig {
            default_target: String::new(),
            base_url: "http://localhost".into(),
            api_key: String::new(),
            model: "deepseek-flash".into(),
            reasoning_effort: "none".into(),
            timeout_seconds: 30,
        };
        let translator = Translator::new(translator_config).unwrap();
        let body = translator.request_body(&batch(&[2, 6]), "zh");
        assert_eq!(body["model"], "deepseek-flash");
        assert_eq!(body["reasoning_effort"], "none");
        let user = body["messages"][1]["content"].as_str().unwrap();
        assert!(user.contains("\"id\":3"));
        assert!(user.contains("\"id\":7"));
        assert!(user.contains("Simplified Chinese"));
    }

    #[test]
    fn parses_fenced_json_and_trims_text() {
        let content = "```json\n{\"translations\":[{\"id\":1,\"text\":\" 你好 \"},{\"id\":2,\"text\":\"再见\"}]}\n```";
        let parsed = parse_translations(content, &batch(&[0, 1])).unwrap();
        assert_eq!(parsed, vec![(0, "你好".to_string()), (1, "再见".to_string())]);
    }

    #[test]
    fn rejects_missing_duplicate_extra_and_empty_ids() {
        let cases = [
            "{\"translations\":[{\"id\":1,\"text\":\"a\"}]}",
            "{\"translations\":[{\"id\":1,\"text\":\"a\"},{\"id\":1,\"text\":\"b\"}]}",
            "{\"translations\":[{\"id\":1,\"text\":\"a\"},{\"id\":2,\"text\":\"b\"},{\"id\":3,\"text\":\"c\"}]}",
            "{\"translations\":[{\"id\":1,\"text\":\"a\"},{\"id\":2,\"text\":\"  \"}]}",
            "not json at all",
        ];
        for content in cases {
            assert!(parse_translations(content, &batch(&[0, 1])).is_err(), "{content}");
        }
    }
}
