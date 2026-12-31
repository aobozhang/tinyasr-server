mod assets;
mod audio;
mod log;
mod subtitles;
mod translate;

use log::{log_debug as debug, log_error as error, log_info as info, log_warn as warn};
use std::time::Instant;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use subtitles::Cue;
use tinyasr::{Files, Models, Transcription};
use translate::{TranslationConfig, Translator};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_MODEL: &str = "tinyasr";
// One hour of 16 kHz mono s16 WAV is ~115 MB; the WhisperSubs plugin splits longer audio
// into one-hour pieces, and a 256 MB cap keeps direct oversized uploads from exhausting RAM.
const MAX_UPLOAD_BYTES: usize = 256 * 1024 * 1024;

struct Config {
    host: String,
    port: u16,
    models_dir: PathBuf,
    threads: usize,
    default_model: String,
}

/// Recognizer packs loaded on demand from the catalog, cached in memory with a resident limit.
struct PackManager {
    dir: PathBuf,
    catalog: assets::Catalog,
    vad: Vec<u8>,
    client: reqwest::Client,
    threads: usize,
    max_packs: usize,
    cache: tokio::sync::Mutex<PackCache>,
}

#[derive(Default)]
struct PackCache {
    entries: HashMap<String, (Arc<Models>, u64)>,
    tick: u64,
}

impl PackManager {
    async fn pack(&self, pack: &assets::PackInfo) -> Result<Arc<Models>, String> {
        let mut cache = self.cache.lock().await;
        cache.tick += 1;
        let tick = cache.tick;
        if let Some((models, last_used)) = cache.entries.get_mut(&pack.name) {
            *last_used = tick;
            debug!("pack cache hit: {}", pack.name);
            return Ok(models.clone());
        }
        // Evict before loading so the new pack never adds one more resident model on top of a full cache.
        while cache.entries.len() >= self.max_packs.max(1) && !cache.entries.is_empty() {
            let oldest = cache
                .entries
                .iter()
                .min_by_key(|(_, (_, last_used))| *last_used)
                .map(|(name, _)| name.clone());
            match oldest {
                Some(name) => {
                    info!("evicting least-recently-used pack {name}");
                    cache.entries.remove(&name);
                }
                None => break,
            }
        }
        let started = Instant::now();
        info!("loading pack {} ({} languages)", pack.name, pack.languages.len());
        let bytes = assets::ensure_pack(&self.dir, &self.catalog.revision, pack, &self.client).await?;
        debug!("pack {} on disk ({} bytes)", pack.name, bytes.len());
        let vad = self.vad.clone();
        let threads = self.threads;
        let models = tokio::task::spawn_blocking(move || -> Result<Models, String> {
            let mut loaded = Models::load(Files { asr: &bytes, vad: &vad })
                .map_err(|error| error.to_string())?;
            loaded.set_threads(threads);
            Ok(loaded)
        })
        .await
        .map_err(|error| format!("model load task failed: {error}"))??;
        let models = Arc::new(models);
        cache.entries.insert(pack.name.clone(), (models.clone(), tick));
        info!(
            "pack {} ready in {:.2}s",
            pack.name,
            started.elapsed().as_secs_f32()
        );
        Ok(models)
    }
}

#[derive(Clone)]
struct AppState {
    packs: Arc<PackManager>,
    lid: Arc<tinyasr::lid::Model>,
    translator: Arc<Translator>,
    api_key: Option<String>,
    default_model: String,
    /// One audio request in flight at a time: upload buffering, decoding, language detection,
    /// transcription and translation all happen under this permit, so peak memory is bounded by
    /// one request instead of N concurrent uploads.
    requests: Arc<tokio::sync::Semaphore>,
}

#[tokio::main]
async fn main() {
    log::init();
    audio::cleanup_stale_temp_files();
    let config = match parse_args() {
        Ok(Some(config)) => config,
        Ok(None) => return,
        Err(message) => {
            eprintln!("tinyasr-server: {message}");
            std::process::exit(2);
        }
    };
    let (vad, lid_bytes) = match assets::ensure_base(&config.models_dir).await {
        Ok(files) => files,
        Err(error) => {
            eprintln!("tinyasr-server: {error}");
            std::process::exit(1);
        }
    };
    let catalog = assets::catalog();
    let mut lid = match tinyasr::lid::Model::from_bytes(&lid_bytes) {
        Ok(lid) => lid,
        Err(error) => {
            eprintln!("tinyasr-server: could not load TinyLID: {error}");
            std::process::exit(1);
        }
    };
    lid.set_threads(config.threads);
    drop(lid_bytes);
    let client = match reqwest::Client::builder().timeout(Duration::from_secs(300)).build() {
        Ok(client) => client,
        Err(error) => {
            eprintln!("tinyasr-server: http client: {error}");
            std::process::exit(1);
        }
    };
    let max_packs = std::env::var("TINYASR_MAX_PACKS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value >= 1)
        .unwrap_or(2);
    let packs = PackManager {
        dir: config.models_dir.clone(),
        catalog,
        vad,
        client,
        threads: config.threads,
        max_packs,
        cache: tokio::sync::Mutex::new(PackCache::default()),
    };
    let pack_count = packs.catalog.models.len();
    let language_count = packs.catalog.languages().len();
    let resident_limit = packs.max_packs;
    let translator = match Translator::new(TranslationConfig::from_env()) {
        Ok(translator) => translator,
        Err(error) => {
            eprintln!("tinyasr-server: {error}");
            std::process::exit(1);
        }
    };
    let api_key = std::env::var("WHISPER_API_KEY")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let translate_cfg = translator.config().clone();
    info!(
        "user={}",
        std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_else(|_| "unknown".into())
    );
    info!(
        "config: host={} port={} models={} threads={} default_model={} max_packs={} auth={} translate={} model={} default_target={}",
        config.host,
        config.port,
        config.models_dir.display(),
        config.threads,
        config.default_model,
        max_packs,
        if api_key.is_some() { "bearer" } else { "none" },
        if translate_cfg.is_configured() { "on" } else { "off" },
        translate_cfg.model,
        if translate_cfg.default_target.is_empty() { "none" } else { &translate_cfg.default_target },
    );
    let state = AppState {
        packs: Arc::new(packs),
        lid: Arc::new(lid),
        translator: Arc::new(translator),
        api_key,
        default_model: config.default_model.clone(),
        requests: Arc::new(tokio::sync::Semaphore::new(1)),
    };
    let app = Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/languages", get(list_languages))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/translations", post(translations))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(state);
    let address = format!("{}:{}", config.host, config.port);
    let listener = match tokio::net::TcpListener::bind(&address).await {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("tinyasr-server: cannot listen on {address}: {error}");
            std::process::exit(1);
        }
    };
    info!(
        "tinyasr-server {VERSION} listening on http://{address} (models: {}, packs: {pack_count}, languages: {language_count}, max resident: {resident_limit}, log_level={})",
        config.models_dir.display(),
        if log::enabled(log::DEBUG) { "debug" } else { "info" },
    );
    if let Err(error) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        error!("server error: {error}");
        std::process::exit(1);
    }
}

fn parse_args() -> Result<Option<Config>, String> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 12017;
    let mut models_dir = std::env::var("TINYASR_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models"));
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4);
    let mut default_model = DEFAULT_MODEL.to_string();
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        let mut value = |name: &str| -> Result<String, String> {
            args.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match argument.as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(None);
            }
            "--version" | "-V" => {
                println!("tinyasr-server {VERSION}");
                return Ok(None);
            }
            "--host" => host = value("--host")?,
            "--port" => {
                port = value("--port")?
                    .parse()
                    .map_err(|_| "invalid --port".to_string())?;
                if port == 0 {
                    return Err("invalid --port".into());
                }
            }
            "--models" => models_dir = PathBuf::from(value("--models")?),
            "--threads" => {
                threads = value("--threads")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads".to_string())?
                    .max(1);
            }
            "--model" => default_model = value("--model")?,
            other => return Err(format!("unexpected argument: {other} (see --help)")),
        }
    }
    Ok(Some(Config {
        host,
        port,
        models_dir,
        threads,
        default_model,
    }))
}

fn print_help() {
    println!(
        "tinyasr-server {VERSION}\n\
         OpenAI-compatible TinyASR transcription server with LLM subtitle translation.\n\n\
         Usage: tinyasr-server [OPTIONS]\n\n\
         Options:\n\
         \x20 --host ADDRESS           Listen address (default 127.0.0.1)\n\
         \x20 --port PORT              Listen port (default 12017)\n\
         \x20 --models DIRECTORY       Model cache directory (default ./models, env TINYASR_MODELS_DIR)\n\
         \x20                               Language packs download here on first use.\n\
         \x20 --threads N              Recognition threads (default min(4, CPUs))\n\
         \x20 --model ID               Default transcription model: tinyasr (quality) or tinyasr-fast (default tinyasr)\n\
         \x20 --version                Print the version\n\
         \x20 --help                   Show this help\n\n\
         Environment:\n\
         \x20 WHISPER_API_KEY                 Require Authorization: Bearer <key> on POST routes\n\
         \x20 TINYASR_MAX_PACKS              Recognizer packs kept resident in memory (default 2)\n\
         \x20 WHISPER_TRANSLATE_TARGET        Default target language (e.g. zh); empty = only per request\n\
         \x20 WHISPER_TRANSLATE_BASE_URL      OpenAI-compatible base URL (default https://api.deepseek.com)\n\
         \x20 WHISPER_TRANSLATE_API_KEY       Bearer token for the translation endpoint\n\
         \x20 WHISPER_TRANSLATE_MODEL         Chat model for translation (default deepseek-flash)\n\
         \x20 WHISPER_TRANSLATE_REASONING_EFFORT  reasoning_effort sent with each request (default none)\n\
         \x20 WHISPER_TRANSLATE_TIMEOUT_SECONDS   Per-request timeout (default 120)\n\
         \x20 LOG_LEVEL / RUST_LOG             error | warn | info (default) | debug\n\n\
         Endpoints:\n\
         \x20 GET  /health\n\
         \x20 GET  /v1/models\n\
         \x20 GET  /v1/languages              Every supported language code and its pack\n\
         \x20 POST /v1/audio/transcriptions   multipart: file, model, language (any supported code or auto),\n\
         \x20                               response_format, target_language (overrides the default; none disables)\n\
         \x20 POST /v1/audio/translations     same, always translating into English"
    );
}

async fn root() -> Json<Value> {
    Json(json!({"service": "tinyasr-server", "version": VERSION}))
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {"id": "tinyasr", "object": "model", "owned_by": "tinyasr"},
            {"id": "tinyasr-fast", "object": "model", "owned_by": "tinyasr"}
        ],
        "default": state.default_model,
        "packs": state.packs.catalog.models.len(),
        "languages": state.packs.catalog.languages().len()
    }))
}

async fn list_languages(State(state): State<AppState>) -> Json<Value> {
    let languages: Vec<Value> = state
        .packs
        .catalog
        .languages()
        .into_iter()
        .map(|(code, pack)| json!({"code": code, "pack": pack}))
        .collect();
    Json(json!({"object": "list", "data": languages}))
}

fn api_error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = match status.as_u16() {
        400 | 401 | 403 | 404 | 413 | 422 => "invalid_request_error",
        429 => "rate_limit_error",
        _ => "server_error",
    };
    let body = json!({
        "error": {
            "message": message.into(),
            "type": kind,
            "param": Value::Null,
            "code": Value::Null
        }
    });
    (status, Json(body)).into_response()
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Option<Response> {
    let key = state.api_key.as_ref()?;
    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .unwrap_or("");
    if provided.as_bytes() == key.as_bytes() {
        None
    } else {
        Some(api_error(StatusCode::UNAUTHORIZED, "invalid API key"))
    }
}

struct Upload {
    bytes: Bytes,
    language: Option<String>,
    format: String,
    model: Option<String>,
    target_language: Option<String>,
    stream: bool,
    diarize: bool,
}

async fn parse_multipart(mut multipart: Multipart) -> Result<Upload, Response> {
    let mut upload = Upload {
        bytes: Bytes::new(),
        language: None,
        format: "json".into(),
        model: None,
        target_language: None,
        stream: false,
        diarize: false,
    };
    let mut got_file = false;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, format!("invalid multipart body: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            upload.bytes = field
                .bytes()
                .await
                .map_err(|e| api_error(StatusCode::BAD_REQUEST, format!("could not read file: {e}")))?;
            got_file = true;
            continue;
        }
        let value = String::from_utf8_lossy(
            &field
                .bytes()
                .await
                .map_err(|e| api_error(StatusCode::BAD_REQUEST, format!("could not read {name}: {e}")))?,
        )
        .trim()
        .to_string();
        match name.as_str() {
            "language" => upload.language = (!value.is_empty()).then_some(value),
            "response_format" => upload.format = value.to_lowercase(),
            "model" => upload.model = (!value.is_empty()).then_some(value),
            "target_language" => upload.target_language = Some(value),
            "stream" => upload.stream = matches!(value.to_lowercase().as_str(), "true" | "1"),
            "diarize" => upload.diarize = matches!(value.to_lowercase().as_str(), "true" | "1"),
            _ => {}
        }
    }
    if !got_file || upload.bytes.is_empty() {
        return Err(api_error(StatusCode::BAD_REQUEST, "the uploaded file is empty"));
    }
    Ok(upload)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    VerboseJson,
}

fn parse_format(raw: &str) -> Result<Format, Response> {
    match raw.trim().to_lowercase().as_str() {
        "" | "json" => Ok(Format::Json),
        "text" => Ok(Format::Text),
        "srt" => Ok(Format::Srt),
        "vtt" => Ok(Format::Vtt),
        "verbose_json" => Ok(Format::VerboseJson),
        "diarized_json" => Err(api_error(
            StatusCode::BAD_REQUEST,
            "diarized_json is not supported",
        )),
        other => Err(api_error(
            StatusCode::BAD_REQUEST,
            format!("unsupported response_format '{other}'"),
        )),
    }
}

fn is_auto_language(raw: Option<&str>) -> bool {
    match raw {
        None => true,
        Some(value) => {
            let value = value.trim();
            value.is_empty() || value.eq_ignore_ascii_case("auto")
        }
    }
}

fn beam_for(model: &str) -> usize {
    if model.to_lowercase().contains("fast") {
        1
    } else {
        tinyasr::DEFAULT_BEAM
    }
}

/// Picks the most likely spoken language with TinyLID, restricted to the catalog's languages.
fn detect_language(
    lid: &tinyasr::lid::Model, samples: &[f32], catalog: &assets::Catalog,
) -> Option<String> {
    let probabilities = lid.predict(samples, tinyasr::lid::Mode::Fast);
    let allowed = catalog.language_bases();
    let restricted = lid.restrict(&probabilities, &allowed);
    for (code, _) in lid.top(&restricted, 8) {
        // TinyLID uses ISO 639-2/alias codes for a few languages; map them to catalog bases.
        let candidate = match code {
            "nb" => "no",
            "cmn" => "zh",
            "iw" => "he",
            "in" => "id",
            other => other,
        };
        if candidate == "other" {
            continue;
        }
        if let Some((language, _)) = catalog.find_language(candidate) {
            return Some(language);
        }
    }
    None
}

fn text_response(content_type: &'static str, body: String) -> Response {
    ([("content-type", content_type)], body).into_response()
}

async fn transcriptions(
    State(state): State<AppState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    handle_transcription(state, headers, multipart, None).await
}

async fn translations(
    State(state): State<AppState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Response {
    handle_transcription(state, headers, multipart, Some("en")).await
}

async fn handle_transcription(
    state: AppState,
    headers: HeaderMap,
    multipart: Multipart,
    forced_target: Option<&str>,
) -> Response {
    let request_started = Instant::now();
    let endpoint = if forced_target.is_some() {
        "/v1/audio/translations"
    } else {
        "/v1/audio/transcriptions"
    };
    if let Some(response) = check_auth(&state, &headers) {
        warn!("{endpoint}: unauthorized request");
        return response;
    }
    // Acquire BEFORE reading the body: gate upload buffering, decoding and transcription together.
    let wait_started = Instant::now();
    let _request_slot = match state.requests.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "server is shutting down"),
    };
    if wait_started.elapsed().as_secs() >= 1 {
        info!("{endpoint}: waited {:.1}s for the request slot", wait_started.elapsed().as_secs_f32());
    }
    let upload = match parse_multipart(multipart).await {
        Ok(upload) => upload,
        Err(response) => {
            warn!("{endpoint}: bad request (multipart)");
            return response;
        }
    };
    info!(
        "{endpoint}: {} bytes, model={} language={} target={} format={}",
        upload.bytes.len(),
        upload.model.as_deref().unwrap_or(&state.default_model),
        upload.language.as_deref().unwrap_or("auto"),
        upload
            .target_language
            .as_deref()
            .unwrap_or(if forced_target == Some("en") { "en" } else { "default" }),
        upload.format
    );
    if upload.stream {
        return api_error(StatusCode::BAD_REQUEST, "streaming is not supported");
    }
    if upload.diarize {
        return api_error(StatusCode::BAD_REQUEST, "diarization is not supported");
    }
    let format = match parse_format(&upload.format) {
        Ok(format) => format,
        Err(response) => return response,
    };
    let target = match forced_target {
        Some(target) => Some(target.to_string()),
        None => {
            let target = translate::resolve_target(
                upload.target_language.as_deref(),
                state.translator.default_target(),
            );
            if let Some(value) = &target {
                if !translate::is_valid_target(value) {
                    return api_error(StatusCode::BAD_REQUEST, "invalid target_language");
                }
            }
            target
        }
    };
    if target.is_some() && !state.translator.config().is_configured() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "Translation is not configured. Set WHISPER_TRANSLATE_BASE_URL and WHISPER_TRANSLATE_MODEL.",
        );
    }
    let samples = Arc::new(match audio::decode(&upload.bytes) {
        Ok(samples) => samples,
        Err(error) => {
            warn!("{endpoint}: audio decode failed: {error}");
            return api_error(StatusCode::BAD_REQUEST, error);
        }
    });
    drop(upload.bytes);
    let audio_seconds = samples.len() as f32 / audio::SAMPLE_RATE as f32;
    debug!("decoded {audio_seconds:.1}s of audio");
    let language_code: String = if is_auto_language(upload.language.as_deref()) {
        let detect_started = Instant::now();
        let lid = state.lid.clone();
        let catalog = state.packs.catalog.clone();
        let audio_samples = samples.clone();
        let detected = tokio::task::spawn_blocking(move || {
            detect_language(&lid, audio_samples.as_slice(), &catalog)
        })
        .await;
        match detected {
            Ok(Some(language)) => {
                info!(
                    "auto-detected language: {language} ({:.0} ms)",
                    detect_started.elapsed().as_secs_f32() * 1000.0
                );
                language
            }
            Ok(None) => {
                warn!("{endpoint}: could not detect spoken language");
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "could not detect the spoken language; pass language explicitly (GET /v1/languages lists the codes)",
                );
            }
            Err(error) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("language detection failed: {error}"),
                );
            }
        }
    } else {
        let raw = upload.language.as_deref().unwrap_or("").trim();
        match state.packs.catalog.find_language(raw) {
            Some((language, _)) => language,
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    format!("unsupported language '{raw}'; GET /v1/languages lists the supported codes"),
                );
            }
        }
    };
    let pack = match state.packs.catalog.find_language(&language_code) {
        Some((_, pack)) => pack.clone(),
        None => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "language catalog mismatch"),
    };
    let models = match state.packs.pack(&pack).await {
        Ok(models) => models,
        Err(error) => {
            warn!("{endpoint}: could not prepare pack {}: {error}", pack.name);
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("Could not prepare TinyASR pack '{}': {error}", pack.name),
            );
        }
    };
    let beam = beam_for(upload.model.as_deref().unwrap_or(&state.default_model));
    let transcription_started = Instant::now();
    let audio_samples = samples.clone();
    let language_for_transcription = language_code.clone();
    let transcribed = tokio::task::spawn_blocking(
        move || -> Result<(Vec<Vec<tinyasr::Word>>, String, f32), String> {
            let duration = audio_samples.len() as f32 / audio::SAMPLE_RATE as f32;
            let langs: Vec<&str> = vec![language_for_transcription.as_str()];
            let mut transcription =
                Transcription::new(models.as_ref(), audio_samples.as_slice(), &langs, beam);
            let mut pieces = Vec::new();
            while let Some(piece) = transcription.next() {
                pieces.push(piece);
            }
            let detected = transcription.lang().to_string();
            Ok((pieces, detected, duration))
        },
    )
    .await;
    let (pieces, detected_language, duration) = match transcribed {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            error!("{endpoint}: transcription failed: {error}");
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, error);
        }
        Err(error) => {
            error!("{endpoint}: transcription task failed: {error}");
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("transcription task failed: {error}"),
            );
        }
    };
    let transcribe_seconds = transcription_started.elapsed().as_secs_f32();
    let mut cues: Vec<Cue> = subtitles::cues_from_words(&pieces);
    info!(
        "transcribed {duration:.1}s -> {} cues in {transcribe_seconds:.1}s ({:.1}x realtime) [pack={} beam={beam} language={language_code}]",
        cues.len(),
        if transcribe_seconds > 0.001 { duration / transcribe_seconds } else { 0.0 },
        pack.name,
    );
    // Translating into the language the audio is already in is a no-op.
    let target = match target {
        Some(value)
            if assets::base_language(&detected_language) == assets::base_language(&value) =>
        {
            None
        }
        other => other,
    };
    if let Some(target) = target {
        info!(
            "translating {} cues from {} to {target} via {} ({})",
            cues.len(),
            assets::base_language(&detected_language),
            state.translator.config().model,
            state.translator.config().base_url,
        );
        let translate_started = Instant::now();
        let texts = match state.translator.translate(&cues, &target).await {
            Ok(texts) => texts,
            Err(error) => {
                warn!("{endpoint}: translation to {target} failed: {error}");
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Translation failed: {error}"),
                );
            }
        };
        for (cue, text) in cues.iter_mut().zip(texts) {
            cue.text = subtitles::wrap_lines(&text, subtitles::WRAP_CHARS);
        }
        info!(
            "translated {} cues to {target} in {:.2}s",
            cues.len(),
            translate_started.elapsed().as_secs_f32()
        );
    } else if forced_target.is_some() {
        debug!("source is already English; skipping translation");
    }
    let response = match format {
        Format::Srt => {
            text_response("application/x-subrip; charset=utf-8", subtitles::format_srt(&cues))
        }
        Format::Vtt => text_response("text/vtt; charset=utf-8", subtitles::format_vtt(&cues)),
        Format::Text => text_response("text/plain; charset=utf-8", subtitles::plain_text(&cues)),
        Format::Json => Json(json!({"text": subtitles::plain_text(&cues)})).into_response(),
        Format::VerboseJson => Json(subtitles::verbose_json(
            &cues,
            assets::base_language(&detected_language),
            duration,
        ))
        .into_response(),
    };
    info!(
        "{endpoint}: done in {:.2}s",
        request_started.elapsed().as_secs_f32()
    );
    response
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
