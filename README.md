# tinyasr-server

A small OpenAI-compatible HTTP server around [TinyASR](https://github.com/dkaraush/tinyasr) with
LLM subtitle translation. Transcribe an audio file with the bundled TinyASR model, optionally
translate the subtitle cues through any OpenAI-compatible `/chat/completions` endpoint (DeepSeek
by default), and return SRT/VTT/JSON with the original timings.

Built as a single Rust binary per platform; no Swift/Go runtime, no Python, no GPU. WAV audio is
decoded natively; other containers/codecs use `ffmpeg` from `PATH` when available.

## Binary and cross-platform builds

```
cargo build --release
# target/release/tinyasr-server(.exe)
```

Prebuilt binaries are published on GitHub Releases:
<https://github.com/aobozhang/tinyasr-server/releases> (Linux x86_64/aarch64, macOS arm64,
Windows x86_64; model assets are not bundled and download on first use).

Rust produces one native binary per target triple (not one universal file):

- Linux x86_64 (the NUC8 / Docker target): build on Linux or with `cargo build --release` in WSL.
- macOS arm64 / x86_64: build on macOS.
- Windows x86_64: build in a Windows shell with the MSVC toolchain.

Runtime files live in `--models DIR` (default `./models`, or `TINYASR_MODELS_DIR`), are verified
against pinned SHA-256 sums, and are reused afterwards.

Base assets required at startup:

| File | Size | Purpose |
|---|---|---|
| `silero_vad.onnx` | 2.2 MB | voice activity detection |
| `tinylid.bin` | 4.4 MB | spoken language identification (used when `language` is omitted) |

Recognizer packs (37 packs, **94 language/script codes**) are downloaded on first use into the
same directory. Each pack is ~35–50 MB; the catalog comes from the pinned TinyASR checkpoint
(37 packs covering en, ru, uk, zh-Hans/zh-Hant, ja, ko, yue, fr, de, es, it, pt, ar, hi, vi, th,
tr, pl, nl, … ). `models/` ships with `en-ru-uk.tzf`, `ja.tzf` and `ko.tzf` pre-seeded (~125 MB
with the base assets), so English, Russian, Ukrainian, Japanese and Korean work offline; other
languages download once from `raw.githubusercontent.com`, or can be pre-copied into `models/`
(`<name>.tzf`, names listed by `GET /v1/languages`).

## Run

```sh
./tinyasr-server --host 0.0.0.0 --port 12017 --models /models --threads 4
```

| Flag / env | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | listen address |
| `--port` | `12017` | listen port |
| `--models DIR` / `TINYASR_MODELS_DIR` | `./models` | model cache (base assets + language packs, downloaded on demand) |
| `--threads N` | `min(4, CPUs)` | TinyASR / TinyLID worker threads |
| `--model ID` | `tinyasr` | default model when a request omits `model`: `tinyasr` (beam 4, quality) or `tinyasr-fast` (beam 1, fastest) |
| `WHISPER_API_KEY` | unset | when set, POST routes require `Authorization: Bearer <key>` |
| `TINYASR_MAX_PACKS` | `2` | recognizer packs kept resident in memory (least-recently-used evicted) |
| `WHISPER_TRANSLATE_TARGET` | empty | default target language (e.g. `zh`); empty means translation only when the request sets `target_language` |
| `WHISPER_TRANSLATE_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible base URL (client calls `{base}/chat/completions`) |
| `WHISPER_TRANSLATE_API_KEY` | empty | bearer token for the translation endpoint |
| `WHISPER_TRANSLATE_MODEL` | `deepseek-flash` | chat model |
| `WHISPER_TRANSLATE_REASONING_EFFORT` | `none` | sent as `reasoning_effort` (DeepSeek needs `none` to skip thinking mode) |
| `WHISPER_TRANSLATE_TIMEOUT_SECONDS` | `120` | per-request timeout |
| `LOG_LEVEL` / `RUST_LOG` | `info` | `error` / `warn` / `info` / `debug`; logs go to stderr (`docker logs tinyasr-server`). Info logs one line per request (bytes/model/language/format), auto-detected language, pack loads/evictions, transcription speed, translation timing and total duration |

## HTTP API

- `GET /health` → `{"status":"ok"}`
- `GET /v1/models` → `tinyasr`, `tinyasr-fast` (plus pack/language counts)
- `GET /v1/languages` → every supported `{code, pack}` (94 codes, 37 packs)
- `POST /v1/audio/transcriptions` (multipart/form-data)
  - `file` (required): WAV natively (PCM 8/16/24/32, float 32/64, mono/stereo, any rate, resampled to 16 kHz) or any format `ffmpeg` can decode. Max upload 512 MiB, audio max 2 hours.
  - `model`: `tinyasr` (quality, default) or `tinyasr-fast` (fast). Unknown model names fall back to quality beam.
  - `language`: any catalog code (`en`, `ru`, `uk`, `zh-Hans`/`zh-Hant`, `ja`, `ko`, `yue`, `fr`, `de`, `es`, `pt`, `ar`, `ar-EG`, …). BCP 47 tags and common aliases resolve to the right pack: `zh`/`zh-CN` → `zh-Hans`, `zh-TW`/`zh-HK`/`zh-Hant` → `zh-Hant`, `en-US` → `en`, `pt-BR` → `pt`, `sr-Latn` → `sr_latn`. Omit or `auto` to detect with TinyLID. Unknown codes return 400 with the list endpoint hint.
  - `response_format`: `json` (default), `text`, `srt`, `vtt`, `verbose_json`.
  - `target_language`: translation target for this request, e.g. `zh` (hyphen variants such as `zh-cn` work). `none`/`off`/`source` explicitly disables translation even when a default target is configured. Overrides `WHISPER_TRANSLATE_TARGET`. If the audio is already in the target language (same base code), translation is skipped.
  - `stream=true` and `diarize=true` are rejected (not supported).
- `POST /v1/audio/translations`: same fields, always translates into English (any supported source language; English audio is returned unchanged without an LLM call).

`verbose_json` includes `language` (detected or requested) and `segments` with start/end times;
`json` and `text` carry the full transcript (translated when a target is active). SRT/VTT keep
timings unchanged; lines are wrapped at 42 characters.

Translation calls are batched (40 cues / 3000 characters), validated for complete cue ids, retried
once, and split in half on failure down to single cues. If translation fails the request returns
HTTP 503 with the reason.

## WhisperSubs (Jellyfin plugin fork)

Add a worker row pointing at `http://<host>:12017` (base URL, no `/v1`), dialect
`OpenAI-compatible`, **Model** `tinyasr-fast`, **API key** matching `WHISPER_API_KEY`, **Upload
format** `WAV` (default; FLAC/Opus/mp3 need ffmpeg, which the Docker image only includes with
`--build-arg WITH_FFMPEG=1`), and **Translation targets** `en, zh`. The plugin sends
`language=<source>` for transcription and `target_language=zh` for the Chinese pass.

## Docker

```sh
docker build -t tinyasr-server .
docker run -d --name tinyasr-server -p 12017:12017 \
  -v tinyasr-models:/models \
  -e WHISPER_API_KEY=change-me \
  -e WHISPER_TRANSLATE_API_KEY=sk-... \
  tinyasr-server
# Chinese subtitles by default for every request:
#   -e WHISPER_TRANSLATE_TARGET=zh
```

The image builds from source on the host architecture (amd64 on the NUC8, arm64 on Apple
Silicon). The default runtime image is ~157 MB and decodes WAV natively; add
`--build-arg WITH_FFMPEG=1` (adds ~550 MB, mostly codec libraries) to also accept
mp3/m4a/flac/ogg uploads in the container.

Base images and Debian apt default to domestic mirrors (`docker.1ms.run/library/`,
`mirrors.aliyun.com`); override with `IMAGE_REGISTRY=library/` and `APT_MIRROR=deb.debian.org`
(compose reads both from the environment / `.env`).

## Limitations

- Language packs download on first use into the models directory (needs access to
  `raw.githubusercontent.com`); pre-seed `models/<name>.tzf` for offline use.
- One audio request at a time, from upload buffering through translation: concurrent requests
  wait for the single request slot before their body is read, so peak memory is bounded by one
  request. Uploads are capped at 256 MB and 7200 seconds of audio; over-long WAVs are rejected
  from the header before any decoded buffer is allocated.
- Loaded packs stay in RAM up to `TINYASR_MAX_PACKS` (default 2); switching languages reloads
  from disk (the `.tzf` file is cached, not re-downloaded).
- No streaming, no diarization, no translation of word-level timestamps.
- The Docker compose file caps the container at 1400 MB (`mem_limit`) with json-file log
  rotation, so an unexpected spike restarts the container instead of taking down the host.
- Translation quality and cost are those of the configured LLM endpoint; the subtitle text is
  sent to that endpoint.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

`vendor/TinyASR` and `vendor/TinyASRGPU` are GPL-3.0-or-later copies of
[`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (revision
`fe093cb214523821999dc66caca0a5ba0d87c07e`), taken from the snapshot vendored by
`pfrankov/whisper-server`. Model assets download at runtime and remain under their upstream
licenses.

Source: https://github.com/aobozhang/tinyasr-server
