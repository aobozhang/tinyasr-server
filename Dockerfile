# syntax=docker/dockerfile:1

FROM rust:1.91-slim-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY vendor ./vendor
COPY src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim AS runtime
# WAV audio is decoded natively; build with --build-arg WITH_FFMPEG=1 to also accept mp3/m4a/flac/ogg.
ARG WITH_FFMPEG=0
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && if [ "$WITH_FFMPEG" = "1" ]; then apt-get install -y --no-install-recommends ffmpeg; fi \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/target/release/tinyasr-server /usr/local/bin/tinyasr-server

# Models are downloaded and verified into /models on first start; mount a volume to keep them.
ENV TINYASR_MODELS_DIR=/models \
    WHISPER_TRANSLATE_BASE_URL=https://api.deepseek.com \
    WHISPER_TRANSLATE_MODEL=deepseek-flash \
    WHISPER_TRANSLATE_TARGET=""

VOLUME ["/models"]
EXPOSE 12017
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:12017/health || exit 1

ENTRYPOINT ["tinyasr-server"]
CMD ["--host", "0.0.0.0", "--port", "12017"]
