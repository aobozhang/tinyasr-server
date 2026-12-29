# syntax=docker/dockerfile:1
# Base images and apt use domestic mirrors by default; override with
# --build-arg IMAGE_REGISTRY=library/ --build-arg APT_MIRROR=deb.debian.org for official sources.
ARG IMAGE_REGISTRY=docker.1ms.run/library/
ARG APT_MIRROR=mirrors.aliyun.com

FROM ${IMAGE_REGISTRY}rust:1.91-slim-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY vendor ./vendor
COPY src ./src
RUN cargo build --release --locked

FROM ${IMAGE_REGISTRY}debian:bookworm-slim AS runtime
ARG APT_MIRROR
# WAV audio is decoded natively; build with --build-arg WITH_FFMPEG=1 to also accept mp3/m4a/flac/ogg.
ARG WITH_FFMPEG=0
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i -e "s|deb.debian.org|${APT_MIRROR}|g" -e "s|security.debian.org|${APT_MIRROR}|g" \
            /etc/apt/sources.list.d/debian.sources; \
    elif [ -f /etc/apt/sources.list ]; then \
        sed -i -e "s|deb.debian.org|${APT_MIRROR}|g" -e "s|security.debian.org|${APT_MIRROR}|g" \
            /etc/apt/sources.list; \
    fi \
    && apt-get update \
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
