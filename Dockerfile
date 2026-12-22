# syntax=docker/dockerfile:1

FROM rust:1-slim-trixie AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        pkg-config \
        libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build/rust

# Cache compiled dependencies separately from application source.
COPY rust/Cargo.toml rust/Cargo.lock ./
RUN mkdir -p src \
    && printf 'pub fn _stub() {}\n' > src/lib.rs \
    && printf 'fn main() {}\n' > src/main.rs \
    && cargo build --release --locked \
    && rm -rf src

# Build the real Kestrel binary.
COPY rust/src ./src
RUN touch src/lib.rs src/main.rs \
    && cargo build --release --locked \
    && strip target/release/kestrel

FROM debian:trixie-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgcc-s1 \
        libssl3t64 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 kestrel \
    && useradd --system --uid 10001 --gid kestrel --home-dir /data --no-create-home kestrel \
    && mkdir -p /data/models /app/static \
    && chown -R kestrel:kestrel /data /app

COPY --from=builder /build/rust/target/release/kestrel /usr/local/bin/kestrel

# Copy static assets last so UI-only edits reuse the cached Rust build layer.
COPY --chown=kestrel:kestrel rust/static /app/static

USER kestrel
WORKDIR /app

ENV HOST=0.0.0.0 \
    PORT=8090 \
    KESTREL_DB_PATH=/data/kestrel.db \
    KESTREL_MODEL_CACHE=/data/models \
    KESTREL_STATIC_DIR=/app/static \
    KESTREL_EMBEDDER=fastembed

VOLUME ["/data"]
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8090}/api/health" >/dev/null || exit 1

CMD ["/usr/local/bin/kestrel"]
