FROM rust:1.85-slim-bookworm AS builder

WORKDIR /build
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/target/release/face-guard-rs /usr/local/bin/face-guard-rs
COPY static ./static
RUN mkdir -p /app/models /app/data

# Set ORT_DYLIB_PATH when using a custom/GPU libonnxruntime.so build
ENV PORT=8080 \
    DET_ONNX=/app/models/face_detection_yunet_2023mar.onnx \
    REC_ONNX=/app/models/auraface_glintr100.onnx \
    GALLERY_BIN=/app/data/watchlist_embeddings_fp16.bin \
    GALLERY_META=/app/data/watchlist_meta.json \
    INDEX_HTML=/app/static/index.html

EXPOSE 8080
CMD ["/usr/local/bin/face-guard-rs"]
