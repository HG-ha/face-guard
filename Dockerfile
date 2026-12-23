FROM rust:1-slim-bookworm AS builder

WORKDIR /build
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim

ARG TARGETARCH
ARG ORT_VERSION=1.22.0
ARG INCLUDE_MODELS=false

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl ffmpeg libgomp1 && \
    case "${TARGETARCH}" in \
        amd64) ORT_ARCH="x64" ;; \
        arm64) ORT_ARCH="aarch64" ;; \
        *) echo "Unsupported arch: ${TARGETARCH}" && exit 1 ;; \
    esac && \
    curl -sSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz" \
        -o /tmp/ort.tgz && \
    tar -xzf /tmp/ort.tgz -C /tmp && \
    cp -a /tmp/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}/lib/libonnxruntime.so* /usr/local/lib/ && \
    ldconfig && \
    rm -rf /tmp/ort.tgz /tmp/onnxruntime-* /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/target/release/face-guard-rs /usr/local/bin/face-guard-rs
COPY static ./static
COPY scripts ./scripts
COPY LICENSE NOTICE ./
RUN mkdir -p /app/models /app/data && \
    if [ "${INCLUDE_MODELS}" = "true" ]; then \
        bash /app/scripts/download_models.sh /app/models --with-sface; \
    fi

# Ships CPU libonnxruntime.so (v1.22.0). For CUDA GPU inference, mount a CUDA
# libonnxruntime.so build and override ORT_DYLIB_PATH.
ENV PORT=8080 \
    NUM_WORKERS=2 \
    ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    DET_ONNX=/app/models/face_detection_yunet_2023mar.onnx \
    REC_ONNX=/app/models/auraface_glintr100.onnx \
    GALLERY_BIN=/app/data/watchlist_embeddings_fp16.bin \
    GALLERY_META=/app/data/watchlist_meta.json \
    INDEX_HTML=/app/static/index.html

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/face-guard-rs"]
CMD ["serve"]
