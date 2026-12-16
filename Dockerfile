# syntax=docker/dockerfile:1
#
# Two images from one build:
#
#   docker build --target slim -t tingly-infer:slim .   # binary only
#   docker build --target cpu  -t tingly-infer:cpu  .   # binary + llama.cpp CPU + SmolLM2 135M
#
# The cpu image is ready at http://127.0.0.1:18191/v1 as soon as it starts; the
# first request loads the baked-in model. Both images run as uid 65532, keep
# models and libraries under /data, and work with a read-only root filesystem
# (`--read-only --tmpfs /tmp`).
ARG GO_VERSION=1.27

# ---------------------------------------------------------------- builder
FROM golang:${GO_VERSION}-bookworm AS build
ARG TARGETOS=linux
ARG TARGETARCH=amd64
ARG VERSION=dev
ARG COMMIT=unknown
ARG BUILD_DATE=unknown
WORKDIR /src
ENV CGO_ENABLED=0 GOWORK=off GOTOOLCHAIN=local
COPY go.mod go.sum ./
RUN go mod download
COPY . .
# Fail the image build when the committed licence file no longer matches the
# module graph; the binary and the copied files must describe the same build.
RUN go run ./script/licenses -check
RUN GOOS="$TARGETOS" GOARCH="$TARGETARCH" go build -trimpath -buildvcs=false \
    -ldflags="-s -w -X main.deviceProfile=cpu -X main.version=${VERSION} -X main.commit=${COMMIT} -X main.date=${BUILD_DATE}" \
    -o /out/tingly-infer ./cmd/tingly-infer

# Assets are a separate stage so the slim image does not download a runtime
# or model it never ships.
FROM build AS assets
# A llama.cpp-backed entry from the embedded catalog (override with --build-arg
# DEMO_MODEL=...). One `setup` call installs the pinned llama.cpp runtime under
# /data/lib/<version>/<target>, pulls the catalog weights into
# /data/models/<name>/ and writes /data/service.yaml pointing at both. The
# image therefore has a single source of truth for the model pins instead of a
# second hand-written pull config that must be kept in sync.
# The runtime download cache is only useful for a reinstall, so drop it.
ARG DEMO_MODEL=smollm2-135m
RUN /out/tingly-infer setup --yes --model "${DEMO_MODEL}" --dir /data \
    && if grep -q 'library: "none"' /data/service.yaml; then \
         echo "DEMO_MODEL=${DEMO_MODEL} has no llama.cpp runtime; the cpu image cannot serve it" >&2; \
         exit 1; \
       fi \
    && rm -rf /data/lib/*/.archives

# ---------------------------------------------------------------- runtime
FROM debian:bookworm-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 65532 infer \
    && useradd --uid 65532 --gid 65532 --home-dir /home/infer --create-home --shell /usr/sbin/nologin infer
COPY --from=build /out/tingly-infer /usr/local/bin/tingly-infer
# The release archives and both images ship the component notice and the list
# of upstream licence links. The optional cpu image also redistributes
# llama.cpp and the demo weights, which the notice states explicitly.
COPY --from=build /src/THIRD_PARTY_NOTICES.md /src/THIRD_PARTY_LICENSES.txt /usr/share/doc/tingly-infer/
ENV HOME=/home/infer \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HEALTHCHECK_PORT=18191
WORKDIR /data
EXPOSE 18191
# /readyz is an operator endpoint: when TINGLY_INFER_API_KEY is set, the
# healthcheck sends it as a bearer token. A custom -port also needs
# HEALTHCHECK_PORT set to the same value.
HEALTHCHECK --interval=10s --timeout=3s --start-period=90s --retries=6 \
    CMD curl -fsS -H "Authorization: Bearer ${TINGLY_INFER_API_KEY:-}" "http://127.0.0.1:${HEALTHCHECK_PORT:-18191}/readyz" || exit 1
USER 65532:65532
ENTRYPOINT ["tingly-infer"]

# ------------------------------------------------------------------- slim
# Binary only. Mount a model at /data/models/model.gguf and a llama.cpp
# runtime at /data/lib, or override the command with your own flags/config.
FROM runtime AS slim
VOLUME ["/data/models", "/data/lib"]
CMD ["-model", "/data/models/model.gguf", "-lib", "/data/lib", "-host", "0.0.0.0", "-port", "18191"]

# -------------------------------------------------------------------- cpu
# Binary, llama.cpp CPU runtime and the SmolLM2 135M Q8_0 demo model, all
# installed by `setup` in the assets stage together with /data/service.yaml.
FROM runtime AS cpu
COPY --from=assets /data/ /data/
VOLUME ["/data/models", "/data/lib"]
CMD ["-config", "/data/service.yaml", "-host", "0.0.0.0"]
