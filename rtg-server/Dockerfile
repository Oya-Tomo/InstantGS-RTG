# Build context: the InstantGS repository root (see compose.yaml).
FROM ubuntu:24.04 AS python
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
WORKDIR /src/rtg-server
COPY rtg-server/pyproject.toml rtg-server/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && uv sync --frozen --no-default-groups

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS instantgs
RUN apt-get update && apt-get install -y --no-install-recommends glslang-tools libglfw3-dev libvulkan-dev
COPY --from=python /usr/local/bin/uv /usr/local/bin/uv
COPY --from=python /opt/python /opt/python
COPY --from=python /opt/venv /opt/venv
COPY rtg-server/pyproject.toml rtg-server/uv.lock /src/rtg-server/
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy \
    CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --project /src/rtg-server --no-default-groups --group build
COPY setup.py /src/
COPY instantgs /src/instantgs
COPY viewer /src/viewer
# The GPU is not visible during a build, so its compute capability has to be named.
ARG TORCH_CUDA_ARCH_LIST=8.9
RUN cd /src && PATH=/opt/venv/bin:$PATH TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST \
    uv pip install --python /opt/venv --no-build-isolation --no-deps --target /opt/instantgs-build .

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 openssl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home rtg && install -d -o rtg -g rtg /data
COPY --from=python /opt/python /opt/python
COPY --from=python /opt/venv /opt/venv
COPY --from=instantgs /opt/instantgs-build/ /opt/venv/lib/python3.11/site-packages/
COPY train.py /opt/instantgs/
COPY arguments /opt/instantgs/arguments
COPY lpipsPyTorch /opt/instantgs/lpipsPyTorch
COPY scene /opt/instantgs/scene
COPY utils /opt/instantgs/utils
ADD --chmod=644 --checksum=sha256:c8211c69345d2e9949dc7a8ac969380497aa0600a5a8ac6a459c8cd02dd9cb8a \
    https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js /app/vendor/
ADD --chmod=644 --checksum=sha256:eb077d2417f61d3e6d9264c317cabc4ea35769ed6b0ab533067292a550784c20 \
    https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.core.js /app/vendor/
ADD --chmod=644 --checksum=sha256:b97879c748170baadeb3fb84cea1ffdf4674e283dc06042f34e2acb95a76042c \
    https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/OrbitControls.js /app/vendor/addons/controls/
ADD --chmod=644 --checksum=sha256:444b409c235ead986893c472e720da1b779a56985c7d10b279c7944b52bd61c5 \
    https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/postprocessing/Pass.js /app/vendor/addons/postprocessing/
ADD --chmod=644 --checksum=sha256:5ae86ab35d4ceb655db486dcc336299775bb314c280d7e5b39f64e4539f8e0e9 \
    https://cdn.jsdelivr.net/npm/@sparkjsdev/spark@2.4.0/dist/spark.module.js /app/vendor/
COPY rtg-server/rtg-server.py rtg-server/index.html /app/
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/opt/instantgs PYTHONUNBUFFERED=1
WORKDIR /app
USER rtg
VOLUME /data
EXPOSE 8443
CMD ["python", "rtg-server.py"]
