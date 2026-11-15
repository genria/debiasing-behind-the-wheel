# The GPU image every experiment runs in. Build it with `make image`.
#
# The image holds no NVIDIA driver and no CUDA toolkit. The host's driver reaches the container through the
# NVIDIA Container Toolkit's CDI spec (`--device nvidia.com/gpu=all`), and PyTorch's wheels bring their own CUDA
# runtime. Nothing is compiled from source, so neither nvcc nor a compiler is installed.

# uv, copied in as a static binary
FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM docker.io/library/ubuntu:26.04@sha256:6a06111c3b0a8600feadb270aec771dc239bf407b25625f93f44ab00e11f4d3c

# git: make lint searches the tracked files.
# make: every step is a make target.
# libatomic1: the Node.js that pyright downloads needs it.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git make libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

# Python and the locked dependencies (the app's, the development tools' and the conversion scripts') live in /opt,
# outside the mounted directories, and uv keeps no cache: nothing is installed or cached on the host.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    PYRIGHT_PYTHON_CACHE_DIR=/opt/pyright

# The project and the data, as make container mounts them
ENV PROJECT_DIR=/workspace/dbtw \
    DATA_DIR=/workspace/data

WORKDIR /opt/build
COPY .python-version pyproject.toml uv.lock ./
RUN uv python install \
    && uv sync --frozen --group dev --group scripts --no-install-project

ENV PATH=/opt/venv/bin:$PATH

# pyright downloads Node.js on its first run; do that now, into the image
RUN pyright --version

WORKDIR /workspace/dbtw

CMD ["bash"]
