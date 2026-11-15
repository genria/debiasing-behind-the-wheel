# The GPU image every experiment runs in. Build it with `make image`.
#
# The image holds no NVIDIA driver and no CUDA toolkit. The host's driver reaches the container through the
# NVIDIA Container Toolkit's CDI spec (`--device nvidia.com/gpu=all`), and PyTorch's wheels bring their own CUDA
# runtime. Nothing is compiled from source, so neither nvcc nor a compiler is installed.

# uv, copied in as a static binary
FROM ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM docker.io/library/ubuntu:26.04@sha256:6a06111c3b0a8600feadb270aec771dc239bf407b25625f93f44ab00e11f4d3c

# git: make data clones the authors' repository, and each run records the commit it ran from.
# make: every step is a make target.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git make \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

# Python and the locked dependencies live outside /workspace, so mounting the repository does not hide them.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

WORKDIR /workspace
COPY .python-version pyproject.toml uv.lock ./
RUN uv python install \
    && uv sync --frozen --group dev --no-install-project

ENV PATH=/opt/venv/bin:$PATH

CMD ["bash"]
