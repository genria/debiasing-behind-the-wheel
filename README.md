# Debiasing behind the Wheel

A replication baseline of *Bias behind the Wheel: Fairness Testing of Autonomous Driving Systems* (Xinyue Li,
Zhenpeng Chen, Jie M. Zhang, Federica Sarro, Ying Zhang and Xuanzhe Liu, *ACM TOSEM* 34(3), Article 82, 2025,
<https://doi.org/10.1145/3702989>). The paper measures miss-rate gaps across gender, age and skin tone for eight
pre-trained pedestrian detectors on four datasets. This repository reruns that study as a direct pipeline, so a
researcher can change one step and rerun it.

## Setup

Every experiment runs in a podman container with the GPU attached. The quality checks (`make check`) run on the
host with uv.

### Requirements

- Linux, or Windows with WSL2. Development used WSL2 with an NVIDIA GPU of compute capability 12.0
- [podman](https://podman.io/) (rootless), make, and [uv](https://docs.astral.sh/uv/)
- An NVIDIA driver whose CUDA version is 13.2 or newer. The image uses PyTorch built for CUDA 13.2
- The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/), with a
  current CDI spec. Check it with `nvidia-ctk cdi list`, which lists `nvidia.com/gpu=all`

On WSL2, also:

- `nvidia-smi` works in a WSL shell (the Windows driver provides it)
- systemd is enabled in WSL, so the toolkit's `nvidia-cdi-refresh` service regenerates `/var/run/cdi/nvidia.yaml`
  at boot. The spec names the Windows driver's folder, which changes with every driver update. A copy in
  `/etc/cdi/` goes stale until you regenerate it (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`) or
  remove it

The container gets the GPU through CDI, so the image holds no NVIDIA driver and no CUDA toolkit. PyTorch's wheels
bring their own CUDA runtime.

### Data directories

The pipeline reads its external inputs from two directories outside this repository:

- `DATA_DIR`: the verified inputs and everything derived from them
- `DATA_ARCHIVE_DIR`: a local copy of the authors' Drive files, used when a download fails

Set both on the host, for example in `.envrc`:

```bash
export DATA_DIR=/path/to/data
export DATA_ARCHIVE_DIR=/path/to/data-archive
```

Nothing under either directory enters git.

### Build the image and start the container

```bash
make image       # build the image "dbtw" from the Dockerfile
make container   # create and start the container "dbtw"
make shell       # open a shell in it
```

`make image` installs Python and the locked dependencies (`uv.lock`) into the image, outside `/workspace`.
The `Dockerfile` pins the base image and uv by digest.

`make container` starts a long-running container with:

- the GPU (`--device nvidia.com/gpu=all`)
- this repository at `/workspace`
- `DATA_DIR` at `/data` and `DATA_ARCHIVE_DIR` at `/data-archive`, with the environment variables set to those
  paths

Check the GPU from the host:

```bash
podman exec dbtw python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

It prints `True` and the GPU's compute capability. After changing `pyproject.toml` or `uv.lock`, rebuild the
image, then remove and recreate the container (`podman rm -f dbtw`, then `make container`).

### Quality checks

On the host:

```bash
make deps    # install the dependencies and the development tools (uv sync --group dev)
make check   # lint, strict type check, tests
```

`make lint`, `make typecheck` and `make test` run the three parts of `make check`, `make format` applies ruff's
fixes and formatting, and `make clean` removes tool caches. `make help` lists every target.
