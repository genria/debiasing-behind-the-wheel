# Debiasing behind the Wheel

A replication baseline of *Bias behind the Wheel: Fairness Testing of Autonomous Driving Systems* (Xinyue Li,
Zhenpeng Chen, Jie M. Zhang, Federica Sarro, Ying Zhang and Xuanzhe Liu, *ACM TOSEM* 34(3), Article 82, 2025,
<https://doi.org/10.1145/3702989>). The paper measures miss-rate gaps across gender, age and skin tone for eight
pre-trained pedestrian detectors on four datasets. This repository reruns that study as a direct pipeline, so a
researcher can change one step and rerun it.

## Setup

Everything runs inside one podman container with the GPU attached: the experiment, the quality checks and every
uv command. Python, the dependencies and the tools are installed in the image, so nothing is installed or cached
on the host. On the host you only build the image and start the container.

### Requirements

- Linux, or Windows with WSL2. Development used WSL2 with an NVIDIA GPU of compute capability 12.0
- [podman](https://podman.io/) (rootless) and make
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

### Build the image and start the container

Choose a directory on the host for the data, outside this repository, and set `HOST_DATA_DIR` to it, for example in
`.envrc`:

```bash
export HOST_DATA_DIR=/path/to/data
```

Then, on the host:

```bash
make image       # build the image "dbtw" from the Dockerfile
make container   # create and start the container "dbtw"
make shell       # open a shell in it
```

`make image` installs Python, the locked dependencies (`uv.lock`) and the development tools into `/opt` in the
image, and keeps no package cache. The `Dockerfile` pins the base image and uv by digest.

`make container` starts a long-running container with the GPU (`--device nvidia.com/gpu=all`) and two mounts:

| Host | Container | Environment variable | Holds |
|---|---|---|---|
| This repository | `/workspace/dbtw` | `PROJECT_DIR` | The project files; the working directory |
| `HOST_DATA_DIR` | `/workspace/data` | `DATA_DIR` | The data files: the downloaded inputs and everything derived from them |

Nothing under `DATA_DIR` enters git. Check the GPU:

```bash
podman exec dbtw python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

It prints `True` and the GPU's compute capability.

After changing `pyproject.toml` or `uv.lock` (with `uv add` or `uv lock` inside the container), rebuild the image,
then remove and recreate the container (`podman rm -f dbtw`, then `make container`).

### Quality checks

Inside the container (`make shell`, or `podman exec dbtw make check` from the host):

```bash
make check   # lint, strict type check, tests
```

`make lint`, `make typecheck` and `make test` run the three parts of `make check`, `make format` applies ruff's
fixes and formatting, `make deps` resyncs the environment with `uv.lock`, and `make clean` removes tool caches.
These targets refuse to run on the host. `make help` lists every target, and runs anywhere.
