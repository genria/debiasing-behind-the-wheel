.DEFAULT_GOAL := help

.PHONY: help in-container deps lint typecheck test check format clean image container shell data convert detect evaluate parity yolox-report report

## Stop unless running inside the work container, so nothing is installed or cached on the host
in-container:
	@test -f /run/.containerenv || { echo "Run this inside the work container: make shell" >&2; exit 1; }

# Resync the environment with uv.lock: the app, the development tools and the conversion scripts' dependencies
deps: in-container
	uv sync --locked --group dev --group scripts

# Lint: ruff rules, formatting and trailing whitespace (changes nothing)
lint: in-container
	uv run ruff check .
	uv run ruff format --check .
	@! git grep --untracked -nIE '[[:space:]]+$$' -- . ':(exclude)uv.lock' || { echo "trailing whitespace (above)"; exit 1; }

# Type-check with pyright (strict)
typecheck: in-container
	uv run pyright

# Run the test suite
test: in-container
	uv run pytest

# Run lint, typecheck and test (run before committing)
check: lint typecheck test

# Fix lint and formatting issues in place
format: in-container
	uv run ruff check --fix .
	uv run ruff format .

# Fetch the external inputs into DATA_DIR and verify every row of data_manifest.csv
data: in-container
	uv run python -m dbtw.data.fetch

# Convert each detector's original checkpoint to a state dict in DATA_DIR/converted/
convert: in-container
	@for script in scripts/convert_*.py; do uv run python $$script || exit 1; done

# Run the ported detectors on the test images and write their detections to DATA_DIR/detections/
detect: in-container
	uv run python -m dbtw.detection

# Score our detections with the paper's protocol; write the metric tables to results/tables/
evaluate: in-container
	uv run python -m dbtw.evaluate

## The paper's parity layers 1-3 still run with: uv run pytest -m parity. ARGS passes options to the module.
# Compare authors' YOLOX-X with YOLOX-S baseline and fine-tuned: fairness tables in results/yolox_comparison/
parity: in-container
	uv run python -u -m dbtw.yolox_comparison $(ARGS)

# Write the YOLOX comparison report (tables and figures) from make parity's tables into results/yolox_comparison/report/
yolox-report: in-container
	uv run python -m dbtw.yolox_report $(ARGS)

# Draw the figures from the committed tables into results/figures/
report: in-container
	uv run python -m dbtw.report

IMAGE ?= dbtw
CONTAINER ?= dbtw

# Build the GPU image from the Dockerfile
image:
	podman build -t $(IMAGE) -f Dockerfile .

# Create and start the work container: the repository and HOST_DATA_DIR mounted, the image ID in DBTW_IMAGE_ID
container:
	@test -n "$(HOST_DATA_DIR)" || { echo "HOST_DATA_DIR is not set" >&2; exit 1; }
	mkdir -p "$(HOST_DATA_DIR)"
	image_id=$$(podman image inspect --format '{{.Id}}' $(IMAGE)) && \
	podman run -d --name $(CONTAINER) --hostname $(CONTAINER) \
		--device nvidia.com/gpu=all --shm-size=8g \
		-e DBTW_IMAGE_ID="$$image_id" \
		-v "$(CURDIR):/workspace/dbtw" \
		-v "$(HOST_DATA_DIR):/workspace/data" \
		$(IMAGE) sleep infinity

# Open a shell in the work container
shell:
	podman exec -it $(CONTAINER) bash

# Remove tool caches
clean: in-container
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +

# Show this help
help:
	@awk '/^# /{desc=substr($$0,3)} /^[a-zA-Z_-]+:/{if(desc){sub(/:.*$$/,"",$$1); printf "  %-12s %s\n",$$1,desc; desc=""}}' $(MAKEFILE_LIST)
