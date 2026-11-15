.DEFAULT_GOAL := help

.PHONY: help deps lint typecheck test check format clean image container shell

# Install the app with dev and script dependencies
deps:
	uv sync --group dev

# Lint: ruff rules, formatting and trailing whitespace (changes nothing)
lint:
	uv run ruff check .
	uv run ruff format --check .
	@! git grep -nIE '[[:space:]]+$$' -- . ':(exclude)uv.lock' || { echo "trailing whitespace (above)"; exit 1; }

# Type-check with pyright (strict)
typecheck:
	uv run pyright

# Run the test suite
test:
	uv run pytest

# Run lint, typecheck and test (run before committing)
check: lint typecheck test

# Fix lint and formatting issues in place
format:
	uv run ruff check --fix .
	uv run ruff format .

IMAGE ?= dbtw
CONTAINER ?= dbtw

# Build the GPU image from the Dockerfile
image:
	podman build -t $(IMAGE) -f Dockerfile .

# Create and start the work container: the repository at /workspace, DATA_DIR and DATA_ARCHIVE_DIR mounted
container:
	@test -n "$(DATA_DIR)" || { echo "DATA_DIR is not set" >&2; exit 1; }
	@test -n "$(DATA_ARCHIVE_DIR)" || { echo "DATA_ARCHIVE_DIR is not set" >&2; exit 1; }
	mkdir -p "$(DATA_DIR)" "$(DATA_ARCHIVE_DIR)"
	podman run -d --name $(CONTAINER) --hostname $(CONTAINER) \
		--device nvidia.com/gpu=all --shm-size=8g \
		-v "$(CURDIR):/workspace" \
		-v "$(DATA_DIR):/data" -e DATA_DIR=/data \
		-v "$(DATA_ARCHIVE_DIR):/data-archive" -e DATA_ARCHIVE_DIR=/data-archive \
		$(IMAGE) sleep infinity

# Open a shell in the work container
shell:
	podman exec -it $(CONTAINER) bash

# Remove tool caches
clean:
	rm -rf .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -name __pycache__ -type d -exec rm -rf {} +

# Show this help
help:
	@awk '/^# /{desc=substr($$0,3)} /^[a-zA-Z_-]+:/{if(desc){sub(/:.*$$/,"",$$1); printf "  %-12s %s\n",$$1,desc; desc=""}}' $(MAKEFILE_LIST)
