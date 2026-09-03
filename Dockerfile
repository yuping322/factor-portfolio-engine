# Stateless Worker image (implementation-plan.md W-O-5): one container runs
# exactly one `fpe optimize` invocation against a RunSpec, then exits. No
# in-image state is expected to persist between runs — Run Bundles are
# published to the mounted/mapped publish_root (or, in production, an
# object-store-backed RunSpec.publish_root), not kept in the container.
#
# Build:  docker build -t fpe-worker .
# Run:    docker run --rm -v "$PWD/examples:/work/examples:ro" \
#           -v "$PWD/runs:/work/runs" fpe-worker \
#           optimize --run-spec /work/examples/demo/run_spec.yaml
FROM python:3.11-slim AS base

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev

WORKDIR /work
ENV PATH="/app/.venv/bin:${PATH}"

# BLAS/OpenMP thread count must be pinned for solver determinism
# (implementation-plan.md W-X-6): floating-point reduction order can change
# with thread count, which would change decision_sha256 across machines.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

ENTRYPOINT ["fpe"]
CMD ["--help"]
