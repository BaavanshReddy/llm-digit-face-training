# CPU benchmark image. Build from the repository root:
#   docker build -f benchmark/Dockerfile -t nnbench:cpu .
#   docker run --rm -v "$PWD/benchmark/results:/app/benchmark/results" nnbench:cpu run --profile smoke
ARG BASE_IMAGE=python:3.12-slim
# hadolint ignore=DL3006
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app

# CPU-only PyTorch wheel first so pip never pulls CUDA libraries.
RUN pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
COPY benchmark/requirements.txt benchmark/requirements.txt
RUN pip install -r benchmark/requirements.txt

COPY code/ code/
COPY digitdata/ digitdata/
COPY facedata/ facedata/
COPY benchmark/ benchmark/
RUN pip install --no-deps -e benchmark \
    && useradd --uid 10001 --create-home bench \
    && mkdir -p benchmark/results \
    && chown -R bench /app/benchmark/results
USER 10001

ENTRYPOINT ["nnbench"]
CMD ["run", "--profile", "smoke"]
