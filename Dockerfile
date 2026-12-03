# The same environment as scripts/setup_vast.sh, as a container
FROM python:3.12-slim

# Pyserini needs Java 21; copy it from the official image instead of relying on the OS packages
COPY --from=eclipse-temurin:21-jdk /opt/java/openjdk /opt/java/openjdk
ENV JAVA_HOME=/opt/java/openjdk
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# uv installs the exact dependency versions recorded in uv.lock
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
COPY sciclaim ./sciclaim
RUN uv sync --frozen

# Data, indexes and model downloads live outside the image so they survive rebuilds
ENV SCICLAIM_DATA_DIR=/data
ENV HF_HOME=/data/hf_cache
VOLUME /data

# Port used by `sciclaim demo`
EXPOSE 7860

ENTRYPOINT ["uv", "run", "sciclaim"]
CMD ["--help"]
