#!/usr/bin/env bash
# Prepare a fresh GPU machine (Ubuntu 22.04 or newer) to run this project.
# Usage, from the repo root:  bash scripts/setup_vast.sh
set -euo pipefail

# Use sudo only when not already root (rented machines usually log in as root)
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

# Pyserini's BM25 index needs Java 21
if ! java -version 2>&1 | grep -q 'version "21'; then
    echo "[setup] Installing Java 21"
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq openjdk-21-jdk-headless
fi
export JAVA_HOME="/usr/lib/jvm/java-21-openjdk-$(dpkg --print-architecture)"
export PATH="$JAVA_HOME/bin:$PATH"

# uv installs the pinned Python version and the locked dependencies
if ! command -v uv >/dev/null 2>&1; then
    echo "[setup] Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Remember the Java and uv settings for later shell sessions
if ! grep -q "sciclaim setup" "$HOME/.bashrc" 2>/dev/null; then
    {
        echo "# sciclaim setup"
        echo "export JAVA_HOME=\"$JAVA_HOME\""
        echo "export PATH=\"\$JAVA_HOME/bin:\$HOME/.local/bin:\$PATH\""
    } >> "$HOME/.bashrc"
fi

# With a lockfile, install exactly those versions; without one, create it
if [ -f uv.lock ]; then
    echo "[setup] Installing locked dependencies"
    uv sync --frozen
else
    echo "[setup] No uv.lock yet: resolving dependencies and creating it (commit the result)"
    uv sync
fi

# Download SciFact, verify it, and build the BM25 and dense indexes
uv run sciclaim index

echo "[setup] Done. Try:  uv run sciclaim eval --retriever bm25 --no-rewrite --no-rerank"
