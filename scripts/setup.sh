#!/usr/bin/env bash
# One-time local setup for the EcoHome Energy Advisor (macOS / Linux).
#
#   ./scripts/setup.sh [--reset-data] [--skip-data] [--run-tests]
#
# Environment overrides: PYTHON (default python3), VENV_DIR (default .venv)
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
RESET_DATA=0
SKIP_DATA=0
RUN_TESTS=0

for arg in "$@"; do
  case "$arg" in
    --reset-data) RESET_DATA=1 ;;
    --skip-data) SKIP_DATA=1 ;;
    --run-tests) RUN_TESTS=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }

if [ ! -d "$VENV_DIR" ]; then
  step "Creating virtual environment in $VENV_DIR"
  "$PYTHON" -m venv "$VENV_DIR"
fi
VENV_PY="$VENV_DIR/bin/python"

step "Installing dependencies"
"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example - edit it and add your API key before running the agent."
fi

step "Downloading local embedding model (first run only)"
"$VENV_PY" -c "from local_embeddings import LocalEmbeddings; print('Embedding size:', len(LocalEmbeddings().embed_query('warm up')))"

if [ "$SKIP_DATA" -eq 0 ]; then
  if [ "$RESET_DATA" -eq 1 ]; then
    step "Creating sample database (reset)"
    "$VENV_PY" scripts/create_database.py --reset
  elif [ ! -f data/energy_data.db ]; then
    step "Creating sample database"
    "$VENV_PY" scripts/create_database.py
  else
    step "data/energy_data.db exists; skipping (use --reset-data to regenerate)"
  fi
  step "Building vector store"
  "$VENV_PY" scripts/build_vectorstore.py
fi

if [ "$RUN_TESTS" -eq 1 ]; then
  step "Running tests"
  "$VENV_PY" -m unittest discover -s tests -v
fi

printf '\nSetup complete. Activate with: source %s/bin/activate\n' "$VENV_DIR"
