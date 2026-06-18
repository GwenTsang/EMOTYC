#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

PYTHON_BIN="${PYTHON:-python3}"
REQUIREMENTS_FILE="${EMOTYC_REQUIREMENTS:-$ROOT_DIR/requirements.txt}"
MODEL_DIR="${EMOTYC_MODEL_DIR:-$ROOT_DIR/model_onnx}"

DOWNLOAD_ONNX_REPO="${DOWNLOAD_ONNX_REPO:-1}"
HF_ONNX_REPO="${HF_ONNX_REPO:-GwendalTsang/EMOTYC_2}"
HF_ONNX_REVISION="${HF_ONNX_REVISION:-main}"
HF_ONNX_LOCAL_DIR="${HF_ONNX_LOCAL_DIR:-$MODEL_DIR/EMOTYC_ONNX_repo}"

export DOWNLOAD_ONNX_REPO
export HF_ONNX_REPO
export HF_ONNX_REVISION
export HF_ONNX_LOCAL_DIR
export MODEL_DIR

usage() {
    cat <<EOF
Usage: bash setup_onnx_repo.sh

Installs Python dependencies from requirements.txt, then downloads the filtered
Hugging Face ONNX repository containing the two EMOTYC ONNX models.

Environment overrides:
  PYTHON                 Python executable used for pip, default: python3
  EMOTYC_REQUIREMENTS    Requirements file, default: ./requirements.txt
  EMOTYC_MODEL_DIR       Base model directory, default: ./model_onnx
  DOWNLOAD_ONNX_REPO     Download repo when set to 1, default: 1
  HF_ONNX_REPO           Hugging Face repo id, default: GwendalTsang/EMOTYC_2
  HF_ONNX_REVISION       Hugging Face repo revision, default: main
  HF_ONNX_LOCAL_DIR      Destination directory, default: ./model_onnx/EMOTYC_ONNX_repo
  HF_TOKEN               Optional Hugging Face token for private/gated repos
EOF
}

log() {
    printf '\n==> %s\n' "$*"
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

if [[ "${1-}" == "-h" || "${1-}" == "--help" ]]; then
    usage
    exit 0
fi

[[ -f "$REQUIREMENTS_FILE" ]] || die "Requirements file not found: $REQUIREMENTS_FILE"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python executable not found: $PYTHON_BIN"

log "Upgrading pip"
"$PYTHON_BIN" -m pip install --upgrade pip

log "Installing Python dependencies from $REQUIREMENTS_FILE"
"$PYTHON_BIN" -m pip install -r "$REQUIREMENTS_FILE"

mkdir -p "$MODEL_DIR"

if [[ "$DOWNLOAD_ONNX_REPO" != "1" ]]; then
    log "Skipping Hugging Face ONNX repository download (DOWNLOAD_ONNX_REPO=$DOWNLOAD_ONNX_REPO)"
    exit 0
fi

log "Downloading Hugging Face ONNX repository"
"$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit(
        "huggingface_hub is required. Install requirements.txt or add "
        "huggingface_hub to the environment."
    ) from exc

model_dir = Path(os.environ["MODEL_DIR"]).expanduser()
downloads = []

if os.environ.get("DOWNLOAD_ONNX_REPO", "1") == "1":
    downloads.append(
        {
            "repo_id": os.environ.get("HF_ONNX_REPO", "GwendalTsang/EMOTYC_2"),
            "revision": os.environ.get("HF_ONNX_REVISION", "main"),
            "local_dir": os.environ.get(
                "HF_ONNX_LOCAL_DIR",
                str(model_dir / "EMOTYC_ONNX_repo"),
            ),
            "allow_patterns": [
                "README.md",
                "config.json",
                "tokenizer.json",
                "EMOTYC_1/model.onnx",
                "EMOTYC_2/model.onnx",
            ],
        }
    )

for download in downloads:
    local_dir = Path(download["local_dir"]).expanduser()
    local_dir.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(
        repo_id=download["repo_id"],
        revision=download["revision"],
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        allow_patterns=download["allow_patterns"],
        token=os.environ.get("HF_TOKEN"),
    )

    print(f"Downloaded {download['repo_id']}@{download['revision']} to {path}")
PY