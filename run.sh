#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
venv="$here/.venv"
uv_cache="${UV_CACHE_DIR:-$here/.uv-cache}"

if [[ ! -x "$venv/bin/python" ]]; then
  UV_CACHE_DIR="$uv_cache" uv venv --system-site-packages --python 3.12 "$venv"
fi

UV_CACHE_DIR="$uv_cache" uv pip install --python "$venv/bin/python" -r "$here/requirements.txt"
if [[ -n "${XGRAMMAR_WHEEL:-}" ]]; then
  UV_CACHE_DIR="$uv_cache" uv pip install --python "$venv/bin/python" --force-reinstall "$XGRAMMAR_WHEEL"
elif ! (cd /tmp && "$venv/bin/python" -c 'import xgrammar') >/dev/null 2>&1; then
  UV_CACHE_DIR="$uv_cache" uv pip install --python "$venv/bin/python" xgrammar
fi

exec "$venv/bin/python" "$here/benchmark.py" "$@"
