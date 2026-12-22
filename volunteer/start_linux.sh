#!/usr/bin/env bash
# Simorgh volunteer app: first run installs everything, later runs start right away.
set -e
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
  echo "Installing, this takes a while the first time..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r volunteer/requirements.txt
fi
exec .venv/bin/python volunteer/volunteer.py "$@"
