#!/bin/zsh
set -e
PROJECT_DIR="${0:A:h}"
cd "$PROJECT_DIR"
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python apply_compatibility_patch.py
SINATOOLS_DATA_DIR="$PROJECT_DIR/models" ./.venv/bin/python download_models.py
echo "Setup complete. Run: ./.venv/bin/python run_all_modules.py"

