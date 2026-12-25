#!/bin/bash
set -euo pipefail
exec /home/user/.local/bin/uv run --no-project --python /home/user/miniconda3/envs/control/bin/python python /home/user/lerobot/umi/dagger/review_corrections.py "$@"
