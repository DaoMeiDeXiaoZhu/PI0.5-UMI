#!/bin/bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo '用法：bash ~/dagger_plot.sh <episode目录> [其他episode目录...]'
    exit 2
fi
exec /home/user/miniconda3/envs/control/bin/python \
    /home/user/lerobot/umi/dagger/visualize_episode.py "$@" --show
