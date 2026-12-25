#!/bin/bash
set -e
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1:-}" in
    --check) exec bash "$SCRIPT_DIR/bind_pika.sh" --check ;;
    --bind) exec bash "$SCRIPT_DIR/bind_pika.sh" ;;
    '') ;;
    *) echo "用法: bash tele_start.sh [--check|--bind]" >&2; exit 2 ;;
esac
if ! bash "$SCRIPT_DIR/bind_pika.sh" --check; then
    bash "$SCRIPT_DIR/bind_pika.sh"
fi
exec bash /home/user/lerobot/umi/pika_ros/scripts/start_sensor_gripper.bash
