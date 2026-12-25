#!/bin/bash
# Offline export in the existing teleop HDF5 format; --lerobot optionally converts directly.
set -euo pipefail
process_root=/home/user/lerobot/umi/dagger
process_id=$(date +%Y%m%d-%H%M%S)-$$
process_script=export_teleop.py
process_python=/home/user/miniconda3/envs/control/bin/python
process_args=()
for argument in "$@"; do
    if [[ "$argument" == --lerobot ]]; then
        process_script=export_corrections.py
        process_python=/home/user/miniconda3/envs/lerobot/bin/python
    else
        process_args+=("$argument")
    fi
done
case " ${process_args[*]} " in
    *' --help '*|*' -h '*) exec "$process_python" "$process_root/$process_script" --help ;;
esac
process_output=/home/user/umidata/dagger_teleop_$process_id
if [[ "$process_script" == export_corrections.py ]]; then
    process_output=/home/user/umidata/dagger_snacks_corrections_$process_id
fi
process_report=/home/user/pika_data/dagger/processing/check_$process_id.json
process_log=/home/user/pika_data/dagger/processing/process_$process_id.log
mkdir -p /home/user/pika_data/dagger/processing
exec > >(tee "$process_log") 2>&1
echo "处理日志：$process_log"
echo '检查逐段审核接受的人工纠正片段；成功或失败条目均可，保留原始记录。'
echo '默认生成与普通遥操一致的HDF5：14维末端、弧度关节、真机夹爪角、两路内嵌视频。'
echo '这一步不合并原训练集、不转换 15/30 Hz、不启动训练。'
if [[ "$process_script" == export_corrections.py ]]; then
    process_args+=(--repo-id "local/dagger_snacks_corrections_$process_id")
fi
exec "$process_python" -u "$process_root/$process_script" \
    --output "$process_output" --report "$process_report" "${process_args[@]}"
