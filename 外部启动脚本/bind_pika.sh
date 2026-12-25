#!/bin/bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Legacy rules here use names such as gripper_serial.rules and serial.rules,
# so a numeric 99- prefix actually runs BEFORE them.
RULE_NAME=zz-pika-sensor-gripper.rules

check_binding() {
    local alias expected resolved actual failed=0
    while read -r alias expected; do
        if [[ ! -c /dev/$alias ]]; then
            echo "未绑定或设备未开放: /dev/$alias" >&2
            failed=1
            continue
        fi
        resolved=$(readlink -f -- "/dev/$alias")
        case "$alias" in
            tty*) actual=$(readlink -f -- "/sys/class/tty/${resolved##*/}/device") ;;
            video*) actual=$(readlink -f -- "/sys/class/video4linux/${resolved##*/}/device") ;;
        esac
        if [[ "$actual/" != *"/$expected/"* ]]; then
            echo "绑定错误: /dev/$alias -> $resolved ($actual)，期望 $expected" >&2
            failed=1
        else
            echo "绑定正常: /dev/$alias -> $resolved ($expected)"
        fi
    done <<'DEVICES'
ttyUSB50 1-8.4:1.0
ttyUSB60 1-5.4:1.0
video50 1-8.1:1.0
video60 1-5.1:1.0
DEVICES
    return "$failed"
}

case "${1:-}" in
    --check) check_binding; exit $? ;;
    '') ;;
    *) echo "用法: bash bind_pika.sh [--check]" >&2; exit 2 ;;
esac

# Validate the expected physical devices before changing system rules.
for spec in '1-8.4:1.0 1a86 7522' '1-5.4:1.0 1a86 7522' \
            '1-8.1:1.0 1bcf 2cd1' '1-5.1:1.0 1bcf 2cd1'; do
    read -r interface vendor product <<< "$spec"
    device_dir="/sys/bus/usb/devices/${interface%:*}"
    if [[ ! -r "$device_dir/idVendor" || ! -r "$device_dir/idProduct" ]] || \
       [[ "$(< "$device_dir/idVendor")" != "$vendor" || "$(< "$device_dir/idProduct")" != "$product" ]]; then
        echo "未找到预期设备 $interface，请恢复当前绑定的 USB 插口后重试。" >&2
        exit 1
    fi
done
if [[ ! -d /dev/bus/usb ]]; then
    echo "当前环境未开放真机 USB。请在电脑桌面的终端运行 bash ~/tele_start.sh。" >&2
    exit 1
fi

echo "将按 USB 插口绑定：采集器 1-8，夹爪 1-5。"
sudo -v
if sudo test -e "/etc/udev/rules.d/$RULE_NAME"; then
    backup_dir=$(mktemp -d "$SCRIPT_DIR/pika-binding-backup.XXXXXX")
    sudo cp -p -- "/etc/udev/rules.d/$RULE_NAME" "$backup_dir/$RULE_NAME"
    echo "原规则已备份: $backup_dir/$RULE_NAME"
fi
sudo install -m 0644 -- "$SCRIPT_DIR/pika_sensor_gripper.rules" "/etc/udev/rules.d/$RULE_NAME"
sudo udevadm control --reload-rules
# Verify the actual udev parser and final aliases before triggering events.
for device in /sys/class/tty/ttyUSB*; do
    [[ -e "$device" ]] || continue
    actual=$(readlink -f -- "$device/device")
    case "$actual/" in
        */1-8.4:1.0/*) wanted=ttyUSB50; unwanted=ttyUSB60 ;;
        */1-5.4:1.0/*) wanted=ttyUSB60; unwanted=ttyUSB50 ;;
        *) continue ;;
    esac
    if ! test_output=$(sudo udevadm test --action=add "$device" 2>&1); then
        printf '%s\n' "$test_output" >&2
        exit 1
    fi
    if printf '%s\n' "$test_output" | grep -E "$RULE_NAME:[0-9]+ .*([Ii]nvalid|[Ee]rror)"; then
        echo "udev 未接受绑定规则，已停止启动。" >&2
        exit 1
    fi
    links=$(printf '%s\n' "$test_output" | sed -n 's/^DEVLINKS=//p')
    if [[ " $links " != *" /dev/$wanted "* || " $links " == *" /dev/$unwanted "* ]]; then
        printf '规则校验失败: %s，DEVLINKS=%s\n' "$device" "$links" >&2
        exit 1
    fi
    echo "udev 规则校验通过: ${device##*/} -> $wanted"
done
# Only retrigger the four PIKA interfaces, not unrelated USB devices.
for device in /sys/class/tty/ttyUSB* /sys/class/video4linux/video*; do
    [[ -e "$device" ]] || continue
    actual=$(readlink -f -- "$device/device")
    case "$actual/" in
        */1-8.4:1.0/*|*/1-5.4:1.0/*|*/1-8.1:1.0/*|*/1-5.1:1.0/*)
            sudo udevadm trigger --action=add "$device"
            ;;
    esac
done
sudo udevadm settle --timeout=10
check_binding
echo "绑定完成。保持 USB 插口不变，之后可直接 bash ~/tele_start.sh。"
