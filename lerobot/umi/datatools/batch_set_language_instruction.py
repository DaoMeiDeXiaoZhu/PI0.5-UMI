import glob
import os

import h5py


def set_language_instruction(root_dir, new_instruction, key="language_instruction", dry_run=False):
    """
    批量将 root_dir 下所有 episode*/data.hdf5 文件中的 language_instruction 字段替换为 new_instruction

    input:
    root_dir: 包含 episode* 子文件夹的根目录
    new_instruction: 新的指令文本
    key: 要替换的字段名，默认 language_instruction
    dry_run: 若为 True，只打印将要修改的文件，不实际写入
    """
    hdf5_paths = sorted(glob.glob(os.path.join(root_dir, "episode*", "data.hdf5")))
    if not hdf5_paths:
        print(f"未在 {root_dir} 下找到任何 episode*/data.hdf5 文件")
        return

    print(f"共找到 {len(hdf5_paths)} 个 data.hdf5 文件")

    updated, skipped, failed = 0, 0, 0
    for path in hdf5_paths:
        try:
            with h5py.File(path, "r+") as f:
                if key not in f:
                    print(f"[跳过] {path} 中不存在字段 '{key}'")
                    skipped += 1
                    continue

                old_value = f[key][()]
                if isinstance(old_value, bytes):
                    old_value = old_value.decode("utf-8")

                if dry_run:
                    print(f"[预览] {path}: '{old_value}' -> '{new_instruction}'")
                    continue

                f[key][()] = new_instruction
                print(f"[完成] {path}: '{old_value}' -> '{new_instruction}'")
                updated += 1
        except Exception as e:
            print(f"[失败] {path}: {e}")
            failed += 1

    if not dry_run:
        print(f"\n处理完毕: 成功 {updated}, 跳过 {skipped}, 失败 {failed}")


if __name__ == "__main__":
    root_dir = "/home/user/umidata/3Dmousedata_pickup_basket_0709"
    new_instruction = "Place the basket on the table onto the shelf at the corner of the table"
    key = "language_instruction"
    dry_run = False

    set_language_instruction(root_dir, new_instruction, key=key, dry_run=dry_run)
