import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import shutil
import os

def compare_trajectories(pos_raw, pos_fixed, title_suffix=""):
    '''
    该函数用于绘制末端位置修复前后轨迹的3d图
    input:
    pos_raw: 原始末端位置数据
    pos_fixed: 修复后末端位置数据
    title_suffix: 图片标题
    '''
    fig = plt.figure(figsize=(16, 8))
    
    all_pos = np.vstack([pos_raw, pos_fixed])
    max_range = np.array([all_pos[:,0].max()-all_pos[:,0].min(), 
                          all_pos[:,1].max()-all_pos[:,1].min(), 
                          all_pos[:,2].max()-all_pos[:,2].min()]).max() / 2.0
    mid_x = (all_pos[:,0].max()+all_pos[:,0].min()) * 0.5
    mid_y = (all_pos[:,1].max()+all_pos[:,1].min()) * 0.5
    mid_z = (all_pos[:,2].max()+all_pos[:,2].min()) * 0.5

    def plot_subplot(ax, pos, title, line_color):
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=line_color, alpha=0.7, label='Trajectory')
        ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], color='green', s=100, label='Start')
        ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], color='red', s=100, label='End')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(title)
    
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        ax.legend()

    ax1 = fig.add_subplot(121, projection='3d')
    plot_subplot(ax1, pos_raw, f"Original Trajectory {title_suffix}", 'black')

    ax2 = fig.add_subplot(122, projection='3d')
    plot_subplot(ax2, pos_fixed, f"Repaired Trajectory {title_suffix}", 'blue')

    plt.tight_layout()
    plt.show()

def repair_pose_data(data, pos_threshold=0.05, rot_threshold=0.2, smooth=False):
    '''
    该函数用于插值修复出现跳变的数据
    '''
    repaired_data = data.copy()
    n_frames = len(data)
    
    pos = repaired_data[:, :3]
    rot_part = repaired_data[:, 3:6]

    num_pos_fixed = 0
    for i in range(1, n_frames - 1):
        dist_prev = np.linalg.norm(pos[i] - pos[i-1])
        if dist_prev > pos_threshold:
            dist_back = np.linalg.norm(pos[i+1] - pos[i-1])
            if dist_back < pos_threshold:
                pos[i] = (pos[i-1] + pos[i+1]) / 2.0
                num_pos_fixed += 1

    num_rot_fixed = 0
    is_euler = (rot_part.shape[1] == 3)
    if is_euler:
        r_obj = R.from_euler('xyz', rot_part)
        quats = r_obj.as_quat()
    else:
        quats = rot_part.copy()

    for i in range(1, len(quats)):
        if np.dot(quats[i], quats[i-1]) < 0:
            quats[i] = -quats[i]

    for i in range(1, n_frames - 1):
        dot = np.abs(np.clip(np.dot(quats[i], quats[i-1]), -1.0, 1.0))
        angle_prev = 2 * np.arccos(dot)
        
        if angle_prev > rot_threshold:
            dot_back = np.abs(np.clip(np.dot(quats[i+1], quats[i-1]), -1.0, 1.0))
            angle_back = 2 * np.arccos(dot_back)
            
            if angle_back < rot_threshold:
                quats[i] = (quats[i-1] + quats[i+1]) / 2.0
                quats[i] /= np.linalg.norm(quats[i])
                num_rot_fixed += 1

    if is_euler:
        fixed_rot = R.from_quat(quats).as_euler('xyz')
        fixed_rot = np.unwrap(fixed_rot, axis=0)
        repaired_data[:, 3:6] = fixed_rot
    else:
        repaired_data[:, 3:] = quats

    if smooth:
        window_size = 7
        poly_order = 2
        for i in range(repaired_data.shape[1]):
            repaired_data[:, i] = savgol_filter(repaired_data[:, i], window_size, poly_order)
            
    return repaired_data, num_pos_fixed + num_rot_fixed

def calculate_deltas(data):
    pos = data[:, :3]
    rot = data[:, 3:6]
    
    pos_diffs = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    
    rot_diffs = []
    if rot.shape[1] == 3:
        r = R.from_euler('xyz', rot)
        quats = r.as_quat()
    else:
        quats = rot

    for i in range(len(quats) - 1):
        dot = np.abs(np.clip(np.dot(quats[i], quats[i+1]), -1.0, 1.0))
        angle = 2 * np.arccos(dot)
        rot_diffs.append(angle)
        
    return pos_diffs, np.array(rot_diffs)

def process_and_compare_hdf5(input_path, output_path, pose_key, pos_threshold=0.05, rot_threshold=0.2,
                            smooth = False, is_draw=False):
    try:
        with h5py.File(input_path, 'r') as f_in:
            if pose_key not in f_in:
                print(f"错误: 找不到 {pose_key}")
                return
            raw_data = f_in[pose_key][()]
            fixed_data , num_fix = repair_pose_data(raw_data, pos_threshold, rot_threshold, smooth=smooth)

            raw_pos_diffs, raw_rot_diffs = calculate_deltas(raw_data)
            fix_pos_diffs, fix_rot_diffs = calculate_deltas(fixed_data)
            
            if num_fix and is_draw:
                pos_raw = raw_data[:, :3]
                pos_fixed = fixed_data[:, :3]
                compare_trajectories(pos_raw, pos_fixed, title_suffix=f"({pose_key})")
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
                
                ax1.plot(raw_pos_diffs, color='red', linestyle='--', alpha=0.6, label='Original (with jumps)')
                ax1.plot(fix_pos_diffs, color='green', linewidth=1.5, label='Repaired (smoothed)')
                ax1.axhline(y=pos_threshold, color='black', linestyle=':', label='Threshold')
                ax1.set_title(f"Position Delta Comparison: {pose_key}", fontsize=14)
                ax1.set_ylabel("Distance (meters)")
                ax1.set_xlabel("Frame Index")
                ax1.grid(True, alpha=0.3)
                ax1.legend()

                ax2.plot(raw_rot_diffs, color='orange', linestyle='--', alpha=0.6, label='Original (with jumps)')
                ax2.plot(fix_rot_diffs, color='blue', linewidth=1.5, label='Repaired (smoothed)')
                ax2.axhline(y=rot_threshold, color='black', linestyle=':', label='Threshold')
                ax2.set_title(f"Rotation Delta Comparison: {pose_key}", fontsize=14)
                ax2.set_ylabel("Angle (radians)")
                ax2.set_xlabel("Frame Index")
                ax2.grid(True, alpha=0.3)
                ax2.legend()

                plt.tight_layout()
                plt.show()

                print(f"--- 修复效果统计 ---")
                print(f"原始位置最大跳变: {np.max(raw_pos_diffs):.4f} m -> 修复后: {np.max(fix_pos_diffs):.4f} m")
                print(f"原始旋转最大跳变: {np.max(raw_rot_diffs):.4f} rad -> 修复后: {np.max(fix_rot_diffs):.4f} rad")

            subfolder_order = len(list(output_path.iterdir()))
            subfolder_name = f"episode{subfolder_order}"
            target_subfolder = output_path / subfolder_name
            target_subfolder.mkdir(parents=True, exist_ok=True)
            rename_map = {
                "cameraColor/pikaFisheyeCamera_l": "cameraColor/pikaDepthCamera",
                "cameraColor/pikaDepthCamera_l": "cameraColor/pikaFisheyeCamera",
                "cameraColor/435CenterCamera": "cameraColor/pikaCenterCamera"
            }
            def visitor(name, obj):
                # name 是当前对象的完整路径，例如 "cameraColor/pikaFisheyeCamera_l"
            
                # 确定输出路径：如果在映射表里就改名，否则保持原样
                out_name = rename_map.get(name, name)

                if isinstance(obj, h5py.Group):
                    # 如果是组，在输出文件中创建对应的组
                    if out_name not in f_out:
                        f_out.create_group(out_name)
                
                elif isinstance(obj, h5py.Dataset):
                    # 如果是数据集
                    if name == pose_key:
                        # 如果是需要修复的 pose 数据
                        f_out.create_dataset(out_name, data=fixed_data, compression=obj.compression)
                    else:
                        # 普通数据集：如果名字没变且父组已存在，可以直接 copy
                        # 或者为了安全，直接重新创建/拷贝
                        if out_name not in f_out:
                            f_in.copy(name, f_out, name=out_name)
                    
                    # 复制该数据集的所有属性
                    for attr_name, attr_value in obj.attrs.items():
                        f_out[out_name].attrs[attr_name] = attr_value
            with h5py.File(target_subfolder/ "data.hdf5", 'w') as f_out:
                for attr_name, attr_value in f_in.attrs.items():
                    f_out.attrs[attr_name] = attr_value
                f_in.visititems(visitor)
                # for key in f_in.keys():
                #     out_key = "cameraColor/pikaDepthCamera" if key == "cameraColor/pikaFisheyeCamera_l" else key
                #     out_key = "cameraColor/pikaFisheyeCamera" if key == "cameraColor/pikaDepthCamera_l" else key
                #     out_key = "cameraColor/pikaCenterCamera" if key == "cameraColor/435CenterCamera" else key
                #     if key == pose_key:
                #         f_out.create_dataset(key, data=fixed_data, compression=f_in[key].compression)
                #     else:
                #         f_in.copy(key, f_out,name=out_key)
                #     for attr_name, attr_value in f_in[key].attrs.items():
                #         f_out[out_key].attrs[attr_name] = attr_value
                # for attr_name, attr_value in f_in.attrs.items():
                #     f_out.attrs[attr_name] = attr_value
            
            shutil.copy2(str(input_path.parent)+'/sync_alignment.csv', str(target_subfolder)+'/sync_alignment.csv')
            return subfolder_order
    except Exception as e:
        print(f"读取 HDF5 文件时出错: {e}")
        return



def fix_eefdata(root_dir,output_dir,smooth=False):
    POSE_KEY = 'eef_pose' 

    count = 0
    start = 0
    for subfolder in sorted(root_dir.iterdir()):
        if subfolder.is_dir():
            hdf5_file = subfolder / "data.hdf5"
            # HDF5_FILE = '/home/wenji/key/0-26-05-28/episode75/data.hdf5'
            subfolder_order = process_and_compare_hdf5(hdf5_file, output_dir, POSE_KEY,smooth=smooth)
            if not subfolder_order:
                continue
            if count == 0:
                start = subfolder_order
            count += 1
        print(f"已处理{count}条")
    print(f"共处理{count}条数据,在目标路径下生成episode{start}-{subfolder_order}文件夹")
if __name__ == '__main__':
    root_dir = Path('/home/user/lerobot/umi/pika_pickup')
    output_dir = Path('/home/user/lerobot/umi/pick_up0612')
    fix_eefdata(root_dir,output_dir,smooth=True)