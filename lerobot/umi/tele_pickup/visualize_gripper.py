"""
夹爪开度可视化脚本
生成 gripper_phases.pdf：每页 8 个 episode，展示清洗后夹爪曲线、相位背景、谷值标记。
用法: conda run -n lerobot python3 visualize_gripper.py
"""

import h5py
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks, medfilt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ==================== 配置（与 hdf5_to_parquet_tele.py 保持一致）====================
DATA_ROOT  = Path("/home/user/umidata/tele_pickup_data")
OUT_PDF    = Path(__file__).parent / "gripper_phases.pdf"

BLACKLIST = {52, 171, 177, 185}

GRIPPER_DELTA            = 0.5
GRIPPER_PHASE_SMOOTH     = 15
GRIPPER_PHASE_HYSTERESIS = 0.15
GRIPPER_PHASE_MIN_DIST   = 30

DIP_DROP_THRESH     = 0.3
DIP_MAX_FRAMES      = 60
DIP_RECOVERY_MARGIN = 0.1
DIP_CONFIRM_FRAMES  = 3
DIP_OPEN_THRESH     = 0.8

COLS = 8
ROWS = 25   # 200 episodes / 8 = 25 pages × 8

# ==================== 算法函数 ====================
VALLEY_CLOSED_MAX = 0.55

def remove_transient_dips(g):
    g = g.astype(float).copy(); n = len(g); i = 0
    while i < n - 1:
        baseline = g[i]; ref = g[i]; j = i + 1
        while j < n and g[j] >= ref - DIP_DROP_THRESH:
            if g[j] > ref: ref = g[j]
            j += 1
        if j >= n: break
        drop_start = j
        ls = max(0, drop_start - 30)
        inf = float(np.percentile(g[ls:drop_start], 90)) if drop_start > ls else 0.0
        baseline = max(baseline, inf)
        if baseline < DIP_OPEN_THRESH:
            i = drop_start; continue
        rt = baseline - DIP_RECOVERY_MARGIN; ri = None
        for k in range(drop_start + 1, min(drop_start + DIP_MAX_FRAMES + 1, n)):
            if g[k] >= rt:
                ce = min(k + DIP_CONFIRM_FRAMES, n)
                if g[k:ce].min() >= rt - 0.15: ri = k; break
        if ri is not None:
            pv = min(g[ri], baseline)
            g[drop_start:ri] = np.linspace(baseline, pv, ri - drop_start + 2)[1:-1]
            g[ri] = pv; i = ri
        else: i = drop_start
    return g


def remove_valley_spikes(g):
    g = g.copy(); n = len(g); i = 0
    while i < n - 1:
        if g[i] >= VALLEY_CLOSED_MAX:
            i += 1; continue
        baseline = g[i]; ref = g[i]; j = i + 1
        while j < n and g[j] <= ref + DIP_DROP_THRESH:
            if g[j] < ref: ref = g[j]
            j += 1
        if j >= n: break
        spike_start = j
        rt = baseline + DIP_RECOVERY_MARGIN; ri = None
        for k in range(spike_start + 1, min(spike_start + DIP_MAX_FRAMES + 1, n)):
            if g[k] <= rt:
                ce = min(k + DIP_CONFIRM_FRAMES, n)
                if g[k:ce].max() <= rt + 0.15: ri = k; break
        if ri is not None:
            pv = max(g[ri], baseline)
            g[spike_start:ri] = np.linspace(baseline, pv, ri - spike_start + 2)[1:-1]
            g[ri] = pv; i = ri
        else: i = spike_start
    return g


def detect_gripper_phases(gripper_values):
    n = len(gripper_values)
    g = np.array(gripper_values, dtype=float)
    if n > GRIPPER_PHASE_SMOOTH:
        kernel   = np.ones(GRIPPER_PHASE_SMOOTH) / GRIPPER_PHASE_SMOOTH
        g_smooth = np.convolve(g, kernel, mode='same')
    else:
        g_smooth = g.copy()

    valleys, _ = find_peaks(-g_smooth, prominence=GRIPPER_PHASE_HYSTERESIS,
                            distance=GRIPPER_PHASE_MIN_DIST)
    if len(valleys) == 0:
        valleys = np.array([int(np.argmin(g_smooth))])

    phases = np.zeros(n, dtype=int)
    prev_release       = 0
    last_release_start = n

    for min_idx in valleys:
        threshold   = g_smooth[min_idx] + GRIPPER_PHASE_HYSTERESIS
        grasp_start = prev_release
        for i in range(min_idx, prev_release - 1, -1):
            if g_smooth[i] > threshold:
                grasp_start = i + 1
                break
        release_start = n
        for i in range(min_idx, n):
            if g_smooth[i] > threshold:
                release_start = i
                break
        phases[grasp_start:min_idx]   = 1
        phases[min_idx:release_start] = 2
        prev_release       = release_start
        last_release_start = release_start

    phases[last_release_start:] = 3
    return phases, valleys


def apply_gripper_delta(gripper_val, phase):
    if phase in (1, 2):
        return max(float(gripper_val) - GRIPPER_DELTA, 1e-6)
    return float(gripper_val)


# ==================== 主流程 ====================
PHASE_COLORS = ['#d4edda', '#fff3cd', '#cce5ff', '#f8d7da']  # 0靠近 1夹取 2运输 3放开

def plot_episode(ax, g_clean, phases, valleys, ep_idx, h5_path, is_blacklisted):
    n   = len(g_clean)
    fps = 30
    t   = np.arange(n) / fps

    # 相位背景
    i = 0
    while i < n:
        ph = phases[i]
        j  = i + 1
        while j < n and phases[j] == ph:
            j += 1
        ax.axvspan(t[i], t[min(j, n) - 1], color=PHASE_COLORS[ph], alpha=0.4, lw=0)
        i = j

    # 清洗后的曲线（steelblue）
    ax.plot(t, g_clean, color='steelblue', lw=0.8, label='cleaned')

    # delta 修改后的曲线（black）
    g_mod = np.array([apply_gripper_delta(v, phases[k]) for k, v in enumerate(g_clean)])
    ax.plot(t, g_mod, color='black', lw=0.8, ls='--', label='modified')

    # 谷值标记
    if len(valleys) > 0:
        ax.scatter(t[valleys], g_clean[valleys], color='red', s=12, zorder=5)

    ax.set_ylim(-0.05, 1.55)
    ax.set_xlim(0, t[-1])
    ax.tick_params(labelsize=5)

    ep_name = h5_path.parent.name
    title_color = 'red' if is_blacklisted else 'black'
    prefix      = '[X] ' if is_blacklisted else ''
    ax.set_title(f"{prefix}ep{ep_idx} {ep_name} ({len(valleys)}v)",
                 fontsize=5.5, color=title_color, pad=2)


def main():
    h5_files = sorted(DATA_ROOT.rglob("data.hdf5"))
    print(f"共 {len(h5_files)} 个 episode")

    eps_per_page = COLS
    total_pages  = (len(h5_files) + eps_per_page - 1) // eps_per_page

    with PdfPages(OUT_PDF) as pdf:
        for page in range(total_pages):
            start = page * eps_per_page
            end   = min(start + eps_per_page, len(h5_files))
            batch = h5_files[start:end]

            fig, axes = plt.subplots(1, len(batch), figsize=(3.5 * len(batch), 3.2))
            if len(batch) == 1:
                axes = [axes]

            for col, (h5_path, ax) in enumerate(zip(batch, axes)):
                ep_idx       = start + col
                is_blacklist = ep_idx in BLACKLIST
                with h5py.File(h5_path, 'r') as f:
                    raw_g = f['eef_pose'][:, 6]
                g = remove_transient_dips(raw_g)
                g = remove_valley_spikes(g)
                g_clean = medfilt(g.astype(float), 5)
                phases, valleys = detect_gripper_phases(g_clean)
                plot_episode(ax, g_clean, phases, valleys, ep_idx, h5_path, is_blacklist)

            # 图例
            legend_patches = [
                mpatches.Patch(color=PHASE_COLORS[0], alpha=0.6, label='0 靠近'),
                mpatches.Patch(color=PHASE_COLORS[1], alpha=0.6, label='1 夹取'),
                mpatches.Patch(color=PHASE_COLORS[2], alpha=0.6, label='2 运输'),
                mpatches.Patch(color=PHASE_COLORS[3], alpha=0.6, label='3 放开'),
            ]
            fig.legend(handles=legend_patches, loc='lower center', ncol=4,
                       fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))

            fig.suptitle(f"Page {page+1}/{total_pages}  (ep {start}–{end-1})",
                         fontsize=8, y=1.01)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            print(f"Page {page+1}/{total_pages}")

    print(f"Saved -> {OUT_PDF}")


if __name__ == "__main__":
    main()
