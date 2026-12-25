"""Saved DAgger data curves and interactive Matplotlib 3D trajectory.

Reads completed HDF5 only; never imports ROS or the robot SDK. PNGs remain
available when there is no desktop display. GUI runs in a separate process.
"""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from plot_review import write_stage


def load_episode(episode):
    with h5py.File(episode / 'data.hdf5', 'r') as data:
        source = data['dagger/trace'] if 'dagger/trace' in data else data
        arrays = {key: source[key][:] for key in
                  ('timestamp', 'eef_pose', 'command_target_pose', 'action', 'intervention')}
        arrays['generation'] = source['generation'][:]
    if len(arrays['timestamp']) == 0:
        raise ValueError('No frames to plot')
    if not all(np.isfinite(arrays[key]).all() for key in arrays):
        raise ValueError('Nonfinite trajectory data')
    return arrays


def trajectory_breaks(arrays, max_gap=.1):
    """A line segment must never bridge a handover or unobserved interval."""
    dt = np.diff(arrays['timestamp'])
    return np.r_[True, (np.diff(arrays['generation']) != 0) |
                 (np.diff(arrays['intervention'].astype(int)) != 0) |
                 (dt <= 0) | (dt > max_gap)]


def broken_line(values, breaks):
    """Insert separators without deleting the first point of a new segment."""
    return np.insert(np.asarray(values, dtype=float), np.flatnonzero(breaks[1:]) + 1,
                     np.nan, axis=0)


def make_figures(episode, arrays):
    import matplotlib.pyplot as plt
    t = arrays['timestamp'] - arrays['timestamp'][0]
    measured = arrays['eef_pose']
    commanded = arrays['command_target_pose']
    human = arrays['intervention'].astype(bool)
    breaks = trajectory_breaks(arrays)
    line_t = broken_line(t, breaks)
    diagnostic, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    diagnostic.suptitle(f'{episode.name} | measured and commanded trajectory\n'
                 'Orange shading: human takeover. Pauses, gaps and mode changes are not connected.')
    for index, axis in enumerate(axes.flat[:3]):
        axis.plot(line_t, broken_line(measured[:, index], breaks), label='Measured', lw=1.3)
        axis.plot(line_t, broken_line(commanded[:, index], breaks), '--', label='Commanded', lw=.9, alpha=.8)
        axis.set_ylabel(f'{"XYZ"[index]} (m)')
        axis.legend(loc='best')
    axes.flat[3].plot(line_t, broken_line(measured[:, 7], breaks), label='Measured gripper')
    axes.flat[3].plot(line_t, broken_line(arrays['action'][:, 7], breaks), '--', label='Commanded gripper')
    axes.flat[3].set_ylabel('Gripper angle (rad)')
    axes.flat[3].legend(loc='best')
    # Match the original teleop's two-panel position/rotation change plot.
    fig, delta_axes = plt.subplots(2, 1, figsize=(12, 6), layout='constrained')
    fig.suptitle(f'{episode.name} | frame-to-frame trajectory changes')
    dp = np.linalg.norm(np.diff(measured[:, :3], axis=0), axis=1)
    rot = Rotation.from_quat(measured[:, 3:7])
    dr = (rot[:-1].inv() * rot[1:]).magnitude()
    dp[breaks[1:]] = np.nan
    dr[breaks[1:]] = np.nan
    delta_axes[0].plot(t[1:], dp, label='Position Delta')
    delta_axes[0].axhline(.05, color='red', ls='--', label='Review threshold 0.05 m')
    delta_axes[0].set_ylabel('Position change / frame (m)')
    delta_axes[1].plot(t[1:], dr, color='orange', label='Rotation Delta')
    delta_axes[1].axhline(.2, color='red', ls='--', label='Review threshold 0.2 rad')
    delta_axes[1].set_ylabel('Rotation change / frame (rad)')
    for axis in delta_axes:
        axis.legend()
    for axis in (*axes.flat, *delta_axes):
        axis.set_xlabel('Elapsed wall time (s)')
        axis.grid(alpha=.25)
        starts = np.flatnonzero(breaks)
        for start, stop in zip(starts, np.r_[starts[1:], len(t)]):
            if human[start]:
                axis.axvspan(t[start], t[stop - 1], color='orange', alpha=.10)

    trajectory = plt.figure(figsize=(10, 8), layout='constrained')
    ax = trajectory.add_subplot(111, projection='3d')
    xyz = measured[:, :3]
    # NaNs break segments: never join separate control modes by a false line.
    for mask, label, color in [(~human, 'Model', 'tab:blue'), (human, 'Human', 'darkorange')]:
        if not mask.any():
            continue
        points = xyz.copy()
        points[~mask] = np.nan
        ax.plot(*broken_line(points, breaks).T, color=color, lw=1.5, label=f'{label}: measured')
        ax.scatter(*xyz[mask].T, color=color, s=3, alpha=.35)
    ax.plot(*broken_line(commanded[:, :3], breaks).T, '--', color='gray', alpha=.5, lw=.8, label='Commanded')
    ax.scatter(*xyz[0], color='green', s=70, label='Start', depthshade=False)
    ax.scatter(*xyz[-1], color='red', s=70, label='End', depthshade=False)
    all_points = np.vstack((xyz, commanded[:, :3]))
    middle = (all_points.min(axis=0) + all_points.max(axis=0)) / 2.
    half = max(float(np.ptp(all_points, axis=0).max()) * .55, .01)
    for center, setter in zip(middle, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(center - half, center + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('Robot base X (m)')
    ax.set_ylabel('Robot base Y (m)')
    ax.set_zlabel('Robot base Z (m)')
    ax.set_title(f'{episode.name} | 3D end-effector trajectory')
    ax.legend(loc='best')
    for figure in (fig, trajectory, diagnostic):
        figure.canvas.mpl_connect('key_press_event',
            lambda event, f=figure: plt.close(f) if event.key == 'enter' else None)
    return fig, trajectory, diagnostic


def save_figures(episode, figures):
    folder = episode / 'plots'
    folder.mkdir(exist_ok=True)
    paths = []
    for figure, name in zip(figures, ('data_curves.png', 'trajectory_3d.png', 'diagnostic_curves.png')):
        path = folder / name
        temporary = folder / (name + '.tmp.png')
        figure.savefig(temporary, dpi=140)
        temporary.replace(path)
        paths.append(path)
    # Keep extra XYZ/gripper diagnostics on disk; only show the legacy pair.
    import matplotlib.pyplot as plt
    plt.close(figures[2])
    return paths


def render(episode, save_plots=False):
    figures = make_figures(episode, load_episode(episode))
    if save_plots:
        return save_figures(episode, figures)
    return []


def show_one(figure, stage, control):
    """Only this one figure exists when plt.show enters the GUI event loop."""
    import matplotlib.pyplot as plt
    timer = None
    figure.canvas.manager.set_window_title('DAgger - ' + ('2D trajectory' if stage == '2d' else '3D trajectory'))
    if control is not None:
        write_stage(control, stage)
        timer = figure.canvas.new_timer(interval=60)
        def advance():
            if (control / ('advance_' + stage)).exists():
                plt.close(figure)
        timer.add_callback(advance)
        timer.start()
    try:
        plt.show(block=True)
    finally:
        if timer is not None:
            timer.stop()


def show_sequential(episode, control=None, save_plots=False):
    import matplotlib.pyplot as plt
    if control is not None:
        write_stage(control, 'loading_2d')
    arrays = load_episode(episode)
    figures = make_figures(episode, arrays)
    paths = save_figures(episode, figures) if save_plots else []
    plt.close(figures[2])
    plt.close(figures[1])  # Do not show 3D alongside the first plot.
    show_one(figures[0], '2d', control)
    if control is not None:
        write_stage(control, 'loading_3d')
    # Recreate 3D only after the first GUI event loop has exited. This avoids
    # hidden windows being shown together by Matplotlib's global show().
    figures = make_figures(episode, arrays)
    plt.close(figures[0])
    plt.close(figures[2])
    show_one(figures[1], '3d', control)
    if control is not None:
        write_stage(control, 'done')
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=Path)
    parser.add_argument('--show', action='store_true', help='Open interactive plots if a desktop is available')
    parser.add_argument('--save-plots', action='store_true', help='显式保存PNG；默认只显示，不写图片')
    parser.add_argument('--control-dir', type=Path, help='Stage-scoped raw-pedal commands from collection process')
    args = parser.parse_args()
    if args.control_dir is not None and (not args.show or len(args.episodes) != 1):
        parser.error('Pedal-controlled review requires --show and one episode')
    import matplotlib
    desktop = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    matplotlib.use('TkAgg' if args.show and desktop else 'Agg')
    import matplotlib.pyplot as plt
    try:
        for episode in args.episodes:
            try:
                if args.show and desktop:
                    paths = show_sequential(episode, args.control_dir, args.save_plots)
                else:
                    paths = render(episode, args.save_plots)
                    if args.control_dir is not None:
                        write_stage(args.control_dir, 'failed', reason='当前无桌面显示，HDF5数据已保存')
            except Exception as exc:
                if args.control_dir is not None:
                    write_stage(args.control_dir, 'failed', reason=str(exc))
                plt.close('all')
                if matplotlib.get_backend().lower() == 'agg':
                    raise
                plt.switch_backend('Agg')
                print('无法打开桌面绘图窗口；已保存的数据不受影响。', flush=True)
                paths = render(episode, args.save_plots)
            print('轨迹图已生成：' + '\n'.join(str(p) for p in paths) if paths else '轨迹图仅显示，未保存PNG。', flush=True)
        if args.show and matplotlib.get_backend().lower() == 'agg':
            print('当前无可用图形窗口；HDF5数据不受影响。', flush=True)
    finally:
        plt.close('all')


if __name__ == '__main__':
    main()
