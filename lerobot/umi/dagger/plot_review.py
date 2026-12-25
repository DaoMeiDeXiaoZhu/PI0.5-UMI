"""Stage-scoped file IPC between raw pedal owner and sequential plot viewer."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def write_stage(folder, stage, **details):
    folder = Path(folder)
    temporary = folder / 'status.tmp'
    temporary.write_text(json.dumps({'stage': stage, **details}))
    temporary.replace(folder / 'status.json')


class PlotReview:
    def __init__(self, episode, viewer, save_plots=False):
        self.folder = Path(tempfile.mkdtemp(prefix='dagger-plot-review-'))
        self.process = None
        self.acknowledged_failure = False
        write_stage(self.folder, 'loading_2d')
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(viewer), str(episode), '--show',
                 '--control-dir', str(self.folder)] + (['--save-plots'] if save_plots else []), start_new_session=True)
        except BaseException:
            shutil.rmtree(self.folder)
            raise

    def stage(self):
        try:
            result = json.loads((self.folder / 'status.json').read_text())
        except (OSError, ValueError) as exc:
            return {'stage': 'failed', 'reason': f'无法读取图窗状态：{exc}'}
        if result['stage'] not in ('done', 'failed') and self.process.poll() is not None:
            return {'stage': 'failed', 'reason': '绘图进程提前退出'}
        return result

    def consume(self, action):
        """True consumes the press; False allows a separate next-episode press."""
        status = self.stage()
        stage = status['stage']
        if stage == 'done' or self.acknowledged_failure:
            return False
        if action not in ('toggle_model', 'model', 'start_or_fail'):
            print('看图中：请用左踏板Enter依次关闭二维图、三维图，再踩一次开始下一条。', flush=True)
            return True
        if stage == 'failed':
            self.acknowledged_failure = True
            print('图窗不可用：' + status.get('reason', '') +
                  '。本次仅确认；再踩左Enter开始下一条。已保存数据不受影响。', flush=True)
        elif stage in ('2d', '3d'):
            # A repeated press before GUI acknowledgement touches the SAME
            # stage file. It can never close the following plot or start motion.
            (self.folder / ('advance_' + stage)).touch(exist_ok=True)
            print('已请求关闭' + ('二维图，随后显示三维图。' if stage == '2d'
                                  else '三维图；下一次左Enter才开始新条目。'), flush=True)
        else:
            print('正在生成下一张图，请等图窗出现后再踩左Enter；本次不启动机械臂。', flush=True)
        return True

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        shutil.rmtree(self.folder, ignore_errors=True)
