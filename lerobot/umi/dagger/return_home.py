"""Run the user-selected home command as the sole external motion owner."""
import os
import signal
import subprocess
import time


def run_home(command, timeout, stop_requested):
    process = subprocess.Popen(command, start_new_session=True)
    started = time.monotonic()
    try:
        while process.poll() is None:
            if stop_requested():
                raise RuntimeError('回零期间踏板连接丢失，已中止回零命令')
            if time.monotonic() - started > timeout:
                raise TimeoutError('回零命令超时')
            time.sleep(.05)
        if process.returncode:
            raise RuntimeError(f'回零命令失败，退出码 {process.returncode}')
    finally:
        # conda run has a Python child: stop the entire process group on cancel,
        # and wait until it has relinquished the SDK before the parent reconnects.
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
