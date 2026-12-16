"""One local model iteration, including preparation, training, evaluation and export."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
MAX_SECONDS = 145 * 60  # five minutes of headroom inside the 150-minute limit


def windows_job():
    """Enclose this CLI and all subsequent children. The OS closes the handle on exit."""
    import ctypes as c
    from ctypes import wintypes as w

    class Limits(c.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [
            ("times", c.c_int64 * 2), ("flags", w.DWORD),
            ("working_set", c.c_size_t * 2), ("active", w.DWORD),
            ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
            ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4),
        ]

    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD]
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.GetCurrentProcess.restype = w.HANDLE
    job = api.CreateJobObjectW(None, None)
    limits = Limits()
    limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (job and api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
            and api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        raise c.WinError(c.get_last_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=MAX_SECONDS,
                        help="only shorten the budget, e.g. for a smoke test")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or not 0 < args.seconds <= MAX_SECONDS:
        parser.error(f"expected --seconds 1..{MAX_SECONDS} and -- COMMAND [ARG ...]")
    deadline = START + args.seconds
    env = os.environ.copy()
    env["SILVEREYE_ROOT"] = str(ROOT)
    for key, subdir in {"TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp",
                        "TORCH_HOME": "torch", "HF_HOME": "huggingface",
                        "HF_DATASETS_CACHE": "huggingface/datasets", "HF_HUB_CACHE": "huggingface/hub",
                        "HUGGINGFACE_HUB_CACHE": "huggingface/hub", "MODELSCOPE_CACHE": "modelscope",
                        "PIP_CACHE_DIR": "pip", "XDG_CACHE_HOME": "xdg", "NUMBA_CACHE_DIR": "numba"}.items():
        path = ROOT / ".cache" / subdir
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["SILVEREYE_ITERATION_START"] = str(START)
    env["SILVEREYE_ITERATION_DEADLINE"] = str(deadline)
    windows = os.name == "nt"
    if windows:
        windows_job()
    proc = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=not windows)
    try:
        return proc.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        print("Iteration timed out. Reject candidate.", file=sys.stderr, flush=True)
        return 124
    finally:
        if not windows:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
