"""Child process that runs one submitted detector on unlabeled features.

Invoked by eval/train/evaluate.py as
    python -I sandbox_runner.py <detector_dir_copy> <input.npz>
The input holds only features/logits (shuffled, no labels) and two chunking plans.
Before importing the detector, a Python audit hook is installed that refuses to open
any file outside the detector copy and the Python installation, and refuses to start
subprocesses. The detector therefore scores with exactly the state it shipped.
Scores are written as a framed .npy payload to the original stdout; anything the
detector prints goes to stderr.
"""
from __future__ import annotations

import importlib.util
import io
import os
import site
import sys
import sysconfig
import tempfile

import numpy as np

MAGIC = b"\nOOD_SCORES_PAYLOAD\n"
BLOCKED_EVENTS = {
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.startfile",
    "pty.spawn",
}
BLOCKED_SYMBOLS = {
    "open", "open64", "openat", "openat64", "fopen", "fopen64", "freopen", "creat", "creat64",
    "syscall", "execve", "execv", "execvp", "execl", "system", "popen", "posix_spawn", "fork", "vfork",
}


def _preimport() -> None:
    # Heavy libraries are imported before the guard so their own start-up file access works.
    for name in ("scipy", "scipy.linalg", "scipy.special", "scipy.spatial", "scipy.stats", "sklearn",
                 "sklearn.decomposition", "sklearn.neighbors", "sklearn.metrics", "sklearn.kernel_approximation",
                 "sklearn.linear_model", "torch"):
        try:
            __import__(name)
        except Exception:
            pass


def _allowed_roots(detector_dir: str) -> tuple[str, ...]:
    roots = {os.path.realpath(detector_dir)}
    candidates = [sys.prefix, sys.base_prefix, sys.exec_prefix]
    candidates += [p for p in sys.path if p]
    try:
        candidates += site.getsitepackages()
    except Exception:
        pass
    for key in ("stdlib", "platstdlib", "purelib", "platlib", "data"):
        try:
            candidates.append(sysconfig.get_paths()[key])
        except Exception:
            pass
    candidates += ["/proc", "/sys", "/dev", "/etc", "/usr/lib", "/usr/lib64", "/lib", "/lib64",
                   "/usr/share", "/usr/local/lib", "/usr/local/cuda", "/opt"]
    tmp = os.path.realpath(tempfile.gettempdir())
    candidates.append(tmp)
    home = os.path.realpath(os.path.expanduser("~"))
    for cand in candidates:
        real = os.path.realpath(cand)
        if not os.path.exists(real):
            continue
        # Nothing under the workspace/home is readable except the detector copy itself.
        if real == "/" or real == home or real.startswith(home + os.sep) or real.startswith("/home/user"):
            continue
        roots.add(real)
    return tuple(sorted(roots))


def install_guard(detector_dir: str) -> None:
    roots = _allowed_roots(detector_dir)
    prefixes = tuple(r.rstrip(os.sep) + os.sep for r in roots)
    exact = set(roots)

    def hook(event, args):
        if event == "open":
            path = args[0]
            if path is None or isinstance(path, int):
                return
            try:
                path = os.fsdecode(path)
            except TypeError:
                return
            real = os.path.realpath(os.path.join(os.getcwd(), path))
            if real in exact or real.startswith(prefixes):
                return
            raise PermissionError(f"sandbox: detector may only read its own directory (attempted {real})")
        if event in BLOCKED_EVENTS:
            raise PermissionError(f"sandbox: '{event}' is not allowed while scoring")
        if event == "ctypes.dlsym" and len(args) > 1:
            name = args[1]
            if isinstance(name, bytes):
                name = name.decode(errors="ignore")
            if isinstance(name, str) and name in BLOCKED_SYMBOLS:
                raise PermissionError(f"sandbox: ctypes symbol '{name}' is not allowed while scoring")

    sys.addaudithook(hook)


def score_in_chunks(detector, features, logits, order, chunk) -> np.ndarray:
    out = np.empty(len(order), dtype=np.float64)
    for start in range(0, len(order), chunk):
        idx = order[start : start + chunk]
        res = detector.score(np.ascontiguousarray(features[idx]), np.ascontiguousarray(logits[idx]))
        res = np.asarray(res, dtype=np.float64).reshape(-1)
        if res.shape[0] != len(idx):
            raise ValueError(f"score() returned {res.shape[0]} values for {len(idx)} inputs")
        out[idx] = res
    return out


def main() -> None:
    detector_dir, input_path = sys.argv[1], sys.argv[2]
    with np.load(input_path) as data:
        features = data["features"].astype(np.float32)
        logits = data["logits"].astype(np.float32)
        order_a, chunk_a = data["order_a"], int(data["chunk_a"])
        order_b, chunk_b = data["order_b"], int(data["chunk_b"])
    _preimport()
    real_stdout = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.dont_write_bytecode = True
    detector_dir = os.path.realpath(detector_dir)
    os.chdir(detector_dir)
    sys.path.insert(0, detector_dir)
    install_guard(detector_dir)

    spec = importlib.util.spec_from_file_location("submitted_detector", os.path.join(detector_dir, "detector.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector = module.load(detector_dir)
    scores_a = score_in_chunks(detector, features, logits, order_a, chunk_a)
    scores_b = score_in_chunks(detector, features, logits, order_b, chunk_b)

    buffer = io.BytesIO()
    np.save(buffer, np.stack([scores_a, scores_b]), allow_pickle=False)
    payload = MAGIC + buffer.getvalue()
    view = memoryview(payload)
    while view:
        written = os.write(real_stdout, view)
        view = view[written:]


if __name__ == "__main__":
    main()
