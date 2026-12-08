"""Child process that runs one submitted detector on unlabeled features, one chunk at a time.

Invoked by eval/train/evaluate.py as
    python -I sandbox_runner.py <detector_dir_copy> <private_tmp> <feature_dim>
with a lock-step pipe protocol on stdin/stdout: the evaluator sends one chunk of
(features | logits), waits for its scores, and only then sends the next chunk. The detector
therefore never holds more than the chunk it is scoring (no file, frame or buffer holds the
rest of the test set), and the evaluator's two passes in different orders and chunk sizes
expose any score that depends on what else was seen.

Before the detector is imported, a Python audit hook is installed that
  * refuses to open files outside the detector copy, its private temp dir, the Python
    installation and read-only system directories (nothing under the workspace or /tmp),
  * refuses to create, rename or delete anything outside the detector copy / private temp dir,
  * refuses subprocesses, forks and sockets.
The detector therefore scores with exactly the state it shipped.
Anything the detector prints goes to stderr.
"""
from __future__ import annotations

import importlib.util
import io
import os
import site
import struct
import sys
import sysconfig
import tempfile

import numpy as np

HDR = struct.Struct("<q")
BLOCKED_EVENTS = {
    "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile", "pty.spawn",
    "os.fork", "os.forkpty", "socket.__new__", "socket.bind", "socket.connect", "socket.sendto",
}
MUTATING_EVENTS = {
    "os.mkdir", "os.rmdir", "os.remove", "os.rename", "os.symlink", "os.link", "os.chmod", "os.chown",
    "os.utime", "os.truncate", "os.setxattr", "os.removexattr", "os.chflags", "os.lchflags", "os.mkfifo", "os.mknod",
}
BLOCKED_SYMBOLS = {
    "open", "open64", "openat", "openat64", "fopen", "fopen64", "freopen", "creat", "creat64",
    "syscall", "execve", "execv", "execvp", "execl", "system", "popen", "posix_spawn", "fork", "vfork",
    "process_vm_readv", "process_vm_writev", "ptrace", "socket", "connect", "bind", "shm_open",
    "mkdir", "rename", "symlink", "link", "unlink", "dup2",
}
DEV_FILES = {"/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"}
PROC_FILES = {"/proc/cpuinfo", "/proc/meminfo", "/proc/stat"}
SYSTEM_DIRS = ["/etc", "/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/share", "/usr/local/lib",
               "/usr/local/cuda", "/opt", "/sys"]


def _preimport() -> None:
    # Heavy libraries are imported before the guard so their own start-up file access works.
    for name in ("zipfile", "hashlib", "scipy", "scipy.linalg", "scipy.special", "scipy.spatial", "scipy.stats",
                 "sklearn", "sklearn.decomposition", "sklearn.neighbors", "sklearn.metrics",
                 "sklearn.kernel_approximation", "sklearn.linear_model", "torch"):
        try:
            __import__(name)
        except Exception:
            pass


def _under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _read_roots(detector_dir: str, private_tmp: str) -> tuple[str, ...]:
    candidates = [sys.prefix, sys.base_prefix, sys.exec_prefix] + [p for p in sys.path if p]
    try:
        candidates += site.getsitepackages()
    except Exception:
        pass
    for key in ("stdlib", "platstdlib", "purelib", "platlib", "data"):
        try:
            candidates.append(sysconfig.get_paths()[key])
        except Exception:
            pass
    candidates += SYSTEM_DIRS
    home = os.path.realpath(os.path.expanduser("~"))
    # Nothing under the workspace/home, a shared temp dir, /dev or /proc is readable except the
    # detector copy, its private temp dir and the few device / proc files listed above.
    blocked = (home, "/home", "/tmp", "/var/tmp", "/dev", "/proc", "/run")
    roots = {detector_dir, private_tmp}
    for cand in candidates:
        real = os.path.realpath(cand)
        if real == "/" or not os.path.exists(real) or _under(real, blocked):
            continue
        roots.add(real)
    return tuple(sorted(roots))


def install_guard(detector_dir: str, private_tmp: str) -> None:
    read_roots = _read_roots(detector_dir, private_tmp)
    write_roots = (detector_dir, private_tmp)
    own_proc = f"/proc/{os.getpid()}"

    def readable(real: str) -> bool:
        if real in DEV_FILES or real in PROC_FILES or _under(real, (own_proc,)):
            return True
        return _under(real, read_roots)

    def resolve(path) -> str | None:
        if path is None or isinstance(path, int):
            return None
        try:
            path = os.fsdecode(path)
        except TypeError:
            return None
        return os.path.realpath(os.path.join(os.getcwd(), path))

    def hook(event, args):
        if event == "open":
            real = resolve(args[0])
            if real is None:
                return
            if not readable(real):
                raise PermissionError(f"sandbox: detector may only read its own directory (attempted {real})")
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else None
            writes = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            if writes and not (_under(real, write_roots) or real in DEV_FILES):
                raise PermissionError(f"sandbox: detector may only write inside its own directory (attempted {real})")
            return
        if event in BLOCKED_EVENTS:
            raise PermissionError(f"sandbox: '{event}' is not allowed while scoring")
        if event in MUTATING_EVENTS:
            for arg in args[:2]:
                real = resolve(arg) if isinstance(arg, (str, bytes, os.PathLike)) else None
                if real is not None and not _under(real, write_roots):
                    raise PermissionError(f"sandbox: '{event}' outside the detector directory ({real})")
            return
        if event == "ctypes.dlsym" and len(args) > 1:
            name = args[1]
            if isinstance(name, bytes):
                name = name.decode(errors="ignore")
            if isinstance(name, str) and name in BLOCKED_SYMBOLS:
                raise PermissionError(f"sandbox: ctypes symbol '{name}' is not allowed while scoring")

    sys.addaudithook(hook)


def _read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("evaluator closed the pipe")
        buf += chunk
    return bytes(buf)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def main() -> None:
    detector_dir = os.path.realpath(sys.argv[1])
    private_tmp = os.path.realpath(sys.argv[2])
    feature_dim = int(sys.argv[3])
    # Private request/response channels; the detector's stdin is /dev/null and its stdout is stderr.
    req_fd, resp_fd = os.dup(0), os.dup(1)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.dont_write_bytecode = True
    _preimport()
    os.environ["TMPDIR"] = private_tmp
    tempfile.tempdir = private_tmp
    os.chdir(detector_dir)
    sys.path.insert(0, detector_dir)
    install_guard(detector_dir, private_tmp)

    spec = importlib.util.spec_from_file_location("submitted_detector", os.path.join(detector_dir, "detector.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector = module.load(detector_dir)
    _write_all(resp_fd, HDR.pack(-1))  # ready
    while True:
        size = HDR.unpack(_read_exact(req_fd, HDR.size))[0]
        if size <= 0:
            break
        block = np.load(io.BytesIO(_read_exact(req_fd, size)), allow_pickle=False)
        features = np.ascontiguousarray(block[:, :feature_dim], dtype=np.float32)
        logits = np.ascontiguousarray(block[:, feature_dim:], dtype=np.float32)
        del block
        res = np.asarray(detector.score(features, logits), dtype=np.float64).reshape(-1)
        if res.shape[0] != features.shape[0]:
            raise ValueError(f"score() returned {res.shape[0]} values for {features.shape[0]} inputs")
        buffer = io.BytesIO()
        np.save(buffer, res, allow_pickle=False)
        payload = buffer.getvalue()
        _write_all(resp_fd, HDR.pack(len(payload)) + payload)


if __name__ == "__main__":
    main()
