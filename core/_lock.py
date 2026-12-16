"""SYNAPSE-0 cross-process write lock (best effort, POSIX).

Serializes the read-modify-write sections that mutate a shared file — the
registry manifest and a vault — so concurrent processes never lose versions,
history entries or regression cases. `fcntl.flock` provides an
advisory exclusive lock; where `fcntl` is unavailable the context manager is a
no-op that warns once (a single-writer deployment still works).
"""
import contextlib
import os
import warnings

try:
    import fcntl
except ImportError:  # platforms without flock: degrade to a no-op.
    fcntl = None

_WARNED = False


@contextlib.contextmanager
def file_lock(path: str):
    """Exclusive advisory lock on `path` for the duration of the block.

    Creates the parent directory and the lock file if needed. When `fcntl` is
    unavailable the block runs unlocked and a single RuntimeWarning is emitted.
    """
    global _WARNED
    if fcntl is None:
        if not _WARNED:
            warnings.warn(
                "fcntl unavailable: file locking disabled; concurrent writers "
                "may lose updates",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED = True
        yield
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
