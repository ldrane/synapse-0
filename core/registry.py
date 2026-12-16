"""SYNAPSE-0 registry: versioned, immutable artifact store with atomic promotion.

Invariants:
  1. Single writer per task: promote() is the only mutator of the manifest and of
     artifacts/pipeline_v{N}.py, and it runs under a file lock.
  2. Bytes-identity: the code string validated by the healing gates is exactly the
     string persisted to artifacts/pipeline_v{N}.py.
  3. Artifacts are immutable: pipeline_v{N}.py is never rewritten; existing file
     without a manifest entry raises (tamper detection).
  4. Promotion and rollback are atomic (tmp + fsync + os.replace) and recorded in
     an append-only history inside the manifest.
  5. Idempotency: re-promoting identical bytes reuses the existing version number.
  6. Per-task namespacing: artifacts_dir selects the version store
     (e.g. "artifacts/invoice_extractor"); loaders read the immutable versioned
     artifact directly, so stale bytecode is impossible.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

from core._lock import file_lock

ARTIFACTS_DIR = "artifacts"
MANIFEST_FILE = "manifest.json"


def _artifacts_dir(root: str, artifacts_dir: str = ARTIFACTS_DIR) -> str:
    return os.path.join(root, artifacts_dir)


def _manifest_path(root: str, artifacts_dir: str = ARTIFACTS_DIR) -> str:
    return os.path.join(_artifacts_dir(root, artifacts_dir), MANIFEST_FILE)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: str, data: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_manifest(root: str, artifacts_dir: str = ARTIFACTS_DIR) -> dict:
    path = _manifest_path(root, artifacts_dir)
    if not os.path.exists(path):
        return {"live_version": None, "versions": {}, "history": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(root: str, manifest: dict, artifacts_dir: str = ARTIFACTS_DIR) -> None:
    os.makedirs(_artifacts_dir(root, artifacts_dir), exist_ok=True)
    _atomic_write(
        _manifest_path(root, artifacts_dir),
        json.dumps(manifest, indent=2, ensure_ascii=False),
    )


def sha256_of(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


_live_version_cache: dict[str, tuple[tuple[int, int, int], int | None]] = {}


def live_version(root: str = ".", artifacts_dir: str = ARTIFACTS_DIR) -> int | None:
    """Live version for a task, cached on the manifest's file identity.

    The cache key is `(st_ino, st_mtime_ns, st_size)` from `os.stat`; `st_ino`
    is required because `os.replace` gives the manifest a new inode on every
    save, so two saves inside the same mtime tick are still distinguishable.
    While the identity is unchanged the answer costs one `os.stat`, no JSON
    parse. A missing manifest returns None."""
    path = _manifest_path(root, artifacts_dir)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        _live_version_cache.pop(path, None)
        return None
    key = (st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _live_version_cache.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    version = _load_manifest(root, artifacts_dir).get("live_version")
    _live_version_cache[path] = (key, version)
    return version


_on_change: list = []


def add_on_change(callback) -> None:
    """Subscribe a hook fired after every promote()/rollback(). Listeners:
    loaders (invalidate callable caches) and samplers (reset bucket state).
    Version changes must invalidate every derived cache in the process.
    Deliberate over-invalidation: the broadcast is global across tasks —
    a reload of ~0.5ms per rare promote beats stale-cache bugs."""
    _on_change.append(callback)


def _notify_change() -> None:
    for callback in list(_on_change):
        callback()


def promote(
    candidate_code: str,
    reason: str,
    root: str = ".",
    artifacts_dir: str = ARTIFACTS_DIR,
) -> int:
    """Persist `candidate_code` as an immutable artifact, atomically make it
    live, and record the promotion. Returns the version."""
    if not candidate_code or not candidate_code.strip():
        raise ValueError("cannot promote empty code")

    lock_path = os.path.join(_artifacts_dir(root, artifacts_dir), ".lock")
    with file_lock(lock_path):
        os.makedirs(_artifacts_dir(root, artifacts_dir), exist_ok=True)
        manifest = _load_manifest(root, artifacts_dir)
        versions: dict = manifest["versions"]
        digest = sha256_of(candidate_code)

        version = next(
            (int(v) for v, meta in versions.items() if meta["sha256"] == digest), None
        )
        if version is None:
            version = (max(int(v) for v in versions) if versions else 0) + 1
            artifact_path = os.path.join(_artifacts_dir(root, artifacts_dir), f"pipeline_v{version}.py")
            if os.path.exists(artifact_path):
                raise RuntimeError(
                    f"immutability violation: {artifact_path} exists but has no manifest entry"
                )
            _atomic_write(artifact_path, candidate_code)
            versions[str(version)] = {
                "sha256": digest,
                "promoted_at_utc": _utc_now(),
                "reason": reason,
            }

        manifest["live_version"] = version
        manifest.setdefault("history", []).append(
            {
                "event": "promote",
                "version": version,
                "sha256": digest,
                "at_utc": _utc_now(),
                "reason": reason,
            }
        )
        _save_manifest(root, manifest, artifacts_dir)
    # Hooks fire after the lock is released (listeners may themselves touch
    # registry/vault state and must not run inside the write critical section).
    _notify_change()
    return version


def rollback(
    to_version: int | None = None,
    root: str = ".",
    artifacts_dir: str = ARTIFACTS_DIR,
) -> bool:
    """Atomically restore the live artifact to `to_version` (default: the
    version created just before the currently live one). Returns False when
    the target does not exist or there is no previous version."""
    lock_path = os.path.join(_artifacts_dir(root, artifacts_dir), ".lock")
    with file_lock(lock_path):
        manifest = _load_manifest(root, artifacts_dir)
        versions: dict = manifest["versions"]
        live = manifest.get("live_version")
        if not versions:
            return False

        if to_version is None:
            if live is None:
                return False
            lower = [int(v) for v in versions if int(v) < live]
            if not lower:
                return False
            to_version = max(lower)

        if str(to_version) not in versions:
            return False

        artifact_path = os.path.join(_artifacts_dir(root, artifacts_dir), f"pipeline_v{to_version}.py")
        with open(artifact_path, encoding="utf-8") as f:
            code = f.read()
        if sha256_of(code) != versions[str(to_version)]["sha256"]:
            raise RuntimeError(f"integrity violation: {artifact_path} hash mismatch")

        manifest["live_version"] = to_version
        manifest.setdefault("history", []).append(
            {
                "event": "rollback",
                "version": to_version,
                "sha256": versions[str(to_version)]["sha256"],
                "at_utc": _utc_now(),
                "reason": "rollback",
            }
        )
        _save_manifest(root, manifest, artifacts_dir)
    _notify_change()
    return True
