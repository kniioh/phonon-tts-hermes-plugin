"""Opt-in, deterministic cache prune for ``hermes phonon install|restart``.

Runs only when ``prune_caches`` is true (default off). Two targets:

- Blend cache (``~/.cache/hermes/phonon-blends/``): ``blend-*.safetensors``
  files older than ``prune_caches_max_age_days`` by mtime. Stale blends
  recompute on next use.
- HF hub cache: via ``huggingface_hub.scan_cache_dir`` — snapshot folders
  of Phonon-owned repos only (``gradium/phonon-*``) not accessed within
  the max age. Unrelated repos in the shared hub cache are always
  retained. Only pruned when the daemon is not healthy (install/restart
  prune before start), so the loaded engine's weights are never touched.
  The venv and the cache root itself are never deleted. Reported
  ``size_on_disk`` may overstate bytes actually freed when blobs are
  shared with retained snapshots.

Deletion is per-file / per-snapshot-folder only, validated to stay under
the cache root. Every removal is reported with path + bytes freed.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

DEFAULT_MAX_AGE_DAYS = 30
BLEND_CACHE_DIR = Path.home() / ".cache" / "hermes" / "phonon-blends"


@dataclass
class PruneReport:
    removed: list = field(default_factory=list)  # list[tuple[str, int]] (path, bytes)
    skipped: str = ""  # reason when nothing was pruned

    @property
    def bytes_freed(self) -> int:
        return sum(b for _, b in self.removed)

    def lines(self) -> list[str]:
        out = [f"prune: removed {p} ({b} bytes)" for p, b in self.removed]
        out.append(f"prune: freed {self.bytes_freed} bytes ({len(self.removed)} entries)")
        return out


def _age_cutoff(max_age_days: int, now: float) -> float:
    return now - max_age_days * 86400


def prune_blend_cache(cache_dir: Path, max_age_days: int, now: Optional[float] = None) -> PruneReport:
    report = PruneReport()
    if not cache_dir.is_dir():
        report.skipped = f"blend cache missing: {cache_dir}"
        return report
    root = cache_dir.resolve()
    cutoff = _age_cutoff(max_age_days, time.time() if now is None else now)
    for path in sorted(cache_dir.glob("blend-*.safetensors")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved.parent != root:
            continue
        st = path.stat()
        if st.st_mtime < cutoff:
            path.unlink()
            report.removed.append((str(path), st.st_size))
    return report


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _snapshot_path(snapshot) -> Optional[Path]:
    for key in ("snapshot_path", "folder_path", "path"):
        value = _get(snapshot, key)
        if value:
            return Path(value)
    return None


def _is_phonon_owned_repo(repo_id) -> bool:
    return isinstance(repo_id, str) and repo_id.startswith("gradium/phonon-")


def _repo_entries(info):
    """Yield (repo_id, repo) pairs, handling dict- or list-shaped scans."""
    repos = _get(info, "repos", []) or []
    if isinstance(repos, dict):
        for repo_id, repo in repos.items():
            yield repo_id, repo
        return
    for repo in repos:
        yield _get(repo, "repo_id") or _get(repo, "id"), repo


def prune_hf_cache(info, hub_cache_root: Path, max_age_days: int, now: Optional[float] = None,
                   remover: Callable[[Path], None] = shutil.rmtree) -> PruneReport:
    """Prune stale snapshots of Phonon-owned repos from a ``scan_cache_dir`` result."""
    report = PruneReport()
    root = hub_cache_root.resolve()
    cutoff = _age_cutoff(max_age_days, time.time() if now is None else now)
    for repo_id, repo in _repo_entries(info):
        if not _is_phonon_owned_repo(repo_id):
            continue  # shared hub cache: never prune unrelated repos
        for snapshot in _get(repo, "snapshots", []) or []:
            accessed = _get(snapshot, "last_accessed_time")
            if accessed is None or accessed >= cutoff:
                continue
            path = _snapshot_path(snapshot)
            if path is None or not path.resolve().is_relative_to(root):
                continue  # never delete outside the hub cache root
            if not path.is_dir():
                continue
            remover(path)
            report.removed.append((str(path), int(_get(snapshot, "size_on_disk", 0) or 0)))
    return report


def default_hub_cache_root() -> Path:
    import os
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def scan_hf_cache(hub_cache_root: Path):
    from huggingface_hub import scan_cache_dir  # lazy: daemon venv only
    return scan_cache_dir(hub_cache_root)


def prune_caches(*, enabled: bool, max_age_days: int = DEFAULT_MAX_AGE_DAYS,
                 blend_cache_dir: Path = BLEND_CACHE_DIR,
                 hub_cache_root: Optional[Path] = None,
                 health_check: Callable[[], object] = lambda: None,
                 scanner: Callable[[Path], object] = scan_hf_cache,
                 now: Optional[float] = None) -> PruneReport:
    report = PruneReport()
    if not enabled:
        report.skipped = "prune_caches is off"
        return report
    if max_age_days <= 0:
        raise ValueError("prune_caches_max_age_days must be > 0")
    if health_check():
        report.skipped = "daemon healthy; skipping prune (prune only while stopped)"
        return report
    blend = prune_blend_cache(blend_cache_dir, max_age_days, now=now)
    report.removed.extend(blend.removed)
    root = hub_cache_root or default_hub_cache_root()
    if root.is_dir():
        hf = prune_hf_cache(scanner(root), root, max_age_days, now=now)
        report.removed.extend(hf.removed)
    return report
