"""Opt-in, deterministic cache prune for ``hermes phonon install|restart``.

Runs only when ``prune_caches`` is true (default off). Targets:

- Blend cache (``~/.cache/hermes/phonon-blends/``): ``blend-*.safetensors``
  files older than ``prune_caches_max_age_days`` by mtime. Stale blends
  recompute on next use.
- HF hub cache, scoped to plugin-owned repos only: top-level dirs under
  the hub root matching ``models--gradium--phonon-*``. Only non-current
  snapshot dirs (not referenced by any ``refs/*`` file) older than the
  max age by snapshot-dir mtime are removed. ``scan_cache_dir`` in
  huggingface_hub 2.8.0 takes only a root and walks the whole shared
  hub, so the walk here enumerates hub-root children only and descends
  solely into matched Phonon repo dirs — unrelated repos are
  structurally unreachable, not filtered after a full walk.

Prune only while the daemon is not healthy (install/restart prune
before start), so the loaded engine's weights are never touched. The
venv and the cache roots themselves are never deleted.

Deletion is per-file / per-snapshot-dir only, validated to stay under
the relevant root. Blend removals report path + bytes. Hub snapshot
removals report the snapshot path and file/link count dropped: a
snapshot entry is usually a hardlink to a blob, so blob bytes are
freed only when the last link goes — hub removals do not claim bytes
freed.
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

DEFAULT_MAX_AGE_DAYS = 30
BLEND_CACHE_DIR = Path.home() / ".cache" / "hermes" / "phonon-blends"
PHONON_REPO_GLOB = "models--gradium--phonon-*"


def default_hub_root() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


@dataclass
class PruneReport:
    removed: list = field(default_factory=list)  # blend: list[tuple[str, int]] (path, bytes)
    hub_removed: list = field(default_factory=list)  # hub: list[tuple[str, int]] (snapshot path, links dropped)
    skipped: str = ""

    @property
    def bytes_freed(self) -> int:
        return sum(b for _, b in self.removed)

    def lines(self) -> list[str]:
        out = [f"prune: removed {p} ({b} bytes)" for p, b in self.removed]
        out += [f"prune: removed hub snapshot {p} ({n} links dropped; blob bytes freed only when last link goes)"
                for p, n in self.hub_removed]
        out.append(f"prune: freed {self.bytes_freed} bytes ({len(self.removed)} blend entries, "
                   f"{len(self.hub_removed)} hub snapshots)")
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


def _current_revisions(repo_dir: Path) -> set[str]:
    """Revision hashes referenced by refs/* (the real HF cache layout)."""
    current: set[str] = set()
    refs = repo_dir / "refs"
    if refs.is_dir():
        for ref in sorted(refs.iterdir()):
            if ref.is_file():
                try:
                    current.add(ref.read_text().strip())
                except OSError:
                    pass
    return current


def prune_hub_cache(hub_root: Path, max_age_days: int, now: Optional[float] = None) -> PruneReport:
    report = PruneReport()
    if not hub_root.is_dir():
        report.skipped = f"hub cache missing: {hub_root}"
        return report
    root = hub_root.resolve()
    cutoff = _age_cutoff(max_age_days, time.time() if now is None else now)
    # One level only: matched repo dirs. Never descend into other repos.
    for repo_dir in sorted(hub_root.glob(PHONON_REPO_GLOB)):
        if not repo_dir.is_dir():
            continue
        if repo_dir.resolve().parent != root:
            continue
        snapshots = repo_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        snap_root = snapshots.resolve()
        current = _current_revisions(repo_dir)
        for snap in sorted(snapshots.iterdir()):
            if not snap.is_dir() or snap.name in current:
                continue
            if snap.resolve().parent != snap_root:
                continue
            try:
                if snap.stat().st_mtime >= cutoff:
                    continue
            except OSError:
                continue
            links = sum(1 for _ in snap.rglob("*") if _.is_file() or _.is_symlink())
            shutil.rmtree(snap)
            report.hub_removed.append((str(snap), links))
    return report


def prune_caches(*, enabled: bool, max_age_days: int = DEFAULT_MAX_AGE_DAYS,
                 blend_cache_dir: Path = BLEND_CACHE_DIR,
                 hub_cache_root: Optional[Path] = None,
                 health_check: Callable[[], object] = lambda: None,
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
    if blend.skipped:
        report.skipped = blend.skipped
    hub = prune_hub_cache(hub_cache_root if hub_cache_root is not None else default_hub_root(),
                          max_age_days, now=now)
    report.hub_removed.extend(hub.hub_removed)
    if not report.skipped and hub.skipped:
        report.skipped = hub.skipped
    return report
