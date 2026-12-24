"""Opt-in, deterministic cache prune for ``hermes phonon install|restart``.

Runs only when ``prune_caches`` is true (default off). Single target:

- Blend cache (``~/.cache/hermes/phonon-blends/``): ``blend-*.safetensors``
  files older than ``prune_caches_max_age_days`` by mtime. Stale blends
  recompute on next use.

The HF hub cache is deliberately NOT pruned: the earlier
``scan_cache_dir``-based attempt iterated ``repo.snapshots`` /
``last_accessed_time``, attributes the real API does not expose (it
exposes ``repo.revisions`` and repo-level ``last_accessed``), so it
silently did nothing. Prune only while the daemon is not healthy
(install/restart prune before start), so the loaded engine's weights
are never touched. The venv and the cache root itself are never
deleted.

Deletion is per-file only, validated to stay directly under the
cache root. Every removal is reported with path + bytes freed.
"""
from __future__ import annotations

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


def prune_caches(*, enabled: bool, max_age_days: int = DEFAULT_MAX_AGE_DAYS,
                 blend_cache_dir: Path = BLEND_CACHE_DIR,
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
    return report
