import os
from pathlib import Path

from phonon_tts import cache_prune as cp
from phonon_tts import phonon_cli as cli

NOW = 1_700_000_000.0
DAY = 86400


def _blend(d, name, age_days, size=10):
    p = d / name
    p.write_bytes(b"x" * size)
    os.utime(p, (NOW - age_days * DAY, NOW - age_days * DAY))
    return p


def test_blend_prunes_only_stale_blend_files(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 31)
    fresh = _blend(tmp_path, "blend-fresh.safetensors", 1)
    other = _blend(tmp_path, "other.safetensors", 99)
    r = cp.prune_blend_cache(tmp_path, 30, now=NOW)
    assert not old.exists() and fresh.exists() and other.exists()
    assert r.removed == [(str(old), 10)] and r.bytes_freed == 10


def test_blend_missing_dir_is_noop(tmp_path):
    r = cp.prune_blend_cache(tmp_path / "nope", 30, now=NOW)
    assert r.removed == [] and r.skipped


def test_prune_caches_blend_only_leaves_hub_untouched(tmp_path):
    """Regression: no HF hub pruning exists anymore (old scan_cache_dir
    code used non-existent repo.snapshots/last_accessed_time and silently
    did nothing). prune_caches must only touch the blend cache, never
    any hub-like directory, regardless of age."""
    import inspect
    assert "scanner" not in inspect.signature(cp.prune_caches).parameters
    assert "hub_cache_root" not in inspect.signature(cp.prune_caches).parameters
    blends = tmp_path / "blends"; blends.mkdir()
    old = _blend(blends, "blend-old.safetensors", 99)
    hub = tmp_path / "hub" / "models--openai--whisper" / "snapshots" / "abc"; hub.mkdir(parents=True)
    (hub / "model.bin").write_bytes(b"x" * 5)
    r = cp.prune_caches(enabled=True, blend_cache_dir=blends, now=NOW)
    assert not old.exists() and (hub / "model.bin").exists()
    assert r.removed == [(str(old), 10)]


def test_disabled_prune_does_nothing(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=False, blend_cache_dir=tmp_path, now=NOW)
    assert old.exists() and r.skipped


def test_healthy_daemon_skips_prune(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=True, blend_cache_dir=tmp_path, now=NOW,
                        health_check=lambda: {"ok": True})
    assert old.exists() and "healthy" in r.skipped


def test_prune_caches_blend_only(tmp_path):
    blends = tmp_path / "blends"; blends.mkdir()
    old = _blend(blends, "blend-old.safetensors", 31)
    fresh = _blend(blends, "blend-fresh.safetensors", 1)
    r = cp.prune_caches(enabled=True, blend_cache_dir=blends, now=NOW)
    assert not old.exists() and fresh.exists() and r.bytes_freed == 10


def test_bad_max_age_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        cp.prune_caches(enabled=True, max_age_days=0, blend_cache_dir=tmp_path, now=NOW)


def test_prune_settings_defaults_and_parsing():
    assert cli.prune_settings(lambda k, d=None: d) == (False, 30)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": True, "prune_caches_max_age_days": "7"}[k]) == (True, 7)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": "true", "prune_caches_max_age_days": -3}[k]) == (True, 30)
