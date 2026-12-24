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


def _snap(hub, repo, rev, age_days, ref=None):
    d = hub / repo / "snapshots" / rev; d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"x" * 5)
    if ref:
        refs = hub / repo / "refs"; refs.mkdir(exist_ok=True)
        (refs / "main").write_text(rev)
    t = NOW - age_days * DAY
    os.utime(d, (t, t))  # snapshot-dir mtime = staleness proxy (CachedRevisionInfo.last_modified)
    return d


def test_hub_prune_scoped_to_phonon_repos(tmp_path):
    """Unrelated stale repos survive untouched; stale non-current Phonon
    revision pruned; current (refs/main) and fresh revisions retained.
    Fixture mirrors real HF layout: snapshots/<commit_hash>/ + refs/<name>."""
    hub = tmp_path / "hub"
    _snap(hub, "models--openai--whisper", "stale1", 99)
    _snap(hub, "models--gradium--phonon-31m-en", "stale1", 99)
    _snap(hub, "models--gradium--phonon-31m-en", "current1", 99, ref=True)
    _snap(hub, "models--gradium--phonon-31m-en", "fresh1", 1)
    blends = tmp_path / "blends"; blends.mkdir()
    r = cp.prune_caches(enabled=True, blend_cache_dir=blends, hub_cache_root=hub, now=NOW)
    assert (hub / "models--openai--whisper" / "snapshots" / "stale1" / "model.safetensors").exists()
    assert not (hub / "models--gradium--phonon-31m-en" / "snapshots" / "stale1").exists()
    assert (hub / "models--gradium--phonon-31m-en" / "snapshots" / "current1").exists()
    assert (hub / "models--gradium--phonon-31m-en" / "snapshots" / "fresh1").exists()
    assert r.hub_removed == [(str(hub / "models--gradium--phonon-31m-en" / "snapshots" / "stale1"), 1)]
    assert r.bytes_freed == 0  # hub removals claim links dropped, not bytes
    assert "links dropped" in r.lines()[0]


def test_hub_prune_missing_root_is_noop(tmp_path):
    r = cp.prune_hub_cache(tmp_path / "nope", 30, now=NOW)
    assert r.hub_removed == [] and r.skipped


def test_disabled_prune_does_nothing(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=False, blend_cache_dir=tmp_path, now=NOW)
    assert old.exists() and r.skipped


def test_healthy_daemon_skips_prune(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=True, blend_cache_dir=tmp_path, hub_cache_root=tmp_path/"hub", now=NOW,
                        health_check=lambda: {"ok": True})
    assert old.exists() and "healthy" in r.skipped


def test_prune_caches_blend_only(tmp_path):
    blends = tmp_path / "blends"; blends.mkdir()
    old = _blend(blends, "blend-old.safetensors", 31)
    fresh = _blend(blends, "blend-fresh.safetensors", 1)
    r = cp.prune_caches(enabled=True, blend_cache_dir=blends, hub_cache_root=tmp_path/"hub", now=NOW)
    assert not old.exists() and fresh.exists() and r.bytes_freed == 10


def test_bad_max_age_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        cp.prune_caches(enabled=True, max_age_days=0, blend_cache_dir=tmp_path, now=NOW)


def test_prune_settings_defaults_and_parsing():
    assert cli.prune_settings(lambda k, d=None: d) == (False, 30)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": True, "prune_caches_max_age_days": "7"}[k]) == (True, 7)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": "true", "prune_caches_max_age_days": -3}[k]) == (True, 30)
