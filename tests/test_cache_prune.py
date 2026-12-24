import os
import types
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


def _snap(path, accessed_days, size=100):
    return types.SimpleNamespace(snapshot_path=path, last_accessed_time=NOW - accessed_days * DAY,
                                 size_on_disk=size)


def _info(*snaps, repo_id="gradium/phonon-31m-en"):
    return types.SimpleNamespace(repos=[types.SimpleNamespace(repo_id=repo_id, snapshots=list(snaps))])


def _multi_info(*repos):
    return types.SimpleNamespace(repos=list(repos))


def _repo(repo_id, *snaps):
    return types.SimpleNamespace(repo_id=repo_id, snapshots=list(snaps))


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


def test_hf_prunes_stale_snapshot_keeps_recent(tmp_path):
    stale = tmp_path / "snap-stale"; stale.mkdir(); (stale / "f").write_text("x")
    recent = tmp_path / "snap-recent"; recent.mkdir()
    r = cp.prune_hf_cache(_info(_snap(stale, 40, 500), _snap(recent, 2, 200)), tmp_path, 30, now=NOW)
    assert not stale.exists() and recent.exists()
    assert r.removed == [(str(stale), 500)]


def test_hf_never_deletes_outside_root(tmp_path):
    outside = tmp_path.parent / "outside-snap"; outside.mkdir(exist_ok=True)
    r = cp.prune_hf_cache(_info(_snap(outside, 40)), tmp_path, 30, now=NOW)
    assert outside.exists() and r.removed == []


def test_hf_dict_scan_result_supported(tmp_path):
    stale = tmp_path / "snap-d"; stale.mkdir()
    info = {"repos": [{"repo_id": "gradium/phonon-voices", "snapshots": [{"snapshot_path": str(stale), "last_accessed_time": NOW - 40 * DAY, "size_on_disk": 7}]}]}
    r = cp.prune_hf_cache(info, tmp_path, 30, now=NOW)
    assert not stale.exists() and r.bytes_freed == 7


def test_hf_only_phonon_owned_repos_pruned(tmp_path):
    unrelated = tmp_path / "snap-whisper"; unrelated.mkdir()
    phonon = tmp_path / "snap-phonon"; phonon.mkdir()
    non_phonon_gradium = tmp_path / "snap-other"; non_phonon_gradium.mkdir()
    info = _multi_info(
        _repo("openai/whisper-large-v3", _snap(unrelated, 40, 999)),
        _repo("gradium/phonon-40m-en", _snap(phonon, 40, 42)),
        _repo("gradium/other-model", _snap(non_phonon_gradium, 40, 999)),
    )
    r = cp.prune_hf_cache(info, tmp_path, 30, now=NOW)
    assert unrelated.exists() and non_phonon_gradium.exists() and not phonon.exists()
    assert r.removed == [(str(phonon), 42)]


def test_disabled_prune_does_nothing(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=False, blend_cache_dir=tmp_path, now=NOW)
    assert old.exists() and r.skipped


def test_healthy_daemon_skips_prune(tmp_path):
    old = _blend(tmp_path, "blend-old.safetensors", 99)
    r = cp.prune_caches(enabled=True, blend_cache_dir=tmp_path, now=NOW,
                        health_check=lambda: {"ok": True})
    assert old.exists() and "healthy" in r.skipped


def test_prune_caches_combines_blend_and_hf(tmp_path):
    blends = tmp_path / "blends"; blends.mkdir()
    old = _blend(blends, "blend-old.safetensors", 31)
    hub = tmp_path / "hub"; snap = hub / "snap"; snap.mkdir(parents=True)
    r = cp.prune_caches(enabled=True, blend_cache_dir=blends, hub_cache_root=hub, now=NOW,
                        scanner=lambda root: _info(_snap(snap, 45, 42)))
    assert not old.exists() and not snap.exists() and r.bytes_freed == 52


def test_bad_max_age_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        cp.prune_caches(enabled=True, max_age_days=0, blend_cache_dir=tmp_path, now=NOW)


def test_prune_settings_defaults_and_parsing():
    assert cli.prune_settings(lambda k, d=None: d) == (False, 30)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": True, "prune_caches_max_age_days": "7"}[k]) == (True, 7)
    assert cli.prune_settings(lambda k, d=None: {"prune_caches": "true", "prune_caches_max_age_days": -3}[k]) == (True, 30)
