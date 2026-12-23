"""Unit tests for phonon-tts: settings resolution/precedence, rewrites forwarding, voice
resolution, model aliases, speed mapping, gated-error mapping, catalog parsing, synthesize
provider behavior (mocked — no live ptts, no network)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from phonon_tts import phonon_provider as pp


def make_provider(**settings):
    return pp.PhononTTSProvider(lambda key, default=None: settings.get(key, default))


def flag_value(kwargs, flag):
    return kwargs.get(flag)


def has_pair(kwargs, flag, value):
    return kwargs.get(flag) == value


def _sk(prov, **kw):
    return prov.synth_kwargs(**kw)


# ---- settings resolution / precedence -------------------------------------------------------

def test_defaults_build_expected_ctor():
    ctor, kwargs = _sk(make_provider())
    assert ctor["model"] == pp.DEFAULT_MODEL
    assert kwargs["voice"] == "default"
    assert ctor["lang"] == "en"
    assert ctor["rewrites"] == "all"          # our default, not ptts' `default`
    assert kwargs["temperature"] == 0.3
    assert ctor["quant"] == "q8"
    for off in ("seed", "cfg_coef", "conditions", "device", "voice_catalog"):
        assert off not in kwargs and off not in ctor


def test_settings_then_per_call_precedence():
    prov = make_provider(checkpoint="40m-en", voice="Zoey", temperature=0.7, seed=7, threads=2,
                         device="cpu", quant="none", cfg_coef=1.5)
    ctor, kwargs = _sk(prov)
    assert ctor["model"] == "hf://gradium/phonon-40m-en"   # alias expanded
    assert kwargs["voice"] == "Zoey"
    assert kwargs["temperature"] == 0.7
    assert kwargs["seed"] == 7
    assert ctor["device"] == "cpu"
    assert "cfg_coef" not in kwargs  # catalog voice Zoey: non-1.0 cfg needs source audio, dropped
    _, path_kwargs = _sk(make_provider(voice="/tmp/voice.wav", cfg_coef=1.5))
    assert path_kwargs["cfg_coef"] == 1.5
    assert "quant" not in ctor                                    # quant: none -> omitted
    over_ctor, over = _sk(prov, voice="Harper", model="31m-en")
    assert over["voice"] == "Harpar" if False else over["voice"] == "Harper"  # per-call wins
    assert over_ctor["model"] == "hf://gradium/phonon-31m-en"   # per-call wins


def test_model_alias_resolution_and_passthrough():
    assert pp.resolve_model(None) == "hf://gradium/phonon-31m-en"
    assert pp.resolve_model("40m-multilingual") == "hf://gradium/phonon-40m-multilingual"
    assert pp.resolve_model("hf://gradium/phonon-31m-en@abc123") == "hf://gradium/phonon-31m-en@abc123"
    assert pp.resolve_model("/opt/models/mysite") == "/opt/models/mysite"
    with pytest.raises(pp.PhononError, match="unknown Phonon model"):
        pp.resolve_model("phonon-9000")


def test_lang_from_model_name():
    assert pp.auto_lang("hf://gradium/phonon-40m-fr", None) == "fr"
    assert pp.auto_lang("hf://gradium/phonon-40m-multilingual", None) == "en"
    assert pp.auto_lang("hf://gradium/phonon-31m-en@deadbeef", None) == "en"
    assert pp.auto_lang("hf://gradium/phonon-40m-de", "none") == "none"  # explicit wins
    # A configured model flows all the way through to the lang constructor kwarg.
    assert _sk(make_provider(checkpoint="40m-pt"))[0]["lang"] == "pt"


# ---- rewrites forwarding ----------------------------------------------------------------------

def test_rewrites_default_is_all_and_forwarded():
    assert _sk(make_provider())[0]["rewrites"] == "all"


def test_rewrites_setting_forwarded():
    for value in ("default", "none", "numbers,times,dates"):
        assert _sk(make_provider(rewrites=value))[0]["rewrites"] == value


def test_rewrites_invalid_rejected():
    with pytest.raises(pp.PhononError, match="invalid Phonon rewrites"):
        _sk(make_provider(rewrites="all; rm -rf /"))


# ---- voice resolution ---------------------------------------------------------------------------

CATALOG = [{"id": "Zoey", "display": "Zoey", "language": "en", "voice_id": "NbpkqMVS3CJeq2j8"},
           {"id": "Harper", "display": "Harper", "language": "en", "voice_id": "4SZHfMpw-p46Ywgs"}]


def catalog_provider(catalog, **settings):
    prov = make_provider(**settings)
    prov.list_voices = lambda: catalog  # no live ptts call in unit tests
    return prov


def test_voice_default_and_unknown():
    assert catalog_provider(CATALOG)._voice(None) == "default"
    with pytest.raises(pp.PhononError, match="unknown Phonon voice 'Nobody'"):
        catalog_provider(CATALOG)._voice("Nobody")


def test_voice_accepts_catalog_name_id_path_and_passes_when_catalog_empty():
    assert catalog_provider(CATALOG)._voice("Zoey") == "Zoey"
    assert catalog_provider(CATALOG)._voice("4SZHfMpw-p46Ywgs") == "4SZHfMpw-p46Ywgs"
    assert catalog_provider(CATALOG)._voice("/voices/mine.safetensors") == "/voices/mine.safetensors"
    assert catalog_provider(CATALOG)._voice("/tmp/voice.wav") == "/tmp/voice.wav"
    assert catalog_provider([], )._voice("Whatever") == "Whatever"  # catalog down -> ptts decides


# ---- speed mapping ---------------------------------------------------------------------------------

def test_speed_maps_to_duration_delta_sign_and_clamp():
    assert pp.duration_delta(None) is None
    assert pp.duration_delta(1.0) is None
    assert pp.duration_delta(1.5) == pytest.approx(-0.333)   # faster -> shorter -> negative
    assert pp.duration_delta(0.5) == pytest.approx(1.0)      # slower -> longer -> positive
    assert pp.duration_delta(0.1) == 2.0                     # clamped
    assert pp.duration_delta(99.0) == -0.5                   # clamped
    assert pp.duration_delta(0) is None
    assert _sk(make_provider(), speed=1.5)[0]["conditions"] == {"duration_delta": pytest.approx(-0.333)}


def test_settings_speed_resolves_and_defaults_to_no_flag():
    assert make_provider()._speed() == 1.0
    assert "conditions" not in _sk(make_provider())[0]
    assert _sk(make_provider(speed=1.5))[0]["conditions"] == {"duration_delta": pytest.approx(-0.333)}


def test_per_call_speed_wins_over_settings_speed():
    assert _sk(make_provider(speed=1.5), speed=0.5)[0]["conditions"] == {"duration_delta": 1.0}
    assert "conditions" not in _sk(make_provider(speed=1.5), speed=1.0)[0]


def test_bad_settings_speed_falls_back_to_1_0():
    for bad in (0, -1.0, "fast", None):
        assert make_provider(speed=bad)._speed() == 1.0
        assert "conditions" not in _sk(make_provider(speed=bad))[0]


# ---- synthesize (mocked ptts.TTS) -----------------------------------------------------------------

class FakeTTS:
    def __init__(self, fail=False):
        self.fail = fail
    def set_conditions(self, conditions):
        pass
    def synth(self, text, **kwargs):
        if self.fail:
            raise RuntimeError("boom")
        import numpy as np
        return np.full(2400, 0.1, dtype=np.float32)


def install_fake_tts(monkeypatch, fail=False):
    monkeypatch.setattr(pp.PhononTTSProvider, "_tts", lambda self, ctor: FakeTTS(fail))


def test_synthesize_writes_wav_and_forces_extension(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    install_fake_tts(monkeypatch)
    written = prov.synthesize("Hello world", str(tmp_path / "reply.mp3"), voice="Zoey")
    assert written == str(tmp_path / "reply.wav")
    assert Path(written).stat().st_size > 44


def test_synthesize_api_failure_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    install_fake_tts(monkeypatch, fail=True)
    with pytest.raises(pp.PhononError, match="synth failed"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


def test_is_available_is_import_only():
    assert make_provider().is_available() is True


def test_list_voices_uses_catalog_voices(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("ptts")
    fake.DEFAULT_VOICE_CATALOG = "hf://gradium/phonon-voices@abc"
    fake.catalog_voices = lambda **kw: [{"name": "Zoey", "voice_id": "NbpkqMVS3CJeq2j8",
                                         "language": "en", "description": "x"}]
    monkeypatch.setitem(sys.modules, "ptts", fake)
    prov = make_provider()
    assert prov.list_voices()[0]["id"] == "Zoey"
    assert prov.list_voices() is prov.list_voices()  # cached


# ---- blend ---------------------------------------------------------------------

def test_blend_averages_and_caches(tmp_path):
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from phonon_tts.blend import blend_voices
    a = tmp_path / "a.safetensors"; b = tmp_path / "b.safetensors"
    save_file({"speaker_wavs": np.full((1, 512, 125), 1.0, dtype=np.float32)}, str(a))
    save_file({"speaker_wavs": np.full((1, 512, 125), 3.0, dtype=np.float32)}, str(b))
    out = blend_voices([{"voice": str(a), "weight": 0.7}, {"voice": str(b), "weight": 0.3}],
                       cache_dir=tmp_path / "cache")
    assert np.allclose(load_file(str(out))["speaker_wavs"], 1.6)
    assert blend_voices([{"voice": str(a), "weight": 0.7}, {"voice": str(b), "weight": 0.3}],
                        cache_dir=tmp_path / "cache") == out
    assert blend_voices([{"voice": str(a), "weight": 0.5}, {"voice": str(b), "weight": 0.5}],
                        cache_dir=tmp_path / "cache") != out


def test_tts_cache_resets_conditions_on_neutral(monkeypatch):
    import sys, types
    calls = []
    class FakeEngine:
        def __init__(self, *a, **k): pass
        def set_conditions(self, conditions): calls.append(conditions)
        def synth(self, text, **k):
            import numpy as np; return np.zeros(2400, dtype=np.float32)
        def add_voice(self, *a, **k): pass
    fake = types.ModuleType("ptts"); fake.TTS = FakeEngine; fake.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", fake)
    prov = make_provider()
    prov.synthesize("Hi", "/tmp/x.wav", speed=1.5)
    prov.synthesize("Hi", "/tmp/x.wav", speed=1.0)
    assert calls[-1] == {}          # neutral clears the prior delta
    assert any(c.get("duration_delta") for c in calls)   # 1.5x applied


def test_synthesize_gated_error_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    monkeypatch.setattr(pp.PhononTTSProvider, "_tts", lambda self, ctor: _GatedTTS())
    with pytest.raises(pp.PhononError, match="gated on Hugging Face.*accept its terms"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


class _GatedTTS:
    def set_conditions(self, c): pass
    def synth(self, text, **k):
        raise RuntimeError("GatedRepo: not in the authorized list")


def test_catalog_roots_for_local_and_hf(monkeypatch, tmp_path):
    import phonon_tts.blend as blend
    from phonon_tts.blend import catalog_roots_for
    sentinel = tmp_path / "default"
    monkeypatch.setattr(blend, "default_catalog_roots", lambda: [sentinel])
    assert catalog_roots_for("") == [sentinel]
    assert catalog_roots_for(None) == [sentinel]
    (tmp_path / "voices.jsonl").write_text("{}\n")
    assert catalog_roots_for(str(tmp_path)) == [tmp_path]
    assert catalog_roots_for(str(tmp_path / "missing")) == []


def test_parse_voice_string():
    assert pp.parse_voice_string("Brooklyn") == [{"voice": "Brooklyn", "weight": 1.0}]
    assert pp.parse_voice_string("Brooklyn:0.7+Zoey:0.3") == [
        {"voice": "Brooklyn", "weight": 0.7}, {"voice": "Zoey", "weight": 0.3}]
    assert pp.parse_voice_string("Brooklyn+Zoey") == [
        {"voice": "Brooklyn", "weight": 1.0}, {"voice": "Zoey", "weight": 1.0}]


# ---- cold catalogs (mocked HF) ------------------------------------------------------------------

def _mock_hf(monkeypatch, tmp_path):
    """Fake hf_hub_download/HfApi: voices.jsonl in a fake snapshot, embeddings on demand."""
    import phonon_tts.blend as blend
    snap = tmp_path / "snapshots" / "48cc4f312168a83651a71485b58640f09ad4bc36"
    (snap / "voices").mkdir(parents=True)
    (snap / "voices.jsonl").write_text(
        '{"name": "Zoey", "voice_id": "Nbpk", "filename": "voices/Nbpk.safetensors"}\n')
    def fake_download(repo_id, filename, revision, local_files_only=False):
        assert revision in ("48cc4f312168a83651a71485b58640f09ad4bc36", "main", None)
        return snap / filename
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    class Info:
        sha_id = "48cc4f312168a83651a71485b58640f09ad4bc36"
    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", lambda self, repo, revision=None: Info())
    import ptts as _ptts
    monkeypatch.setattr(_ptts, "DEFAULT_VOICE_CATALOG",
                        "hf://gradium/phonon-voices@48cc4f312168a83651a71485b58640f09ad4bc36")
    return blend, snap


def test_cold_default_catalog_uses_ptts_pinned_rev(monkeypatch, tmp_path):
    blend, snap = _mock_hf(monkeypatch, tmp_path)
    assert blend.catalog_roots_for(None) == [snap]
    assert blend.default_catalog_roots() == [snap]


def test_cold_custom_hf_resolves_branch_to_rev_and_downloads_missing(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    blend, snap = _mock_hf(monkeypatch, tmp_path)
    assert blend.catalog_roots_for("hf://gradium/phonon-voices@main") == [snap]
    # embedding file absent in snapshot -> hf_hub_download returns it
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)},
              str(snap / "voices" / "Nbpk.safetensors"))
    assert blend.resolve_voice("Zoey", voice_catalog="hf://gradium/phonon-voices@main") == snap / "voices" / "Nbpk.safetensors"


def test_local_jsonl_file_and_dir_confined(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    from phonon_tts.blend import resolve_voice, catalog_roots_for
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(d / "voices" / "x.safetensors"))
    (d / "voices.jsonl").write_text(
        '{"name": "X", "voice_id": "x1", "filename": "voices/x.safetensors"}\n'
        '{"name": "Evil", "voice_id": "e1", "filename": "../escape.safetensors"}\n')
    assert resolve_voice("X", catalog_roots=[d]) == d / "voices" / "x.safetensors"
    with pytest.raises(Exception):
        resolve_voice("Evil", catalog_roots=[d])
    assert catalog_roots_for(str(d)) == [d]
    assert catalog_roots_for(str(d / "voices.jsonl")) == [d / "voices.jsonl"]
    assert resolve_voice("X", catalog_roots=[d / "voices.jsonl"]) == d / "voices" / "x.safetensors"


def test_blend_content_hash_key_and_atomic_publish(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from phonon_tts.blend import blend_voices
    a = tmp_path / "a.safetensors"
    save_file({"speaker_wavs": np.full((1, 512, 125), 1.0, dtype=np.float32)}, str(a))
    out1 = blend_voices([{"voice": str(a), "weight": 1.0}], cache_dir=tmp_path / "c")
    save_file({"speaker_wavs": np.full((1, 512, 125), 2.0, dtype=np.float32)}, str(a))
    out2 = blend_voices([{"voice": str(a), "weight": 1.0}], cache_dir=tmp_path / "c")
    assert out1 != out2  # content changed -> different key
    assert not list((tmp_path / "c").glob("*.tmp"))


def test_warm_overlap_single_thread(monkeypatch, tmp_path):
    import threading, time
    prov = make_provider()
    entered = threading.Event()
    def fake_synth(text, path, **kw):
        entered.set(); time.sleep(0.05); return path
    monkeypatch.setattr(prov, "synthesize", fake_synth)
    monkeypatch.setattr(prov, "is_available", lambda: True)
    prov.warm(); assert entered.wait(2)
    assert prov._warming is True
    prov.warm()  # second call while warming: no second thread
    time.sleep(0.15)
    assert prov._warming is False


# ---- immutability / local isolation / warm contention ---------------------------------------

def test_moving_ref_uses_single_cached_sha(monkeypatch, tmp_path):
    """Branch moves A->B after cache probe: metadata+embeddings stay at A."""
    import numpy as np
    from safetensors.numpy import save_file
    import phonon_tts.blend as blend
    sha_a, sha_b = "a" * 40, "b" * 40
    snap_a = tmp_path / "snapshots" / sha_a
    (snap_a / "voices").mkdir(parents=True)
    (snap_a / "voices.jsonl").write_text(
        '{"name": "Zoey", "voice_id": "Nbpk", "filename": "voices/Nbpk.safetensors"}\n')
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)},
              str(snap_a / "voices" / "Nbpk.safetensors"))
    calls = []
    def fake_download(repo_id, filename, revision, local_files_only=False):
        calls.append((filename, revision, local_files_only))
        if local_files_only:
            return snap_a / filename  # cached main -> sha_a
        assert revision == sha_a, f"embedding fetched at moving rev {revision!r}"
        return snap_a / filename
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    class Info:  # network would now report B; cache probe must win
        sha_id = sha_b
    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", lambda self, repo, revision=None: Info())
    assert blend.resolve_voice("Zoey", voice_catalog="hf://owner/repo@main") == snap_a / "voices" / "Nbpk.safetensors"
    assert all(rev == sha_a or rev == 'main' for _, rev, _ in calls)  # probe may use 'main'; downloads use sha_a

def test_local_missing_and_direct_only_make_no_hub_call(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    from phonon_tts.blend import resolve_voice, blend_voices
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    (d / "voices.jsonl").write_text(
        '{"name": "Ghost", "voice_id": "g1", "filename": "voices/ghost.safetensors"}\n')
    a = tmp_path / "a.safetensors"
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(a))
    hub_calls = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda *a, **k: hub_calls.append((a, k)) or (_ for _ in ()).throw(AssertionError("Hub called")))
    with pytest.raises(Exception, match="Ghost"):
        resolve_voice("Ghost", voice_catalog=str(d))
    out = blend_voices([{"voice": str(a), "weight": 1.0}], cache_dir=tmp_path / "c",
                       voice_catalog=str(tmp_path / "missing"))
    assert out.is_file() and hub_calls == []

def test_local_symlink_escape_rejected(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    from phonon_tts.blend import resolve_voice
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    outside = tmp_path / "outside.safetensors"
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(outside))
    (d / "voices" / "link.safetensors").symlink_to(outside)
    (d / "voices.jsonl").write_text(
        '{"name": "Link", "voice_id": "l1", "filename": "voices/link.safetensors"}\n')
    with pytest.raises(Exception, match="Link"):
        resolve_voice("Link", catalog_roots=[d])

def test_warm_three_callers_start_once(monkeypatch):
    import threading
    prov = make_provider()
    entered, release = threading.Event(), threading.Event()
    starts = []
    def fake_synth(text, path, **kw):
        starts.append(1); entered.set(); release.wait(2); return path
    monkeypatch.setattr(prov, "synthesize", fake_synth)
    monkeypatch.setattr(prov, "is_available", lambda: True)
    threads = [threading.Thread(target=prov.warm) for _ in range(3)]
    for t in threads: t.start()
    assert entered.wait(2)
    for t in threads: t.join(2)
    release.set()
    import time; time.sleep(0.1)
    assert len(starts) == 1


def test_public_synthesis_moving_ref_stays_at_metadata_sha(monkeypatch, tmp_path):
    """Real cached ref moves A->B after metadata probe; public synthesize()
    must still fetch embeddings at A and pass hf://repo@A to TTS."""
    import numpy as np
    from safetensors.numpy import save_file
    sha_a, sha_b = "a" * 40, "b" * 40
    snap_a = tmp_path / "snapshots" / sha_a
    (snap_a / "voices").mkdir(parents=True)
    (snap_a / "voices.jsonl").write_text(
        '{"name": "One", "voice_id": "one1", "filename": "voices/one.safetensors"}\n'
        '{"name": "Two", "voice_id": "two2", "filename": "voices/two.safetensors"}\n')
    moved = {"v": False}
    def fake_download(repo_id, filename, revision, local_files_only=False):
        if local_files_only:
            return snap_a / filename
        assert revision == sha_a, f"download at {revision}"
        if filename.endswith(".safetensors"):
            # Materialize the missing embedding at A only (never at B).
            dest = snap_a / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                save_file({"speaker_wavs": np.full((1, 512, 125), 1.0, dtype=np.float32)}, str(dest))
            moved["v"] = True  # ref now points at B for any later resolution
        return snap_a / filename
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    class Info: sha_id = sha_b
    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", lambda self, repo, revision=None: Info())
    seen = {}
    class FakeEngine:
        def __init__(self, model, **kw): seen.update(kw)
        def set_conditions(self, c): pass
        def add_voice(self, *a, **k): pass
        def synth(self, text, **k):
            return np.full(2400, 0.1, dtype=np.float32)
    import sys, types
    fake = types.ModuleType("ptts"); fake.TTS = FakeEngine; fake.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", fake)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="One:0.5+Two:0.5")
    assert seen["voice_catalog"] == f"hf://owner/repo@{sha_a}"
    assert Path(out).stat().st_size > 44

def test_failed_pin_is_fatal_for_synthesis(monkeypatch, tmp_path):
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    class Info: sha_id = "b" * 40
    def boom(self, repo, revision=None): raise RuntimeError("offline")
    monkeypatch.setattr("huggingface_hub.HfApi.repo_info", boom)
    calls = []
    prov = make_provider(voice_catalog="hf://owner/repo@main")
    monkeypatch.setattr(pp.PhononTTSProvider, "_tts", lambda self, ctor: calls.append(ctor) or object())
    with pytest.raises(pp.PhononError, match="owner/repo"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="default")
    assert calls == []  # TTS never constructed with floating @main
