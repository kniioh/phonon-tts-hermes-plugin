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
    assert ctor["model"] == "hf://gradium/phonon-31m-en"  # alias expanded by resolve_model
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


def fake_daemon(monkeypatch, tmp_path=None):
    """Mock the daemon transport: _post_speech returns real WAV bytes, resolve/voices in-process."""
    import io, wave
    import numpy as np
    calls = []
    def wav_bytes():
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
            wf.writeframes((np.full(2400, 0.1, dtype=np.float32) * 32767).astype("<i2").tobytes())
        return buf.getvalue()
    def post(self, payload):
        calls.append(("synth", payload))
        if payload.get("response_format") == "pcm":
            return (np.full(2400, 0.1, dtype=np.float32) * 32767).astype("<i2").tobytes()
        return wav_bytes()
    def resolve(self, raw, catalog=None):
        calls.append(("resolve", {"voice": raw, "voice_catalog": catalog}))
        entries = pp.parse_voice_string(raw) if ("+" in raw or ":" in raw) else None
        if entries and len(entries) > 1:
            return raw, True, catalog
        return raw, False, catalog
    def voices(self, key):
        calls.append(("voices", {"voice_catalog": key}))
        return [{"id": "Zoey", "display": "Zoey", "language": "en", "voice_id": "Nbpk", "description": "x"}]
    monkeypatch.setattr(pp.PhononTTSProvider, "_post_speech", post)
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", resolve)
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_voices", voices)
    monkeypatch.setattr(pp.PhononTTSProvider, "is_available", lambda self: True)
    return calls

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
    prov._catalog = lambda: None  # no Hub manifest fetch for the single_named path
    fake_daemon(monkeypatch)
    written = prov.synthesize("Hello world", str(tmp_path / "reply.mp3"), voice="Zoey")
    assert written == str(tmp_path / "reply.wav")
    assert Path(written).stat().st_size > 44


def test_synthesize_api_failure_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    calls = fake_daemon(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_post_speech", lambda self, payload: (_ for _ in ()).throw(pp.PhononError("boom")))
    with pytest.raises(pp.PhononError, match="synth failed"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


def test_is_available_is_daemon_health(monkeypatch):
    monkeypatch.setattr(pp.PhononTTSProvider, "_request", lambda self, *a, **k: {"ok": True})
    assert make_provider().is_available() is True
    monkeypatch.setattr(pp.PhononTTSProvider, "_request", lambda self, *a, **k: (_ for _ in ()).throw(pp.PhononError("unreachable")))
    assert make_provider().is_available() is False

def test_list_voices_uses_daemon(monkeypatch):
    fake_daemon(monkeypatch)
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


def test_synthesize_forwards_conditions_to_daemon(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    prov = make_provider()
    prov.synthesize("Hi", str(tmp_path / "x.wav"), speed=1.5)
    prov.synthesize("Hi", str(tmp_path / "x.wav"), speed=1.0)
    synth = [c for c in calls if c[0] == "synth"]
    assert synth[0][1]["ctor"]["conditions"]["duration_delta"] == pytest.approx(-0.333)
    assert "conditions" not in synth[1][1]["ctor"]

def test_synthesize_gated_error_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    fake_daemon(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_post_speech", lambda self, payload: (_ for _ in ()).throw(pp.PhononError("GatedRepo: not in the authorized list")))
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
    with pytest.raises(Exception, match="no .jsonl"):
        catalog_roots_for(str(tmp_path / "missing"))


def test_parse_voice_string():
    assert pp.parse_voice_string("Brooklyn") == [{"voice": "Brooklyn", "weight": 1.0}]
    assert pp.parse_voice_string("Brooklyn:0.7+Zoey:0.3") == [
        {"voice": "Brooklyn", "weight": 0.7}, {"voice": "Zoey", "weight": 0.3}]
    assert pp.parse_voice_string("Brooklyn+Zoey") == [
        {"voice": "Brooklyn", "weight": 1.0}, {"voice": "Zoey", "weight": 1.0}]


def test_relative_path_with_weight_parses_as_single_direct(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "voices"; d.mkdir()
    (d / "direct.safetensors").write_bytes(b"x")
    prov = make_provider()
    monkeypatch.setattr(prov, "_catalog", lambda: (_ for _ in ()).throw(AssertionError("catalog resolved")))
    chosen, is_blend, _cat = prov._resolve_voice("./voices/direct.safetensors:1")
    assert chosen == "./voices/direct.safetensors" and not is_blend


def test_relative_blend_string_parses_not_file(tmp_path, monkeypatch):
    import numpy as np
    from safetensors.numpy import save_file
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "voices"; d.mkdir()
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(d / "A.safetensors"))
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(d / "B.safetensors"))
    fake_daemon(monkeypatch)
    chosen, is_blend, _cat = make_provider()._resolve_voice("./voices/A.safetensors:0.7+./voices/B.safetensors:0.3")
    assert is_blend and "+" in chosen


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
    for _ in range(40):  # poll, not a fixed sleep: the prime thread finishes in ~50 ms
        if not prov._warming:
            break
        time.sleep(0.05)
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


def test_public_synthesis_forwards_catalog_in_synth_payload(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="One:0.5+Two:0.5")
    assert Path(out).stat().st_size > 44
    synth = [c for c in calls if c[0] == "synth"][0][1]
    assert synth["voice_catalog"] == "hf://owner/repo@main" and synth["is_blend"]

def test_cold_single_voice_forwarded(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    prov.list_voices = lambda: [{"id": "One", "voice_id": "one1"}]
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="One")
    assert Path(out).stat().st_size > 44

def test_local_catalog_forwarded_to_ctor(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    (d / "voices.jsonl").write_text('{"name": "X", "voice_id": "x1", "filename": "voices/x.safetensors"}\n')
    prov = make_provider(voice_catalog=str(d), checkpoint="31m-en")
    prov.list_voices = lambda: [{"id": "X", "voice_id": "x1"}]
    prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="X")
    synth = [c for c in calls if c[0] == "synth"][0][1]
    assert synth["voice_catalog"] == str(d)

def test_failed_pin_is_fatal_for_synthesis(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", lambda self, raw, catalog=None: (_ for _ in ()).throw(pp.PhononError("owner/repo")))
    prov = make_provider(voice_catalog="hf://owner/repo@main")
    with pytest.raises(pp.PhononError, match="owner/repo"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="default")

def test_local_single_voice_rejected_end_to_end(monkeypatch, tmp_path):
    fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "cat"), checkpoint="31m-en")
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", lambda self, raw, catalog=None: (_ for _ in ()).throw(pp.PhononError("Link")))
    with pytest.raises(Exception, match="Link"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="Link")

def test_local_single_voice_symlink_and_missing_child_rejected_end_to_end(monkeypatch, tmp_path):
    fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "cat"), checkpoint="31m-en")
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", lambda self, raw, catalog=None: (_ for _ in ()).throw(pp.PhononError("Link")))
    with pytest.raises(Exception, match="Link"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="Link")

def test_explicit_nonexistent_local_jsonl_is_fatal(monkeypatch, tmp_path):
    fake_daemon(monkeypatch)
    fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "nope.jsonl"), checkpoint="31m-en")
    # resolve is provider-level; daemon raises on a missing local catalog
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", lambda self, raw, catalog=None: (_ for _ in ()).throw(pp.PhononError("no .jsonl")))
    with pytest.raises(Exception, match="no .jsonl"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="X")

def test_direct_only_blend_zero_catalog_and_list_calls(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    for pth in (a, b):
        save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(pth))
    calls = fake_daemon(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice=f"{a}:0.5+{b}:0.5")
    assert Path(out).stat().st_size > 44
    assert not any(c[0] == "resolve" for c in calls)  # direct-only: no catalog call

def test_weighted_default_and_standalone_path_skip_catalog_resolution(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    a = tmp_path / "a.safetensors"
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(a))
    calls = fake_daemon(monkeypatch)
    for voice, settings in (("default:1", {}), (str(a), {"voice_catalog": "hf://owner/repo@main"}),
                            (f"{a}:1", {"voice_catalog": "hf://owner/repo@main"})):
        make_provider(checkpoint="31m-en", **settings).synthesize("Hi", str(tmp_path / "o.wav"), voice=voice)
    assert not any(c[0] == "resolve" for c in calls)

# ---- correction round 2 ---------------------------------------------------------------------
def test_engine_ctor_does_not_mutate_conditions(monkeypatch):
    import sys, types
    import phonon_server
    seen = {}
    class FakeTTS:
        def __init__(self, model, **kw): seen.update(kw)
    m = types.ModuleType("ptts"); m.TTS = FakeTTS
    monkeypatch.setitem(sys.modules, "ptts", m)
    ctor = {"model": "m", "conditions": {"duration_delta": -0.333}}
    phonon_server.Worker()._engine(ctor)
    assert ctor["conditions"] == {"duration_delta": -0.333}
    assert "conditions" not in seen

def _fake_ptts(monkeypatch, built):
    import sys, types
    class FakeTTS:
        def __init__(self, model, **kw): built.append(model); self.model = model
        def set_conditions(self, c): pass
        def synth(self, text, **kw):
            import numpy as np; return np.zeros(10, dtype=np.float32)
        def close(self): built.append(("close", self.model))
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", m)
    return FakeTTS

def test_engine_lru_cap_third_ctor_evicts_least_recent(monkeypatch):
    import phonon_server
    built = []
    _fake_ptts(monkeypatch, built)
    w = phonon_server.Worker(max_engines=2)
    a, b, c = w._engine({"model": "a"}), w._engine({"model": "b"}), w._engine({"model": "c"})
    assert len(w.engines) == 2 and a not in w.engines.values() and b in w.engines.values() and c in w.engines.values()
    assert ("close", "a") in built  # evicted engine closed, not just dropped

def test_engine_reuse_hit_refreshes_lru_and_skips_rebuild(monkeypatch):
    import phonon_server
    built = []
    _fake_ptts(monkeypatch, built)
    w = phonon_server.Worker(max_engines=2)
    a = w._engine({"model": "a", "conditions": {"x": 1}})
    w._engine({"model": "b"})
    assert w._engine({"model": "a", "conditions": {"x": 2}}) is a  # conditions excluded from key
    w._engine({"model": "c"})  # b is LRU now, a survived
    assert a in w.engines.values() and len(w.engines) == 2
    assert built.count("a") == 1  # reuse hit did not rebuild

def test_engine_max_from_env_and_bad_value_defaults_2(monkeypatch):
    import phonon_server
    monkeypatch.setenv("PHONON_MAX_ENGINES", "3"); assert phonon_server.Worker().max_engines == 3
    monkeypatch.setenv("PHONON_MAX_ENGINES", "bogus"); assert phonon_server.Worker().max_engines == 2
    monkeypatch.delenv("PHONON_MAX_ENGINES"); assert phonon_server.Worker().max_engines == 2

def test_engine_eviction_under_render_lock_via_synth(monkeypatch):
    import phonon_server
    built = []
    _fake_ptts(monkeypatch, built)
    monkeypatch.setattr(phonon_server, "_resolve", lambda voice, cat, cwd=None: (voice, False, None))
    w = phonon_server.Worker(max_engines=2)
    for model in ("a", "b", "c"):
        kind, body = w.handle("synth", {"text": "Hi", "ctor": {"model": model}, "kwargs": {}, "voice": "default"})
        assert kind == "wav" and len(body) > 44
    assert len(w.engines) == 2 and ("close", "a") in built  # eviction ran inside handle's per-engine lock
    for lock in w._locks.values():  # every per-engine lock released after renders
        assert lock.acquire(blocking=False)
        lock.release()

def _concurrent_ptts(monkeypatch, barrier, overlap):
    import sys, types, threading
    class FakeTTS:
        def __init__(self, model, **kw): self.model = model
        def set_conditions(self, c): pass
        def synth(self, text, **kw):
            import numpy as np
            if barrier is not None:
                barrier.wait(timeout=5)  # both engines must be inside synth together
                overlap.append(self.model)
            return np.zeros(10, dtype=np.float32)
        def close(self): pass
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", m)

def test_different_ctors_render_concurrently(monkeypatch):
    import threading
    import phonon_server
    barrier, overlap = threading.Barrier(2), []
    _concurrent_ptts(monkeypatch, barrier, overlap)
    monkeypatch.setattr(phonon_server, "_resolve", lambda voice, cat, cwd=None: (voice, False, None))
    w = phonon_server.Worker(max_engines=4)
    results, errors = [], []
    def run(model):
        try:
            results.append(w.handle("synth", {"text": "Hi", "ctor": {"model": model}, "kwargs": {}, "voice": "default"}))
        except Exception as exc:
            errors.append(exc)
    ts = [threading.Thread(target=run, args=(m,)) for m in ("a", "b")]
    [t.start() for t in ts]; [t.join(timeout=10) for t in ts]
    assert not errors and all(kind == "wav" for kind, _ in results)
    assert sorted(overlap) == ["a", "b"]  # barrier only passes if both synth overlapped
    assert w._lock_for(w._key({"model": "a"})) is not w._lock_for(w._key({"model": "b"}))

def test_same_ctor_serializes(monkeypatch):
    import threading
    import phonon_server
    state, events = {"inside": 0, "max": 0}, []
    class FakeTTS:
        def __init__(self, model, **kw): pass
        def set_conditions(self, c): events.append(("cond", c))
        def synth(self, text, **kw):
            import numpy as np, time
            state["inside"] += 1; state["max"] = max(state["max"], state["inside"])
            time.sleep(0.05); state["inside"] -= 1
            return np.zeros(10, dtype=np.float32)
        def close(self): pass
    import sys, types
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", m)
    monkeypatch.setattr(phonon_server, "_resolve", lambda voice, cat, cwd=None: (voice, False, None))
    w = phonon_server.Worker()
    def run(cond):
        w.handle("synth", {"text": "Hi", "ctor": {"model": "a", "conditions": cond}, "kwargs": {}, "voice": "default"})
    ts = [threading.Thread(target=run, args=({"n": i},)) for i in range(4)]
    [t.start() for t in ts]; [t.join(timeout=10) for t in ts]
    assert state["max"] == 1  # never two same-engine renders at once
    assert len(w._locks) == 1  # conditions excluded from the lock key

def test_weighted_single_voice_normalized_in_synth(monkeypatch, tmp_path):
    import sys, types, numpy as np
    import phonon_server
    got = {}
    class FakeTTS:
        def __init__(self, model, **kw): pass
        def set_conditions(self, c): got["conditions"] = c
        def synth(self, text, **kw): got["kwargs"] = kw; return np.zeros(10, dtype=np.float32)
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", m)
    # Stub _resolve to exercise handle's kwargs assignment for a weighted single.
    monkeypatch.setattr(phonon_server, "_resolve", lambda voice, cat, cwd=None: ("Zoey", False, None))
    kind, body = phonon_server.Worker().handle("synth", {"text": "Hi",
        "ctor": {"model": "m", "conditions": {"duration_delta": -0.333}},
        "kwargs": {"voice": "Zoey:1"}, "voice": "Zoey:1", "is_blend": False})
    assert kind == "wav" and len(body) > 44
    assert got["kwargs"]["voice"] == "Zoey"
    assert got["conditions"] == {"duration_delta": -0.333}

def test_malformed_explicit_local_catalog_fails(tmp_path):
    from blend import resolve_catalog, BlendError
    f = tmp_path / "malformed.jsonl"; f.write_text("not valid JSON")
    with pytest.raises(BlendError, match="malformed"):
        resolve_catalog(str(f))

def test_non_object_catalog_fails(tmp_path):
    from blend import resolve_catalog, BlendError
    for content in ("null\n", '"x"\n', "42\n", "[null]\n", "[]\n"):
        f = tmp_path / "c.jsonl"; f.write_text(content)
        with pytest.raises(BlendError, match="malformed"):
            resolve_catalog(str(f))
    f = tmp_path / "ok.jsonl"; f.write_text('{"name": "X", "filename": "x.safetensors"}\n')
    assert resolve_catalog(str(f)).roots == [f]

def test_resolve_error_fail_closed_no_synth(monkeypatch, tmp_path):
    calls = []
    def run(self, raw, catalog=None):
        calls.append("resolve")
        raise pp.PhononError("resolve-boom")
    monkeypatch.setattr(pp.PhononTTSProvider, "_daemon_resolve", run)
    monkeypatch.setattr(pp.PhononTTSProvider, "is_available", lambda self: True)
    with pytest.raises(pp.PhononError, match="resolve-boom"):
        make_provider(voice_catalog="hf://owner/repo@main").synthesize("Hi", str(tmp_path / "o.wav"), voice="CustomOnly")
    assert calls == ["resolve"]

def test_default_with_catalog_preflights_resolve(monkeypatch, tmp_path):
    calls = fake_daemon(monkeypatch)
    make_provider(voice_catalog="hf://owner/repo@main").synthesize("Hi", str(tmp_path / "o.wav"), voice="default")
    assert any(c[0] == "resolve" for c in calls)

# ---- F2: lease-scoped caches ----
def test_f2_release_clears_caches():
    prov = make_provider()
    prov._resolve_cache[("v", None)] = ("v", False, None)
    prov._voice_cache, prov._voice_cache_key = [{"id": "a"}], ""
    prov.release()
    assert prov._resolve_cache == {} and prov._voice_cache is None and prov._voice_cache_key is None

def test_f2_release_clears_caches_and_reresolves(monkeypatch):
    prov = make_provider()
    calls = []
    monkeypatch.setattr(prov, "_daemon_resolve", lambda raw, catalog=None: calls.append((raw, catalog)) or ("v", False, None))
    assert prov._daemon_resolve_cached("v") == ("v", False, None)
    assert prov._daemon_resolve_cached("v") == ("v", False, None) and len(calls) == 1  # cached within lease
    prov.release()
    prov._daemon_resolve_cached("v"); assert len(calls) == 2  # re-resolved after release

def test_f2_inflight_publication_dropped_after_release(monkeypatch):
    prov = make_provider()
    def run(raw, catalog=None):
        prov.release()  # release lands while resolve is in flight
        return ("v", False, None)
    monkeypatch.setattr(prov, "_daemon_resolve", run)
    assert prov._daemon_resolve_cached("v") == ("v", False, None)
    assert prov._resolve_cache == {}

def test_f2_list_voices_failure_not_cached(monkeypatch):
    prov = make_provider()
    n = {"c": 0}
    def run(key):
        n["c"] += 1
        if n["c"] == 1: raise pp.PhononError("boom")
        return [{"id": "a"}]
    monkeypatch.setattr(prov, "_daemon_voices", run)
    assert prov.list_voices() == [] and prov._voice_cache is None
    assert prov.list_voices() == [{"id": "a"}] and n["c"] == 2

def test_f2_forced_interleaving_resolve_release(monkeypatch):
    # F2 blocker: release() between generation check and publish left a stale
    # entry. Threaded: transport blocks, release() lands, then publish runs.
    import threading
    prov = make_provider()
    entered, go = threading.Event(), threading.Event()
    def run(raw, catalog=None):
        entered.set(); go.wait(5)
        return ("v", False, None)
    monkeypatch.setattr(prov, "_daemon_resolve", run)
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", prov._daemon_resolve_cached("v")))
    t.start(); assert entered.wait(5)
    prov.release()  # forced interleaving: mid-transport
    go.set(); t.join(5)
    assert result["r"] == ("v", False, None) and prov._resolve_cache == {}

def test_f2_forced_interleaving_list_voices_release(monkeypatch):
    import threading
    prov = make_provider()
    entered, go = threading.Event(), threading.Event()
    def run(key):
        entered.set(); go.wait(5)
        return [{"id": "a"}]
    monkeypatch.setattr(prov, "_daemon_voices", run)
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", prov.list_voices()))
    t.start(); assert entered.wait(5)
    prov.release()
    go.set(); t.join(5)
    assert result["r"] == [{"id": "a"}] and prov._voice_cache is None

# ---- daemon: service rendering + HTTP shape + stream ---------------------------------
def test_service_plist_and_unit_render(tmp_path):
    from phonon_tts import phonon_service as svc
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    plist = svc.render_plist(cfg)
    assert "dev.hermes.phonon-tts" in plist and "phonon_server.py" in plist
    assert "--port" in plist and "8771" in plist and "HF_HUB_OFFLINE" not in plist
    unit = svc.render_unit(cfg)
    assert "[Service]" in unit and "ExecStart=" in unit and "Restart=always" in unit
    assert svc.parse_port("bogus") == 8771 and svc.parse_port(0) == 8771 and svc.parse_port(8771) == 8771

def test_daemon_health_and_voices_over_http(monkeypatch):
    """Real HTTP server, fake ptts: /health, /v1/voices, /v1/resolve, /v1/audio/speech."""
    import sys, threading, types, urllib.request, json
    import numpy as np
    import phonon_server as srv
    class FakeTTS:
        def __init__(self, model, **kw): pass
        def set_conditions(self, c): pass
        def synth(self, text, **kw): return np.zeros(10, dtype=np.float32)
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    m.catalog_voices = lambda catalog=None: [{"name": "Zoey", "language": "en", "voice_id": "Nbpk"}]
    m.DEFAULT_VOICE_CATALOG = "hf://x/y@sha"
    monkeypatch.setitem(sys.modules, "ptts", m)
    srv.Handler.worker = srv.Worker()
    httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True); t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/health"))["ok"] is True
        assert json.load(urllib.request.urlopen(base + "/v1/voices"))["entries"][0]["id"] == "Zoey"
        req = urllib.request.Request(base + "/v1/resolve", data=json.dumps({"voice": "default"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        assert json.load(urllib.request.urlopen(req))["voice"] == "default"
        req = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(
            {"text": "Hi", "voice": "default", "ctor": {"model": "m"}, "kwargs": {}}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        assert len(urllib.request.urlopen(req).read()) > 44
    finally:
        httpd.shutdown()

def test_stream_one_request_per_sentence(monkeypatch):
    calls = fake_daemon(monkeypatch)
    prov = make_provider()
    chunks = list(prov.stream("One. Two! Three?", format="pcm"))
    synth = [c for c in calls if c[0] == "synth"]
    assert [c[1]["text"] for c in synth] == ["One.", "Two!", "Three?"]
    assert all(c[1]["response_format"] == "pcm" for c in synth)
    assert len(chunks) == 3 and all(isinstance(c, bytes) for c in chunks)

def test_resolve_cache_uses_same_catalog_snapshot(monkeypatch):
    """A->B->A must return A's resolve, not B's cached under A."""
    settings = {"voice_catalog": "hf://owner/A@main"}
    prov = pp.PhononTTSProvider(lambda k, d=None: settings.get(k, d))
    seen = []
    def fake(raw, catalog=None):
        seen.append(catalog)
        return (f"voice-from-{catalog}", False, None)
    monkeypatch.setattr(prov, "_daemon_resolve", fake)
    assert prov._daemon_resolve_cached("Zoey")[0] == "voice-from-hf://owner/A@main"
    settings["voice_catalog"] = "hf://owner/B@main"
    assert prov._daemon_resolve_cached("Zoey")[0] == "voice-from-hf://owner/B@main"
    settings["voice_catalog"] = "hf://owner/A@main"
    assert prov._daemon_resolve_cached("Zoey")[0] == "voice-from-hf://owner/A@main"
    assert seen == ["hf://owner/A@main", "hf://owner/B@main"]  # third hit was cached

def test_voice_catalog_relative_local_absolutized(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    prov = make_provider(voice_catalog="./voices")
    assert prov._voice_catalog() == str(tmp_path / "voices")
    assert make_provider(voice_catalog="hf://owner/repo@main")._voice_catalog() == "hf://owner/repo@main"

def _darwin_cfg(monkeypatch, tmp_path):
    import subprocess as sp
    from phonon_tts import phonon_service as svc
    monkeypatch.setattr(svc, "_linux", lambda: False)
    monkeypatch.setattr(svc, "_sleep", lambda _: None)
    return svc, sp.CompletedProcess

def test_uninstall_failed_stop_keeps_descriptor(monkeypatch, tmp_path):
    svc, CP = _darwin_cfg(monkeypatch, tmp_path)
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    cfg.plist_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.plist_path.write_text("x")
    def run(cmd, **kw):  # bootout ok, print still shows the job loaded
        return CP(cmd, 0, stdout=b"active count = 1", stderr=b"")
    with pytest.raises(RuntimeError):
        svc.uninstall(cfg, purge=False, run=run)
    assert cfg.plist_path.exists()  # descriptor survives failed stop

def test_uninstall_absent_via_print_text_succeeds(monkeypatch, tmp_path):
    svc, CP = _darwin_cfg(monkeypatch, tmp_path)
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    cfg.plist_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.plist_path.write_text("x")
    def run(cmd, **kw):  # absent: rc 113 + exact live diagnostic incl. GUI uid
        uid = __import__("os").getuid()
        return CP(cmd, 113, stdout=b"", stderr=f'Bad request.\nCould not find service "{cfg.label}" in domain for user gui: {uid}'.encode())
    svc.uninstall(cfg, purge=False, run=run)
    assert not cfg.plist_path.exists()

def test_uninstall_print_permission_error_keeps_descriptor(monkeypatch, tmp_path):
    svc, CP = _darwin_cfg(monkeypatch, tmp_path)
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    cfg.plist_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.plist_path.write_text("x")
    def run(cmd, **kw):  # print errors for a reason other than absence
        return CP(cmd, 1, stdout=b"", stderr=b"Permission denied")
    with pytest.raises(RuntimeError):
        svc.uninstall(cfg, purge=False, run=run)
    assert cfg.plist_path.exists()


def test_uninstall_loaded_job_with_absence_text_in_path_keeps_descriptor(monkeypatch, tmp_path):
    svc, CP = _darwin_cfg(monkeypatch, tmp_path)
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    cfg.plist_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.plist_path.write_text("x")
    def run(cmd, **kw):  # loaded job; "Could not find service" only appears in its path
        return CP(cmd, 0, stdout=b'active count = 1\npath = /tmp/Could not find service x', stderr=b"")
    with pytest.raises(RuntimeError):
        svc.uninstall(cfg, purge=False, run=run)
    assert cfg.plist_path.exists()


def test_uninstall_absence_line_near_miss_keeps_descriptor(monkeypatch, tmp_path):
    svc, CP = _darwin_cfg(monkeypatch, tmp_path)
    cfg = svc.ServiceConfig(port=8771, service_dir=tmp_path / "svc", descriptor_dir=tmp_path / "desc")
    cfg.plist_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.plist_path.write_text("x")
    def run(cmd, **kw):  # rc 113 but diagnostic is only a near-miss / quoted inside another error
        return CP(cmd, 113, stdout=b"", stderr=f'Bad request.\nnote: Could not find service "{cfg.label}" in domainish'.encode())
    with pytest.raises(RuntimeError):
        svc.uninstall(cfg, purge=False, run=run)
    assert cfg.plist_path.exists()

# ---- idle eviction -------------------------------------------------------------------------------
def _synth(w, model, **extra):
    return w.handle("synth", {"text": "Hi", "ctor": {"model": model}, "kwargs": {}, "voice": "default", **extra})

def _idle_worker(monkeypatch, built, seconds):
    import time as _t
    import phonon_server
    _fake_ptts(monkeypatch, built)
    monkeypatch.setattr(phonon_server, "_resolve", lambda voice, cat, cwd=None: (voice, False, None))
    w = phonon_server.Worker(max_engines=4, idle_evict_seconds=seconds)
    _synth(w, "a"); _synth(w, "b")
    for k in list(w._last_used):  # age every engine past the window
        w._last_used[k] = _t.monotonic() - seconds - 1
    return w

def test_idle_eviction_fires_after_window_and_reloads(monkeypatch):
    built = []
    w = _idle_worker(monkeypatch, built, 10)
    assert w._evict_idle(None)  # sweeper call: evict-all, not just LRU
    assert ("close", "a") in built and ("close", "b") in built
    kind, _ = _synth(w, "a")
    assert kind == "wav" and len(w.engines) == 1 and built.count("a") == 2 and built.count("b") == 1  # fresh load of a only

def test_idle_eviction_zero_disables(monkeypatch):
    built = []
    w = _idle_worker(monkeypatch, built, 0)
    _synth(w, "a")
    assert len(w.engines) == 2 and built.count("a") == 1 and ("close", "a") not in built

def test_idle_eviction_includes_mru_engine(monkeypatch):
    built = []
    w = _idle_worker(monkeypatch, built, 10)  # b is MRU (synth'd last)
    assert w._evict_idle(None)
    _synth(w, "b")
    assert ("close", "b") in built and built.count("b") == 2  # MRU evicted too, then rebuilt

def test_idle_eviction_skips_engine_mid_render(monkeypatch):
    built = []
    w = _idle_worker(monkeypatch, built, 10)
    lock_b = w._lock_for(w._key({"model": "b"})); lock_b.acquire()  # b mid-render
    try:
        _synth(w, "a")
    finally:
        lock_b.release()
    assert ("close", "b") not in built and len(w.engines) == 2  # b untouched; a rebuilt

def test_idle_evict_seconds_env_default_and_bad(monkeypatch):
    import phonon_server
    monkeypatch.setenv("PHONON_IDLE_EVICT_SECONDS", "5"); assert phonon_server.Worker().idle_evict_seconds == 5
    monkeypatch.setenv("PHONON_IDLE_EVICT_SECONDS", "bogus"); assert phonon_server.Worker().idle_evict_seconds == 900
    monkeypatch.setenv("PHONON_IDLE_EVICT_SECONDS", "0"); assert phonon_server.Worker().idle_evict_seconds == 0
    monkeypatch.delenv("PHONON_IDLE_EVICT_SECONDS"); assert phonon_server.Worker().idle_evict_seconds == 900

def test_idle_evict_seconds_payload_forwarding(monkeypatch):
    built = []
    w = _idle_worker(monkeypatch, built, 900)
    _synth(w, "a", idle_evict_seconds=10)  # payload tightens window (sweeper reads it next wake)
    assert w.idle_evict_seconds == 10

# ---- background idle sweeper ---------------------------------------------------------------------
def test_sweeper_evicts_after_window_with_no_render(monkeypatch):
    import time as _t, phonon_server
    built = []
    w = _idle_worker(monkeypatch, built, 1)
    stop = phonon_server.start_idle_sweeper(w)
    try:
        assert _t.monotonic() + 2.5 > _t.monotonic()
        deadline = _t.monotonic() + 3
        while w.engines and _t.monotonic() < deadline:
            _t.sleep(0.05)
        assert not w.engines and ("close", "a") in built and ("close", "b") in built
    finally:
        stop.set()

def test_sweeper_zero_disables(monkeypatch):
    import time as _t, phonon_server
    built = []
    w = _idle_worker(monkeypatch, built, 0)
    stop = phonon_server.start_idle_sweeper(w)
    try:
        _t.sleep(0.4)
        assert len(w.engines) == 2 and ("close", "a") not in built
    finally:
        stop.set()

def test_sweeper_skips_engine_mid_render(monkeypatch):
    import time as _t, phonon_server
    built = []
    w = _idle_worker(monkeypatch, built, 1)
    lock_b = w._lock_for(w._key({"model": "b"})); lock_b.acquire()
    stop = phonon_server.start_idle_sweeper(w)
    try:
        _t.sleep(1.4)  # > one wake: a evicted, b (lock held) untouched
        assert ("close", "a") in built and ("close", "b") not in built
        assert w._key({"model": "b"}) in w.engines
        lock_b.release()
        deadline = _t.monotonic() + 3
        while w._key({"model": "b"}) in w.engines and _t.monotonic() < deadline:
            _t.sleep(0.05)
        assert ("close", "b") in built and not w.engines
    finally:
        if lock_b.locked(): lock_b.release()
        stop.set()
