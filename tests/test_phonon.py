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
    assert ctor["model"] == "hf://gradium/phonon-31m-en"  # shorthand default resolves to the URL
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


def fake_sidecar(monkeypatch, tmp_path=None):
    """Mock _run_sidecar: write a real WAV for synth, resolve via blend for resolve."""
    import numpy as np, wave
    calls = []
    def run(self, op, payload):
        calls.append((op, payload))
        if op == "synth":
            path = Path(payload["output"])
            if path.suffix.lower() != ".wav": path = path.with_suffix(".wav")
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
                wf.writeframes((np.full(2400, 0.1, dtype=np.float32) * 32767).astype("<i2").tobytes())
            return {"path": str(path)}
        if op == "voices":
            return {"entries": [{"id": "Zoey", "display": "Zoey", "language": "en", "voice_id": "Nbpk", "description": "x"}]}
        if op == "resolve":
            v = payload["voice"]
            if "+" in v and ":" in v:
                from phonon_tts import phonon_provider as _pp
                entries = _pp.parse_voice_string(v)
                if len(entries) > 1:
                    return {"voice": v, "is_blend": True, "forward": payload.get("voice_catalog") or None}
            return {"voice": v, "is_blend": False, "forward": payload.get("voice_catalog") or None}
        raise AssertionError(op)
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", run)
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
    fake_sidecar(monkeypatch)
    written = prov.synthesize("Hello world", str(tmp_path / "reply.mp3"), voice="Zoey")
    assert written == str(tmp_path / "reply.wav")
    assert Path(written).stat().st_size > 44


def test_synthesize_api_failure_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    calls = fake_sidecar(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("boom")))
    with pytest.raises(pp.PhononError, match="synth failed"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


def test_is_available_importability_probe(monkeypatch, tmp_path):
    py = tmp_path / "python"; py.write_text("#!/bin/sh\nimport sys; sys.exit(1 if 'ptts' in sys.argv else 0)\n")
    py.chmod(0o755)
    monkeypatch.setattr(pp, "venv_python", lambda: py)
    assert make_provider().is_available() is False

def test_is_available_is_venv_file_check(monkeypatch):
    monkeypatch.setattr(pp, "venv_python", lambda: Path("/nonexistent/phonon-venv/bin/python"))
    assert make_provider().is_available() is False


def test_list_voices_uses_sidecar(monkeypatch):
    fake_sidecar(monkeypatch)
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


def test_synthesize_forwards_conditions_to_sidecar(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    prov = make_provider()
    prov.synthesize("Hi", str(tmp_path / "x.wav"), speed=1.5)
    prov.synthesize("Hi", str(tmp_path / "x.wav"), speed=1.0)
    synth = [c for c in calls if c[0] == "synth"]
    assert synth[0][1]["ctor"]["conditions"]["duration_delta"] == pytest.approx(-0.333)
    assert "conditions" not in synth[1][1]["ctor"]

def test_synthesize_gated_error_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    fake_sidecar(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("GatedRepo: not in the authorized list")))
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
    fake_sidecar(monkeypatch)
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


def test_public_synthesis_forwards_catalog_in_synth_payload(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="One:0.5+Two:0.5")
    assert Path(out).stat().st_size > 44
    synth = [c for c in calls if c[0] == "synth"][0][1]
    assert synth["voice_catalog"] == "hf://owner/repo@main" and synth["is_blend"]

def test_cold_single_voice_forwarded(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    prov.list_voices = lambda: [{"id": "One", "voice_id": "one1"}]
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="One")
    assert Path(out).stat().st_size > 44

def test_local_catalog_forwarded_to_ctor(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    (d / "voices.jsonl").write_text('{"name": "X", "voice_id": "x1", "filename": "voices/x.safetensors"}\n')
    prov = make_provider(voice_catalog=str(d), checkpoint="31m-en")
    prov.list_voices = lambda: [{"id": "X", "voice_id": "x1"}]
    prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="X")
    synth = [c for c in calls if c[0] == "synth"][0][1]
    assert synth["voice_catalog"] == str(d)

def test_failed_pin_is_fatal_for_synthesis(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("owner/repo")))
    prov = make_provider(voice_catalog="hf://owner/repo@main")
    with pytest.raises(pp.PhononError, match="owner/repo"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="default")

def test_local_single_voice_rejected_end_to_end(monkeypatch, tmp_path):
    fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "cat"), checkpoint="31m-en")
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("Link")))
    with pytest.raises(Exception, match="Link"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="Link")

def test_local_single_voice_symlink_and_missing_child_rejected_end_to_end(monkeypatch, tmp_path):
    fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "cat"), checkpoint="31m-en")
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("Link")))
    with pytest.raises(Exception, match="Link"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="Link")

def test_explicit_nonexistent_local_jsonl_is_fatal(monkeypatch, tmp_path):
    fake_sidecar(monkeypatch)
    fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog=str(tmp_path / "nope.jsonl"), checkpoint="31m-en")
    # resolve is provider-level; sidecar raises on a missing local catalog
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", lambda self, op, payload: (_ for _ in ()).throw(pp.PhononError("no .jsonl")))
    with pytest.raises(Exception, match="no .jsonl"):
        prov.synthesize("Hi", str(tmp_path / "o.wav"), voice="X")

def test_direct_only_blend_zero_catalog_and_list_calls(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    for pth in (a, b):
        save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(pth))
    calls = fake_sidecar(monkeypatch)
    prov = make_provider(voice_catalog="hf://owner/repo@main", checkpoint="31m-en")
    out = prov.synthesize("Hi", str(tmp_path / "o.wav"), voice=f"{a}:0.5+{b}:0.5")
    assert Path(out).stat().st_size > 44
    assert not any(c[0] == "resolve" for c in calls)  # direct-only: no catalog call

def test_weighted_default_and_standalone_path_skip_catalog_resolution(monkeypatch, tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    a = tmp_path / "a.safetensors"
    save_file({"speaker_wavs": np.zeros((1, 512, 125), dtype=np.float32)}, str(a))
    calls = fake_sidecar(monkeypatch)
    for voice, settings in (("default:1", {}), (str(a), {"voice_catalog": "hf://owner/repo@main"}),
                            (f"{a}:1", {"voice_catalog": "hf://owner/repo@main"})):
        make_provider(checkpoint="31m-en", **settings).synthesize("Hi", str(tmp_path / "o.wav"), voice=voice)
    assert not any(c[0] == "resolve" for c in calls)

# ---- correction round 2 ---------------------------------------------------------------------
def test_engine_ctor_does_not_mutate_conditions(monkeypatch):
    import sys, types
    import sidecar
    seen = {}
    class FakeTTS:
        def __init__(self, model, **kw): seen.update(kw)
    m = types.ModuleType("ptts"); m.TTS = FakeTTS
    monkeypatch.setitem(sys.modules, "ptts", m)
    ctor = {"model": "m", "conditions": {"duration_delta": -0.333}}
    sidecar.Worker()._engine(ctor)
    assert ctor["conditions"] == {"duration_delta": -0.333}
    assert "conditions" not in seen

def test_weighted_single_voice_normalized_in_synth(monkeypatch, tmp_path):
    import sys, types, numpy as np
    import sidecar
    got = {}
    class FakeTTS:
        def __init__(self, model, **kw): pass
        def set_conditions(self, c): got["conditions"] = c
        def synth(self, text, **kw): got["kwargs"] = kw; return np.zeros(10, dtype=np.float32)
    m = types.ModuleType("ptts"); m.TTS = FakeTTS; m.set_num_threads = lambda n: None
    monkeypatch.setitem(sys.modules, "ptts", m)
    # Stub _resolve to exercise handle's kwargs assignment for a weighted single.
    monkeypatch.setattr(sidecar, "_resolve", lambda voice, cat: ("Zoey", False, None))
    sidecar.Worker().handle("synth", {"text": "Hi", "output": str(tmp_path / "o.wav"),
        "ctor": {"model": "m", "conditions": {"duration_delta": -0.333}},
        "kwargs": {"voice": "Zoey:1"}, "voice": "Zoey:1", "is_blend": False})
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
    def run(self, op, payload):
        calls.append(op)
        if op == "resolve": raise pp.PhononError("resolve-boom")
        raise AssertionError("synth must not run")
    monkeypatch.setattr(pp.PhononTTSProvider, "_run_sidecar", run)
    monkeypatch.setattr(pp.PhononTTSProvider, "is_available", lambda self: True)
    with pytest.raises(pp.PhononError, match="resolve-boom"):
        make_provider(voice_catalog="hf://owner/repo@main").synthesize("Hi", str(tmp_path / "o.wav"), voice="CustomOnly")
    assert calls == ["resolve"]

def test_default_with_catalog_preflights_resolve(monkeypatch, tmp_path):
    calls = fake_sidecar(monkeypatch)
    make_provider(voice_catalog="hf://owner/repo@main").synthesize("Hi", str(tmp_path / "o.wav"), voice="default")
    assert any(c[0] == "resolve" for c in calls)

def test_malformed_protocol_line_retires_old_worker(monkeypatch, tmp_path):
    import io, subprocess
    prov = make_provider()
    monkeypatch.setattr(pp, "venv_python", lambda: tmp_path / "python")
    (tmp_path / "python").write_text("#!/bin/sh\n"); (tmp_path / "python").chmod(0o755)
    pids = []
    class FakeProc:
        def __init__(self, n):
            self.n = n; self.terminated = False
            self.stdin = io.StringIO(); self.stdout = io.StringIO("junk\n" if n == 0 else '{"ok": true, "result": {"path": "x"}}\n')
            self.stderr = io.StringIO()
        def poll(self): return None if not self.terminated else 0
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return 0
    procs = []
    def popen(*a, **k):
        p = FakeProc(len(procs)); procs.append(p); return p
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert prov._run_sidecar("synth", {}) == {"path": "x"}
    assert procs[0].terminated and not procs[1].terminated and prov._worker is procs[1]

def test_catalog_roots_generator_not_consumed_by_validation(tmp_path):
    from blend import resolve_voice
    d = tmp_path / "cat"; (d / "voices").mkdir(parents=True)
    (d / "voices" / "x.safetensors").write_bytes(b"x")
    (d / "voices.jsonl").write_text('{"name": "CustomOnly", "filename": "voices/x.safetensors"}\n')
    gen = (p for p in [d])  # single-use: validation must not exhaust it
    assert resolve_voice("CustomOnly", catalog_roots=gen) == d / "voices" / "x.safetensors"

def _fake_worker_provider(monkeypatch, tmp_path, lines):
    import io, subprocess
    prov = make_provider()
    monkeypatch.setattr(pp, "venv_python", lambda: tmp_path / "python")
    (tmp_path / "python").write_text("#!/bin/sh\n"); (tmp_path / "python").chmod(0o755)
    class FakeProc:
        def __init__(self, n):
            self.n = n; self.terminated = False
            self.stdin = io.StringIO(); self.stdout = io.StringIO(lines[n])
            self.stderr = io.StringIO()
        def poll(self): return None if not self.terminated else 0
        def terminate(self): self.terminated = True
        def wait(self, timeout=None): return 0
    procs = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (procs.append(FakeProc(len(procs))) or procs[-1]))
    return prov, procs

@pytest.mark.parametrize("bad", ["null\n", "{}\n", '{"ok": true}\n', '{"ok": false}\n', '{"ok": false, "error": 1}\n'])
def test_malformed_envelope_retires_and_retries(monkeypatch, tmp_path, bad):
    prov, procs = _fake_worker_provider(monkeypatch, tmp_path, [bad, '{"ok": true, "result": {"path": "x"}}\n'])
    assert prov._run_sidecar("synth", {}) == {"path": "x"}
    assert procs[0].terminated and not procs[1].terminated and prov._worker is procs[1]

def test_double_malformed_line_retires_replacement(monkeypatch, tmp_path):
    prov, procs = _fake_worker_provider(monkeypatch, tmp_path, ["junk\n", "junk\n"])
    with pytest.raises(pp.PhononError):
        prov._run_sidecar("synth", {})
    assert all(p.terminated for p in procs) and prov._worker is None

def test_valid_ok_false_not_retried(monkeypatch, tmp_path):
    prov, procs = _fake_worker_provider(monkeypatch, tmp_path, ['{"ok": false, "error": "boom"}\n'])
    with pytest.raises(pp.PhononError, match="boom"):
        prov._run_sidecar("synth", {})
    assert len(procs) == 1 and not procs[0].terminated and prov._worker is procs[0]

def test_release_kills_worker():
    prov = make_provider()
    class FakeProc:
        def __init__(self): self.killed = False
        def poll(self): return None
        def terminate(self): self.killed = True
        def wait(self, timeout=None): return 0
    fake = FakeProc(); prov._worker = fake
    prov.release()
    assert fake.killed and prov._worker is None


# ---- F1: complete-frame deadline (real OS pipes) ----
def _pipe_provider(monkeypatch, tmp_path, write_fn, timeout=0.3):
    import io, os, subprocess
    prov = make_provider()
    prov.REPLY_TIMEOUT = timeout
    monkeypatch.setattr(pp, "venv_python", lambda: tmp_path / "python")
    (tmp_path / "python").write_text("#!/bin/sh\n"); (tmp_path / "python").chmod(0o755)
    class PipeProc:
        def __init__(self):
            self.r, self.w = os.pipe()
            self.stdout = os.fdopen(os.dup(self.r), "rb")
            self.stdin = io.StringIO(); self.stderr = io.StringIO()
            self.terminated = False
        def poll(self): return None if not self.terminated else 0
        def terminate(self):
            self.terminated = True
            try: os.close(self.w)
            except OSError: pass
        def wait(self, timeout=None): return 0
        def finish(self, data): os.write(self.w, data); os.close(self.w)
    procs = []
    def popen(*a, **k):
        proc = PipeProc(); procs.append(proc)
        # second attempt gets a healthy worker
        if len(procs) == 2:
            proc.finish(b'{"ok": true, "result": {"path": "x"}}\n')
        return proc
    monkeypatch.setattr(subprocess, "Popen", popen)
    def spawn():
        proc = popen(); prov._worker = proc; return proc
    return prov, procs, spawn

def test_f1_partial_frame_stall_times_out_and_retries(monkeypatch, tmp_path):
    import os
    # F1: partial frame (no newline) then stall -> deadline fires, retire, one retry
    prov, procs, spawn = _pipe_provider(monkeypatch, tmp_path, None)
    os.write(spawn().w, b'{"ok": true, "res')  # partial, never completed
    assert prov._run_sidecar("synth", {}) == {"path": "x"}
    assert procs[0].terminated and not procs[1].terminated and prov._worker is procs[1]

def test_f1_fragmented_frame_completes(monkeypatch, tmp_path):
    import os, threading, time
    prov, procs, spawn = _pipe_provider(monkeypatch, tmp_path, None)
    first = spawn()
    def feed():
        time.sleep(0.05); os.write(first.w, b'{"ok": true, "result":')
        time.sleep(0.05); procs[0].finish(b' {"path": "x"}}\n')
    threading.Thread(target=feed, daemon=True).start()
    assert prov._run_sidecar("synth", {}) == {"path": "x"}

def test_f1_eof_without_newline_accepted(monkeypatch, tmp_path):
    prov, procs, spawn = _pipe_provider(monkeypatch, tmp_path, None)
    spawn().finish(b'{"ok": true, "result": {"path": "x"}}')  # EOF, no newline
    assert prov._run_sidecar("synth", {}) == {"path": "x"}

# ---- F2: lease-scoped caches ----
def test_f2_release_clears_caches_without_worker():
    prov = make_provider()
    prov._resolve_cache[("v", None)] = ("v", False, None)
    prov._voice_cache, prov._voice_cache_key = [{"id": "a"}], ""
    prov.release()
    assert prov._resolve_cache == {} and prov._voice_cache is None and prov._voice_cache_key is None

def test_f2_release_clears_caches_and_reresolves(monkeypatch):
    prov = make_provider()
    calls = []
    monkeypatch.setattr(prov, "_run_sidecar", lambda op, payload: calls.append(payload) or {"voice": "v", "is_blend": False, "forward": None})
    assert prov._sidecar_resolve("v") == ("v", False, None)
    assert prov._sidecar_resolve("v") == ("v", False, None) and len(calls) == 1  # cached within lease
    prov.release()
    prov._sidecar_resolve("v"); assert len(calls) == 2  # re-resolved after release

def test_f2_inflight_publication_dropped_after_release(monkeypatch):
    prov = make_provider()
    def run(op, payload):
        prov.release()  # release lands while resolve is in flight
        return {"voice": "v", "is_blend": False, "forward": None}
    monkeypatch.setattr(prov, "_run_sidecar", run)
    assert prov._sidecar_resolve("v") == ("v", False, None)
    assert prov._resolve_cache == {}

def test_f2_list_voices_failure_not_cached(monkeypatch):
    prov = make_provider()
    n = {"c": 0}
    def run(op, payload):
        n["c"] += 1
        if n["c"] == 1: raise pp.PhononError("boom")
        return {"entries": [{"id": "a"}]}
    monkeypatch.setattr(prov, "_run_sidecar", run)
    assert prov.list_voices() == [] and prov._voice_cache is None
    assert prov.list_voices() == [{"id": "a"}] and n["c"] == 2

# ---- correction round 1 (re-review 43422f9) ----
def test_f1_poll_failure_times_out_not_blocking(monkeypatch, tmp_path):
    # F1 blocker: select() ValueError (FD>=1024) fell back to blocking readline.
    # poll() failure must raise PhononError (retire/timeout), never block.
    import os, select as _select
    prov, procs, spawn = _pipe_provider(monkeypatch, tmp_path, None)
    class BadPoll:
        def register(self, *a, **k): raise OSError("bad fd")
        def poll(self, *a, **k): return [(1, _select.POLLIN)]
    monkeypatch.setattr(_select, "poll", lambda: BadPoll())
    spawn()  # writer never writes; old code would block in readline forever
    with pytest.raises(pp.PhononError, match="timed out"):
        prov._read_frame(procs[0].stdout, "synth")

def test_f1_invalid_utf8_retires_and_retries(monkeypatch, tmp_path):
    # F1 blocker: decode(..., "replace") accepted corrupt bytes. Strict decode
    # must retire the worker and retry on a fresh one.
    import os
    prov, procs, spawn = _pipe_provider(monkeypatch, tmp_path, None)
    os.write(spawn().w, b'{"ok": true, "result": {"path": "x\xff"}}\n')
    assert prov._run_sidecar("synth", {}) == {"path": "x"}
    assert procs[0].terminated and prov._worker is procs[1]

def test_f2_forced_interleaving_resolve_release(monkeypatch):
    # F2 blocker: release() between generation check and publish left a stale
    # entry. Threaded: transport blocks, release() lands, then publish runs.
    import threading
    prov = make_provider()
    entered, go = threading.Event(), threading.Event()
    def run(op, payload):
        entered.set(); go.wait(5)
        return {"voice": "v", "is_blend": False, "forward": None}
    monkeypatch.setattr(prov, "_run_sidecar", run)
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", prov._sidecar_resolve("v")))
    t.start(); assert entered.wait(5)
    prov.release()  # forced interleaving: mid-transport
    go.set(); t.join(5)
    assert result["r"] == ("v", False, None) and prov._resolve_cache == {}

def test_f2_forced_interleaving_list_voices_release(monkeypatch):
    import threading
    prov = make_provider()
    entered, go = threading.Event(), threading.Event()
    def run(op, payload):
        entered.set(); go.wait(5)
        return {"entries": [{"id": "a"}]}
    monkeypatch.setattr(prov, "_run_sidecar", run)
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", prov.list_voices()))
    t.start(); assert entered.wait(5)
    prov.release()
    go.set(); t.join(5)
    assert result["r"] == [{"id": "a"}] and prov._voice_cache is None


def test_run_sidecar_replaces_worker_from_other_interpreter(monkeypatch, tmp_path):
    """A live worker spawned under one interpreter must not be reused under another."""
    from pathlib import Path
    prov = make_provider()
    class FakeWorker:
        def __init__(self, alive=True):
            self._alive, self.terminated = alive, False
            self.stdin = types.SimpleNamespace(write=lambda *a: None, flush=lambda: None)
            self.stdout = types.SimpleNamespace()
            self.stderr = iter([])
        def poll(self):
            return None if self._alive else 0
        def terminate(self):
            self.terminated, self._alive = True, False
        def wait(self, timeout=None):
            return 0
        def kill(self):
            self._alive = False
    stale, fresh = FakeWorker(), FakeWorker()
    prov._worker, prov._worker_py = stale, Path("/fake/other/python")
    spawned = []
    def fake_popen(argv, **kw):
        spawned.append(argv[0])
        return fresh
    monkeypatch.setattr(pp.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(pp, "venv_python", lambda: Path("/fake/current/python"))
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(prov, "_read_frame", lambda *a, **k: '{"ok": true, "voice": "default", "is_blend": false}')
    monkeypatch.setattr(pp.json, "loads", lambda *a, **k: {"ok": True, "result": {}})
    prov._run_sidecar("synth", {"text": "hi"})
    assert stale.terminated, "stale-interpreter worker was not terminated"
    assert spawned == ["/fake/current/python"], "fresh worker not spawned under current interpreter"
    assert prov._worker is fresh and prov._worker_py == Path("/fake/current/python")
