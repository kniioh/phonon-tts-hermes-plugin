"""Unit tests for phonon-tts: settings resolution/precedence, rewrites forwarding, voice
resolution, model aliases, speed mapping, gated-error mapping, catalog parsing, synthesize
subprocess behavior (mocked — no live ptts, no network)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from phonon_tts import phonon_provider as pp


def make_provider(**settings):
    return pp.PhononTTSProvider(lambda key, default=None: settings.get(key, default))


def flag_value(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def has_pair(argv, flag, value):
    return flag in argv and argv[argv.index(flag) + 1] == value


# ---- settings resolution / precedence -------------------------------------------------------

def test_defaults_build_expected_argv():
    argv = make_provider().build_argv("hello", "/tmp/x.wav")
    assert flag_value(argv, "-m") == pp.DEFAULT_MODEL
    assert flag_value(argv, "-v") == "default"
    assert flag_value(argv, "--lang") == "en"
    assert flag_value(argv, "--rewrites") == "all"          # our default, not ptts' `default`
    assert flag_value(argv, "-t") == "0.3"
    assert flag_value(argv, "--quant") == "q8"
    assert argv[-1] == "hello"
    for off in ("-s", "--cfg-coef", "--threads", "--device", "--voice-catalog", "--condition"):
        assert off not in argv


def test_settings_then_per_call_precedence():
    prov = make_provider(checkpoint="40m-en", voice="Zoey", temperature=0.7, seed=7, threads=2,
                         device="cpu", quant="none", cfg_coef=1.5)
    argv = prov.build_argv("hi", "/tmp/x.wav")
    assert flag_value(argv, "-m") == "hf://gradium/phonon-40m-en"   # alias expanded
    assert flag_value(argv, "-v") == "Zoey"
    assert flag_value(argv, "-t") == "0.7"
    assert flag_value(argv, "-s") == "7"
    assert flag_value(argv, "--threads") == "2"
    assert flag_value(argv, "--device") == "cpu"
    assert "--cfg-coef" not in argv  # catalog voice Zoey: non-1.0 cfg needs source audio, dropped
    path_prov = make_provider(voice="/tmp/voice.wav", cfg_coef=1.5)
    assert flag_value(path_prov.build_argv("hi", "/tmp/x.wav"), "--cfg-coef") == "1.5"
    assert "--quant" not in argv                                    # quant: none -> omitted
    over = prov.build_argv("hi", "/tmp/x.wav", voice="Harper", model="31m-en")
    assert flag_value(over, "-v") == "Harper"                       # per-call wins
    assert flag_value(over, "-m") == "hf://gradium/phonon-31m-en"   # per-call wins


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
    # A configured model flows all the way through to --lang.
    assert flag_value(make_provider(checkpoint="40m-pt").build_argv("h", "/t.wav"), "--lang") == "pt"


# ---- rewrites forwarding ----------------------------------------------------------------------

def test_rewrites_default_is_all_and_forwarded():
    assert has_pair(make_provider().build_argv("h", "/t.wav"), "--rewrites", "all")


def test_rewrites_setting_forwarded():
    for value in ("default", "none", "numbers,times,dates"):
        assert has_pair(make_provider(rewrites=value).build_argv("h", "/t.wav"), "--rewrites", value)


def test_rewrites_invalid_rejected():
    with pytest.raises(pp.PhononError, match="invalid Phonon rewrites"):
        make_provider(rewrites="all; rm -rf /").build_argv("h", "/t.wav")


# ---- voice resolution ---------------------------------------------------------------------------

CATALOG = [{"id": "Zoey", "display": "Zoey", "language": "en", "voice_id": "NbpkqMVS3CJeq2j8"},
           {"id": "Harper", "display": "Harper", "language": "en", "voice_id": "4SZHfMpw-p46Ywgs"}]


def catalog_provider(catalog, **settings):
    prov = make_provider(**settings)
    prov.list_voices = lambda: catalog  # no subprocess in unit tests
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
    assert flag_value(make_provider().build_argv("h", "/t.wav", speed=1.5), "--condition") \
        == "duration_delta=-0.333"


def test_settings_speed_resolves_and_defaults_to_no_flag():
    assert make_provider()._speed() == 1.0
    assert "--condition" not in make_provider().build_argv("h", "/t.wav")
    assert flag_value(make_provider(speed=1.5).build_argv("h", "/t.wav"), "--condition") \
        == "duration_delta=-0.333"


def test_per_call_speed_wins_over_settings_speed():
    assert flag_value(make_provider(speed=1.5).build_argv("h", "/t.wav", speed=0.5), "--condition") \
        == "duration_delta=1.0"
    assert "--condition" not in make_provider(speed=1.5).build_argv("h", "/t.wav", speed=1.0)


def test_bad_settings_speed_falls_back_to_1_0():
    for bad in (0, -1.0, "fast", None):
        assert make_provider(speed=bad)._speed() == 1.0
        assert "--condition" not in make_provider(speed=bad).build_argv("h", "/t.wav")


# ---- error mapping ---------------------------------------------------------------------------------

GATED_STDERR = (
    "2026-12-20T22:31:17Z INFO resolving checkpoint on the Hugging Face Hub "
    'repo="gradium/phonon-40m-multilingual" revision="main"\n'
    "Error: cannot fetch `config.json` from hf://gradium/phonon-40m-multilingual: Forbidden: "
    "Access to model gradium/phonon-40m-multilingual is restricted and you are not in the "
    "authorized list. Visit https://huggingface.co/gradium/phonon-40m-multilingual to ask for "
    "access. (url=..., error_code=GatedRepo). If the repo is gated, accept its terms on "
    "huggingface.co and run `hf auth login` or set HF_TOKEN.\n")

VOICE_STDERR = ("2026-12-20T22:31:01Z INFO model loaded\n"
                "Error: no voice 'NoSuchVoice999': the model has default, and --list-voices "
                "lists the catalog's\n")


def test_gated_error_is_actionable():
    err = pp.map_ptts_error(GATED_STDERR, model="hf://gradium/phonon-40m-multilingual",
                            voice="default", rc=1)
    msg = str(err)
    assert "gated on Hugging Face" in msg
    assert "https://huggingface.co/gradium/phonon-40m-multilingual" in msg
    assert "hf auth login" in msg


def test_voice_and_generic_error_mapping():
    err = pp.map_ptts_error(VOICE_STDERR, model="hf://x", voice="NoSuchVoice999", rc=1)
    assert "does not know voice" in str(err) and "--list-voices" in str(err)
    err2 = pp.map_ptts_error("INFO warm\nError: boom", model="hf://x", voice="default", rc=2)
    assert "boom" in str(err2) and "exit 2" in str(err2)
    assert "exit 3" in str(pp.map_ptts_error("", model="hf://x", voice="d", rc=3))


def test_catalog_parsing_skips_log_noise():
    stdout = ("Zoey\ten\tNbpkqMVS3CJeq2j8\tPlayful, upbeat voice.\n"
              "Easton\ten\tLMDIYE0Oa377Qh6Z\n"
              "badline without tabs\n"
              "\n")
    parsed = pp.parse_voice_catalog(stdout)
    assert [e["id"] for e in parsed] == ["Zoey", "Easton"]
    assert parsed[0]["voice_id"] == "NbpkqMVS3CJeq2j8" and parsed[0]["language"] == "en"
    assert "description" in parsed[0] and "description" not in parsed[1]


# ---- synthesize (mocked subprocess) -----------------------------------------------------------------

class FakeProc:
    def __init__(self, rc=0, stderr="", payload=1024):
        self.returncode, self.stderr, self.stdout = rc, stderr, ""
        self.payload = payload


def install_fake_run(monkeypatch, make_proc):
    calls = []

    def fake_run(argv, capture_output=False, text=False, timeout=None):
        calls.append(list(argv))
        proc = make_proc()
        out_path = argv[argv.index("-o") + 1]
        if proc.returncode == 0:
            Path(out_path).write_bytes(b"RIFF" + b"\0" * max(0, proc.payload - 4))
        return proc

    monkeypatch.setattr(pp.subprocess, "run", fake_run)
    monkeypatch.setattr(pp.shutil, "which", lambda name: "/opt/homebrew/bin/ptts")
    return calls


def test_synthesize_writes_wav_and_forces_extension(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    calls = install_fake_run(monkeypatch, lambda: FakeProc())
    written = prov.synthesize("Hello world", str(tmp_path / "reply.mp3"), voice="Zoey")
    assert written == str(tmp_path / "reply.wav")            # real extension in the returned path
    wav = Path(written)
    assert wav.is_file() and wav.stat().st_size > 44
    assert not Path(str(wav) + ".part").exists()             # temp replaced, not left behind
    assert flag_value(calls[0], "-v") == "Zoey"


def test_synthesize_gated_failure_is_actionable(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG, checkpoint="40m-multilingual")
    install_fake_run(monkeypatch, lambda: FakeProc(rc=1, stderr=GATED_STDERR))
    with pytest.raises(pp.PhononError, match="gated on Hugging Face"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))
    assert not Path(str(tmp_path / "reply.wav") + ".part").exists()  # no orphan temp


def test_synthesize_empty_output_fails(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    install_fake_run(monkeypatch, lambda: FakeProc(payload=0))  # file exists but header-only
    with pytest.raises(pp.PhononError, match="no audio"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


def test_synthesize_without_ptts_raises(tmp_path, monkeypatch):
    prov = catalog_provider(CATALOG)
    monkeypatch.setattr(pp.shutil, "which", lambda name: None)
    with pytest.raises(pp.PhononError, match="brew install gradium-ai/tap/ptts"):
        prov.synthesize("Hello", str(tmp_path / "reply.wav"))


def test_is_available_is_which_only(monkeypatch):
    monkeypatch.setattr(pp.shutil, "which", lambda name: "/opt/homebrew/bin/ptts" if name == "ptts" else None)
    assert make_provider().is_available() is True
    monkeypatch.setattr(pp.shutil, "which", lambda name: None)
    assert make_provider().is_available() is False


def test_list_voices_parses_and_caches(monkeypatch):
    runs = []

    def fake_run(argv, capture_output=False, text=False, timeout=None):
        runs.append(list(argv))
        return types.SimpleNamespace(returncode=0, stdout="Zoey\ten\tNbpkqMVS3CJeq2j8\tHi.\n", stderr="")

    monkeypatch.setattr(pp.subprocess, "run", fake_run)
    prov = make_provider()
    voices = prov.list_voices()
    assert voices == [{"id": "Zoey", "display": "Zoey", "language": "en",
                       "voice_id": "NbpkqMVS3CJeq2j8", "description": "Hi."}]
    prov.list_voices()
    assert len(runs) == 1                                    # cached per catalog setting
    prov2 = make_provider(voice_catalog="hf://me/voices")
    prov2.list_voices()
    assert runs[-1][:2] == ["ptts", "--list-voices"] and "--voice-catalog" in runs[-1]


def test_list_voices_failure_is_empty(monkeypatch):
    monkeypatch.setattr(pp.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no ptts")))
    assert make_provider().list_voices() == []


def test_voice_compatible_opt_in():
    assert make_provider().voice_compatible is False
    assert make_provider(voice_compatible=True).voice_compatible is True


# ---- blend ---------------------------------------------------------------------

def test_blend_averages_and_caches(tmp_path, monkeypatch):
    import numpy as np
    from safetensors.numpy import save_file
    from phonon_tts.blend import blend_voices
    a = tmp_path / "a.safetensors"; b = tmp_path / "b.safetensors"
    save_file({"speaker_wavs": np.full((1, 512, 125), 1.0, dtype=np.float32)}, str(a))
    save_file({"speaker_wavs": np.full((1, 512, 125), 3.0, dtype=np.float32)}, str(b))
    out = blend_voices([{"voice": str(a), "weight": 0.7}, {"voice": str(b), "weight": 0.3}],
                       cache_dir=tmp_path / "cache")
    from safetensors.numpy import load_file
    assert np.allclose(load_file(str(out))["speaker_wavs"], 1.6)
    assert blend_voices([{"voice": str(a), "weight": 0.7}, {"voice": str(b), "weight": 0.3}],
                        cache_dir=tmp_path / "cache") == out
    assert blend_voices([{"voice": str(a), "weight": 0.5}, {"voice": str(b), "weight": 0.5}],
                        cache_dir=tmp_path / "cache") != out


def test_parse_voice_string():
    assert pp.parse_voice_string("Brooklyn") == [{"voice": "Brooklyn", "weight": 1.0}]
    assert pp.parse_voice_string("Brooklyn:0.7+Zoey:0.3") == [
        {"voice": "Brooklyn", "weight": 0.7}, {"voice": "Zoey", "weight": 0.3}]
    assert pp.parse_voice_string("Brooklyn+Zoey") == [
        {"voice": "Brooklyn", "weight": 1.0}, {"voice": "Zoey", "weight": 1.0}]
