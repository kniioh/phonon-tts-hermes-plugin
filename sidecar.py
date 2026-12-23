"""Sidecar entry point, run ONLY by the phonon-venv Python (never Hermes').

Reads one JSON payload on stdin, prints one JSON result on stdout.
Ops: synth, voices, resolve. All ptts/numpy/safetensors/huggingface_hub
imports live here and in blend.py.
"""
from __future__ import annotations
import json, sys, wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import BlendError, blend_voices, effective_voice_catalog, resolve_catalog
class PhononError(RuntimeError): pass

def parse_voice_string(value):
    entries = []
    for part in value.split("+"):
        part = part.strip()
        if not part: continue
        name, _, weight = part.partition(":")
        entries.append({"voice": name.strip(), "weight": float(weight) if weight.strip() else 1.0})
    if not entries: raise PhononError(f"empty voice string {value!r}")
    return entries

def _resolve(voice, voice_catalog):
    """-> (voice_arg, is_blend, forward_catalog)"""
    if "+" in voice or ":" in voice:
        entries = parse_voice_string(voice)
        if len(entries) > 1:
            if all(str(e["voice"]).endswith(".safetensors") and Path(str(e["voice"])).is_file() for e in entries):
                return str(blend_voices(entries)), True, None
            cat = resolve_catalog(voice_catalog)
            return str(blend_voices(entries, catalog=cat)), True, cat.forward
        voice = str(entries[0]["voice"])
    if voice.endswith(".safetensors") and Path(voice).is_file():
        return voice, False, None
    if voice == "default":
        return voice, False, None
    cat = resolve_catalog(voice_catalog)
    if cat.repo:
        if voice not in cat.manifest and not voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) and "/" not in voice:
            raise PhononError(f"unknown Phonon voice {voice!r}: not in pinned catalog {cat.pinned}")
    elif voice not in cat.index and not voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) and "/" not in voice:
        raise PhononError(f"unknown Phonon voice {voice!r}: not in local catalog")
    return voice, False, cat.forward

def main(argv):
    op = argv[1]
    payload = json.load(sys.stdin)
    import ptts
    if op == "voices":
        key = payload.get("voice_catalog") or ""
        try: pinned = effective_voice_catalog(key) if key else None
        except Exception: pinned = None
        try: raw = ptts.catalog_voices(catalog=pinned or key or ptts.DEFAULT_VOICE_CATALOG)
        except TypeError: raw = ptts.catalog_voices()
        print(json.dumps({"entries": [{"id": v["name"], "display": v["name"], "language": v.get("language"),
            "voice_id": v.get("voice_id"), "description": v.get("description")} for v in raw]}))
    elif op == "resolve":
        voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None)
        print(json.dumps({"voice": voice, "is_blend": is_blend, "forward": forward}))
    elif op == "synth":
        if payload.get("is_blend"):
            voice, is_blend, forward = payload["voice"], True, None
        else:
            voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None)
        ctor = dict(payload["ctor"]); kwargs = dict(payload["kwargs"])
        if forward and "voice_catalog" not in ctor: ctor["voice_catalog"] = forward
        if payload.get("threads"): ptts.set_num_threads(payload["threads"])
        conditions = ctor.pop("conditions", None); model = ctor.pop("model")
        tts = ptts.TTS(model, **ctor)
        if conditions: tts.set_conditions(conditions)
        if is_blend:
            tts.add_voice(Path(voice).stem, voice); kwargs["voice"] = Path(voice).stem
        import numpy as np
        pcm = np.clip(tts.synth(payload["text"], **kwargs), -1.0, 1.0)
        pcm = (pcm * 32767).astype("<i2")
        path = Path(payload["output"])
        if path.suffix.lower() != ".wav": path = path.with_suffix(".wav")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000); wf.writeframes(pcm.tobytes())
        print(json.dumps({"path": str(path)}))
    else: raise SystemExit(f"unknown op {op}")

if __name__ == "__main__":
    try: main(sys.argv)
    except Exception as exc: print(str(exc), file=sys.stderr); raise SystemExit(1)
