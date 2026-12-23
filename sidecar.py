"""Sidecar entry point, run ONLY by the phonon-venv Python (never Hermes').

Long-lived worker: ``python sidecar.py --worker`` reads one JSON request per
line on stdin and writes one JSON result per line on stdout. One ``ptts.TTS``
engine is cached per constructor settings (ctor minus ``conditions``) and
reused across requests; only ``set_conditions``/``synth`` change per render.
A one-shot mode (``python sidecar.py <op>`` + one JSON payload on stdin) is
kept for status probes. All ptts/numpy/safetensors/huggingface_hub imports
live here and in blend.py.
"""
from __future__ import annotations
import json, os, sys, wave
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

def _is_direct(entry):
    return str(entry["voice"]).endswith(".safetensors") and Path(str(entry["voice"])).is_file()

def _resolve(voice, voice_catalog):
    """-> (voice_arg, is_blend, forward_catalog)

    The single effective catalog is ``voice_catalog`` (the provider's one
    setting, forwarded in every payload). It is validated before any work
    whenever it is explicit — even for ``default`` and single named voices.
    Direct ``.safetensors`` paths never touch the catalog.
    """
    if "+" in voice or ":" in voice:
        entries = parse_voice_string(voice)
        if len(entries) > 1:
            if all(_is_direct(e) for e in entries):
                return str(blend_voices(entries)), True, None
            cat = resolve_catalog(voice_catalog)
            return str(blend_voices(entries, catalog=cat)), True, cat.forward
        voice = str(entries[0]["voice"])
    if voice.endswith(".safetensors") and Path(voice).is_file():
        return voice, False, None
    if voice_catalog:
        cat = resolve_catalog(voice_catalog)  # raises on missing/invalid explicit catalog
        if voice != "default" and not voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) and "/" not in voice:
            names = cat.manifest if cat.repo else set(cat.index)
            if voice not in names:
                raise PhononError(f"unknown Phonon voice {voice!r}: not in pinned catalog {cat.pinned or cat.forward!r}")
        return voice, False, cat.forward
    if voice == "default":
        return voice, False, None
    cat = resolve_catalog(None)  # ptts pinned default
    if cat.repo:
        if voice not in cat.manifest and not voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) and "/" not in voice:
            raise PhononError(f"unknown Phonon voice {voice!r}: not in pinned catalog {cat.pinned}")
    elif voice not in cat.index and not voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) and "/" not in voice:
        raise PhononError(f"unknown Phonon voice {voice!r}: not in local catalog")
    return voice, False, cat.forward

class Worker:
    def __init__(self):
        self.engines = {}  # ctor-key (conditions excluded) -> ptts.TTS

    def _engine(self, ctor):
        key = json.dumps({k: v for k, v in ctor.items() if k != "conditions"}, sort_keys=True)
        if key not in self.engines:
            import ptts
            work = dict(ctor)  # never mutate caller's ctor: conditions must survive for set_conditions
            model = work.pop("model"); work.pop("conditions", None)
            tts = ptts.TTS(model, **work)
            if os.environ.get("PHONON_TRACE"): print(f"engine {id(tts)}", file=sys.stderr, flush=True)
            self.engines[key] = tts
        return self.engines[key]

    def handle(self, op, payload):
        import ptts
        if op == "voices":
            key = payload.get("voice_catalog") or ""
            if key:
                pinned = effective_voice_catalog(key)  # fatal if invalid: no fallback
                raw = ptts.catalog_voices(catalog=pinned)
            else:
                try: raw = ptts.catalog_voices(catalog=ptts.DEFAULT_VOICE_CATALOG)
                except TypeError: raw = ptts.catalog_voices()
            return {"entries": [{"id": v["name"], "display": v["name"], "language": v.get("language"),
                "voice_id": v.get("voice_id"), "description": v.get("description")} for v in raw]}
        if op == "resolve":
            voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None)
            return {"voice": voice, "is_blend": is_blend, "forward": forward}
        if op == "synth":
            if payload.get("is_blend"):
                # Raw weighted expression: materialize here, direct paths skip catalog.
                voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None)
            else:
                voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None)
            ctor = dict(payload["ctor"]); kwargs = dict(payload["kwargs"])
            if forward and "voice_catalog" not in ctor: ctor["voice_catalog"] = forward
            if payload.get("threads"): ptts.set_num_threads(payload["threads"])
            tts = self._engine(ctor)
            if "conditions" in ctor: tts.set_conditions(ctor["conditions"])
            else: tts.set_conditions({})
            if is_blend:
                tts.add_voice(Path(voice).stem, voice); kwargs["voice"] = Path(voice).stem
            else:
                kwargs["voice"] = voice  # normalized single voice (e.g. Zoey:1 -> Zoey)
            import numpy as np
            pcm = np.clip(tts.synth(payload["text"], **kwargs), -1.0, 1.0)
            pcm = (pcm * 32767).astype("<i2")
            path = Path(payload["output"])
            if path.suffix.lower() != ".wav": path = path.with_suffix(".wav")
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000); wf.writeframes(pcm.tobytes())
            return {"path": str(path)}
        raise PhononError(f"unknown op {op}")

def worker_loop():
    worker = Worker()
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try:
            req = json.loads(line)
            result = worker.handle(req["op"], req.get("payload", {}))
            print(json.dumps({"ok": True, "result": result}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), flush=True)

def main(argv):
    if len(argv) > 1 and argv[1] == "--worker":
        worker_loop(); return
    op = argv[1]
    payload = json.load(sys.stdin)
    print(json.dumps(Worker().handle(op, payload)))

if __name__ == "__main__":
    try: main(sys.argv)
    except Exception as exc: print(str(exc), file=sys.stderr); raise SystemExit(1)
