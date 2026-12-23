"""Phonon daemon server — runs ONLY in the phonon service venv (never Hermes').

One long-lived ``Worker`` caches one ``ptts.TTS`` engine per constructor
settings (ctor minus ``conditions``) and reuses it across requests; only
``set_conditions``/``synth`` change per render. Served on the loopback
interface as JSON/bytes HTTP:

    GET  /health                    {"ok": true, "sample_rate": 24000}
    GET  /v1/voices?voice_catalog=  {"entries": [...]}
    POST /v1/resolve                {"voice", "voice_catalog"} -> {"voice", "is_blend", "forward"}
    POST /v1/audio/speech           {"text", "voice", "ctor", "kwargs", "voice_catalog",
                                     "threads", "response_format": "wav"|"pcm"} -> WAV bytes / raw PCM

All ptts/numpy/safetensors/huggingface_hub imports live here and in blend.py.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import threading
import time
import wave
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import blend_voices, effective_voice_catalog, resolve_catalog  # noqa: E402

SAMPLE_RATE = 24000
MAX_BODY_BYTES = 1024 * 1024
log = logging.getLogger("phonon_server")


class PhononError(RuntimeError):
    """Daemon-side error; the provider maps it onto its own PhononError."""


# Kept local: the daemon venv has no Hermes `agent` package, so the
# provider's copy cannot be imported here. Identical semantics.
def parse_voice_string(value):
    entries = []
    for part in value.split("+"):
        part = part.strip()
        if not part:
            continue
        name, _, weight = part.partition(":")
        entries.append({"voice": name.strip(), "weight": float(weight) if weight.strip() else 1.0})
    if not entries:
        raise PhononError(f"empty voice string {value!r}")
    return entries


def _env_int(name, default):
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


def _abs(v, cwd=None):
    p = Path(v)
    return str(p if p.is_absolute() else (Path(cwd) / p if cwd else p))


def _is_direct(entry, cwd=None):
    """Direct .safetensors file? Relative paths resolve against the
    caller's cwd (forwarded in the request), not the daemon's."""
    return str(entry["voice"]).endswith(".safetensors") and Path(_abs(entry["voice"], cwd)).is_file()


def _check_known(cat, voice, *, explicit):
    """Named (non-path, non-default) voices must be in the catalog."""
    if voice == "default" or voice.endswith((".safetensors", ".wav", ".mp3", ".flac", ".ogg")) or "/" in voice:
        return
    names = cat.manifest if cat.repo else set(cat.index)
    if voice in names:
        return
    if explicit:
        raise PhononError(f"unknown Phonon voice {voice!r}: not in pinned catalog {cat.pinned or cat.forward!r}")
    if cat.repo:
        raise PhononError(f"unknown Phonon voice {voice!r}: not in pinned catalog {cat.pinned}")
    raise PhononError(f"unknown Phonon voice {voice!r}: not in local catalog")


def _resolve(voice, voice_catalog, cwd=None):
    """-> (voice_arg, is_blend, forward_catalog)

    The single effective catalog is ``voice_catalog`` (the provider's one
    setting, forwarded in every payload). It is validated before any work
    whenever it is explicit — even for ``default`` and single named voices.
    Direct ``.safetensors`` paths never touch the catalog. Relative paths
    resolve against ``cwd`` (the caller's working directory), not the
    daemon's, and are absolutized before returning so the daemon's later
    file reads hit the same file.
    """
    if "+" in voice or ":" in voice:
        entries = parse_voice_string(voice)
        if len(entries) > 1:
            if all(_is_direct(e, cwd) for e in entries):
                return str(blend_voices([{**e, "voice": _abs(e["voice"], cwd)} for e in entries])), True, None
            # Mixed blend: normalize every existing direct file against the
            # caller's cwd before dispatching, else the blender resolves
            # it under the daemon's cwd (wrong file, or BlendError).
            norm = [{**e, "voice": _abs(e["voice"], cwd)} if _is_direct(e, cwd) else e for e in entries]
            cat = resolve_catalog(voice_catalog)
            return str(blend_voices(norm, catalog=cat)), True, cat.forward
        voice = str(entries[0]["voice"])
    if voice.endswith(".safetensors") and _is_direct({"voice": voice}, cwd):
        return _abs(voice, cwd), False, None
    if voice_catalog:
        cat = resolve_catalog(voice_catalog)  # raises on missing/invalid explicit catalog
        _check_known(cat, voice, explicit=True)
        return voice, False, cat.forward
    if voice == "default":
        return voice, False, None
    cat = resolve_catalog(None)  # ptts pinned default
    _check_known(cat, voice, explicit=False)
    return voice, False, cat.forward


class Worker:
    def __init__(self, max_engines=None, idle_evict_seconds=None):
        # Idle eviction: after idle_evict_seconds with no synth hit,
        # evict ALL resident engines (close() best-effort) and load
        # fresh. A background sweeper (serve) evicts on a timer; the
        # PHONON_IDLE_EVICT_SECONDS
        # (daemon env) or a per-request payload value sets it; default 900.
        # 0 disables eviction (engines stay warm at ~250 MB each). Bad or
        # negative values fall back to 900.
        if idle_evict_seconds is None:
            idle_evict_seconds = _env_int("PHONON_IDLE_EVICT_SECONDS", 900)
        self.idle_evict_seconds = idle_evict_seconds if isinstance(idle_evict_seconds, int) and idle_evict_seconds >= 0 else 900
        self._last_used = {}  # ctor-key -> monotonic time of last synth hit
        # LRU resident-engine cap: RSS is per-engine runtime (~426 MB for
        # one q8 engine), not weight size, so unbounded ctor keys grow
        # the daemon without bound. PHONON_MAX_ENGINES (daemon env) sets
        # it; default 2. An evicted engine reloads on next use (~1 s).
        if max_engines is None:
            max_engines = _env_int("PHONON_MAX_ENGINES", 2)
        self.max_engines = max(1, max_engines)
        self.engines = OrderedDict()  # ctor-key (conditions excluded) -> ptts.TTS, LRU-first
        # One render lock per engine key: set_conditions is engine-global
        # and ptts is not re-entrant, so same-engine renders serialize
        # while different engines render in parallel. Guard creates
        # lock entries atomically; entries are never removed.
        self._locks = {}
        self._locks_guard = threading.Lock()
        self._threads_lock = threading.Lock()  # daemon-wide thread policy, set once
        # Daemon-wide thread policy, captured from the first render's
        # request (0 = native default). Set once, before any engine loads.
        self._threads = 0
        self._threads_set = False

    @staticmethod
    def _key(ctor):
        return json.dumps({k: v for k, v in ctor.items() if k != "conditions"}, sort_keys=True)

    def _lock_for(self, key):
        with self._locks_guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def _engine(self, ctor, key=None):
        # Callers hold this engine's per-engine lock (synth). Eviction
        # below takes the evicted engine's own lock, so close() never
        # runs mid-render on it; a busy LRU candidate is skipped and
        # the cap is exceeded temporarily rather than closing live.
        if key is None:
            key = self._key(ctor)
        if key in self.engines:
            with self._locks_guard:
                if key in self.engines:  # recheck: an evictor may have popped it
                    self.engines.move_to_end(key)  # reuse hit: now most-recently-used
                    self._last_used[key] = time.monotonic()
                    return self.engines[key]
        import ptts
        work = dict(ctor)  # never mutate caller's ctor: conditions must survive for set_conditions
        model = work.pop("model")
        work.pop("conditions", None)
        tts = ptts.TTS(model, **work)
        if os.environ.get("PHONON_TRACE"):
            print(f"engine {id(tts)}", file=sys.stderr, flush=True)
        with self._locks_guard:
            self.engines[key] = tts
            self._last_used[key] = time.monotonic()
        self._evict(key)
        return self.engines[key]

    @staticmethod
    def _close(engine):
        close = getattr(engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass  # eviction must not fail the render that triggered it

    def _pop_locked(self, cand):
        with self._locks_guard:
            engine = self.engines.pop(cand, None)
            self._last_used.pop(cand, None)
        return engine

    def _evict_idle(self, current_key, now=None):
        """Evict-all: if the most recent synth hit is older than
        idle_evict_seconds, drop every resident engine. Called before
        rendering, under the current engine's lock (so current_key is
        closed under its held lock); other engines are closed only if
        their lock is free — a mid-render engine is never closed. 0
        disables. Returns True if anything was evicted."""
        if self.idle_evict_seconds <= 0 or not self.engines:
            return False
        now = time.monotonic() if now is None else now
        with self._locks_guard:
            stamps = [self._last_used[k] for k in self.engines if k in self._last_used]
            keys = list(self.engines)
        if not stamps or now - max(stamps) <= self.idle_evict_seconds:
            return False
        evicted = False
        for cand in keys:
            if cand == current_key:
                engine = self._pop_locked(cand)
            else:
                lock = self._lock_for(cand)
                if not lock.acquire(blocking=False):
                    continue  # mid-render: leave it; next idle synth retries
                try:
                    engine = self._pop_locked(cand)
                finally:
                    lock.release()
            if engine is not None:
                self._close(engine)
                evicted = True
                if os.environ.get("PHONON_TRACE"):
                    print(f"idle evict {cand}", file=sys.stderr, flush=True)
        return evicted

    def _evict(self, keep_key):
        """Evict LRU engines over the cap, each under its own per-engine
        lock. A candidate whose lock is held (mid-render) is skipped:
        the cap is exceeded temporarily rather than closing a live engine."""
        while True:
            with self._locks_guard:
                if len(self.engines) <= self.max_engines:
                    return
                candidates = [k for k in self.engines if k != keep_key]
            evicted = None
            for cand in candidates:
                lock = self._lock_for(cand)
                if lock.acquire(blocking=False):
                    try:
                        with self._locks_guard:
                            evicted = self.engines.pop(cand, None)
                            self._last_used.pop(cand, None)
                        if evicted is not None:
                            self._close(evicted)
                    finally:
                        lock.release()
                    if evicted is not None:
                        break
            if evicted is None:
                return  # every candidate busy; retry on the next insert

    def handle(self, op, payload):
        """-> ("json", dict) | ("wav", bytes) | ("pcm", bytes)"""
        import ptts
        if op == "voices":
            key = payload.get("voice_catalog") or ""
            if key:
                pinned = effective_voice_catalog(key)  # fatal if invalid: no fallback
                raw = ptts.catalog_voices(catalog=pinned)
            else:
                try:
                    raw = ptts.catalog_voices(catalog=ptts.DEFAULT_VOICE_CATALOG)
                except TypeError:
                    raw = ptts.catalog_voices()
            return "json", {"entries": [{"id": v["name"], "display": v["name"], "language": v.get("language"),
                                         "voice_id": v.get("voice_id"), "description": v.get("description")} for v in raw]}
        if op == "resolve":
            voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None, payload.get("cwd"))
            return "json", {"voice": voice, "is_blend": is_blend, "forward": forward}
        if op == "synth":
            voice, is_blend, forward = _resolve(payload["voice"], payload.get("voice_catalog") or None, payload.get("cwd"))
            ctor = dict(payload["ctor"])
            kwargs = dict(payload["kwargs"])
            if forward and "voice_catalog" not in ctor:
                ctor["voice_catalog"] = forward
            # Per-engine lock: renders on different engines proceed in
            # parallel; same-engine renders serialize (set_conditions
            # is engine-global). The key excludes conditions, so two
            # requests differing only in conditions share one lock.
            key = self._key(ctor)
            with self._lock_for(key):
                if "idle_evict_seconds" in payload:
                    try:
                        v = int(payload["idle_evict_seconds"])
                        if v >= 0:
                            self.idle_evict_seconds = v
                    except (TypeError, ValueError):
                        pass  # keep current window on a bad payload value
                # Idle eviction is handled by the background sweeper only
                # (see start_idle_sweeper); no render-path check here.
                # Daemon-wide thread policy only: ptts/xn builds the native
                # pool once at first model load, so per-request threads
                # only change the reported preference, not the pool.
                # Set it once, before any engine loads; requests that omit
                # threads use the daemon default (native, 0). Guarded so
                # two first-renders on different engines cannot race it.
                with self._threads_lock:
                    if not self._threads_set:
                        self._threads = payload.get("threads") or 0
                        ptts.set_num_threads(self._threads)
                        self._threads_set = True
                tts = self._engine(ctor, key)
                tts.set_conditions(ctor.get("conditions", {}))
                if is_blend:
                    tts.add_voice(Path(voice).stem, voice)
                    kwargs["voice"] = Path(voice).stem
                else:
                    kwargs["voice"] = voice  # normalized single voice (e.g. Zoey:1 -> Zoey)
                import numpy as np
                pcm = (np.clip(tts.synth(payload["text"], **kwargs), -1.0, 1.0) * 32767).astype("<i2")
                raw = pcm.tobytes()
                if payload.get("response_format") == "pcm":
                    return "pcm", raw
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(raw)
                return "wav", buf.getvalue()
        raise PhononError(f"unknown op {op}")


class Handler(BaseHTTPRequestHandler):
    worker: Worker  # set by serve()
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep the service log to real errors
        log.debug("%s - %s", self.address_string(), fmt % args)

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, obj):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise PhononError("bad Content-Length")
        if length <= 0 or length > MAX_BODY_BYTES:
            raise PhononError("request body missing or too large")
        try:
            return json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError) as exc:
            raise PhononError("request body is not valid JSON") from exc

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                return self._send_json(HTTPStatus.OK, {"ok": True, "sample_rate": SAMPLE_RATE})
            if parsed.path == "/v1/voices":
                query = parse_qs(parsed.query)
                _, result = self.worker.handle("voices", {"voice_catalog": query.get("voice_catalog", [""])[0]})
                return self._send_json(HTTPStatus.OK, result)
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:
            return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            payload = self._read_json()
            if not isinstance(payload, dict):
                raise PhononError("request body must be a JSON object")
            if parsed.path == "/v1/resolve":
                _, result = self.worker.handle("resolve", payload)
                return self._send_json(HTTPStatus.OK, result)
            if parsed.path == "/v1/audio/speech":
                kind, body = self.worker.handle("synth", payload)
                if kind == "pcm":
                    return self._send(HTTPStatus.OK, body, "audio/pcm")
                return self._send(HTTPStatus.OK, body, "audio/wav")
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:
            log.exception("request failed")
            return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def _trim_memory():
    """Return freed heap arenas to the OS after eviction. glibc-only
    (malloc_trim); macOS keeps RSS at high-water — expected, no-op."""
    if sys.platform != "linux":
        return
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

def start_idle_sweeper(worker, stop=None):
    """Background daemon thread: wakes every min(60, idle_evict_seconds),
    calls worker._evict_idle(None) (evict-all, per-engine locks, never
    mid-render), then trims freed arenas. 0 disables (re-checked each
    wake, so a payload/env change takes effect). Returns the stop Event;
    set it to end the thread. Only sweeps while engines are resident."""
    if stop is None:
        stop = threading.Event()
    def _loop():
        while not stop.is_set():
            interval = worker.idle_evict_seconds
            if not isinstance(interval, int) or interval <= 0:
                stop.wait(60)  # disabled: re-check periodically
                continue
            if not worker.engines:
                stop.wait(60)  # nothing resident: don't wake just to find an empty dict
                continue
            # Wake at the idle deadline (most-recent last-used + interval),
            # not every `interval` from now: a render at t=0 with interval
            # 10 must evict at t=10, not at the first wake after a render.
            try:
                deadline = max(worker._last_used.values()) + interval
                delay = max(0.0, deadline - time.monotonic())
            except Exception:
                delay = min(60, interval)
            if stop.wait(min(60, delay)):
                break
            try:
                if worker._evict_idle(None):
                    _trim_memory()
            except Exception:
                log.exception("idle sweeper eviction failed")
    t = threading.Thread(target=_loop, name="phonon-idle-sweeper", daemon=True)
    t.start()
    return stop

def serve(host: str, port: int) -> None:
    class Server(ThreadingHTTPServer):
        request_queue_size = 32  # bursts of simultaneous profile renders reset clients at the default 5
        daemon_threads = True    # handler threads must not block shutdown

    Handler.worker = Worker()
    stop = start_idle_sweeper(Handler.worker)
    server = Server((host, port), Handler)
    log.info("phonon daemon listening on http://%s:%d", host, port)
    try:
        server.serve_forever()
    finally:
        stop.set()


def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="phonon_server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
