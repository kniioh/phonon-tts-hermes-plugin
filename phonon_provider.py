"""Hermes TTS provider through the ``ptts`` Python API (Phonon, by Gradium).

One long-lived sidecar worker holds one cached ``ptts.TTS`` instance per
(model, lang, rewrites, quant, device, voice_catalog); each chunk calls ``synth()`` and the float32 waveform is written as a 24 kHz mono
int16 WAV (same output shape as the CLI). Model weights download on first use
into the shared Hugging Face cache; inference is local.

API shape (ptts 0.10.0): ``ptts.TTS(model, lang=..., rewrites=..., quant=...,
device=...)``; ``synth(text, voice=..., temperature=..., seed=..., cfg_coef=...)``
-> float32 ndarray; ``set_conditions({"duration_delta": ...})`` for speed;
``ptts.catalog_voices()`` for the voice catalog.
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from agent.tts_provider import TTSProvider

Setting = Callable[[str, Any], Any]
logger = logging.getLogger(__name__)

MAX_TEXT_HINT = 4000       # Hermes pre-chunks; this only guards against pathological input

DEFAULT_MODEL = "31m-en"
DEFAULT_VOICE = "default"
DEFAULT_REWRITES = "all"   # ptts' own default is `default`; we ship `all` (see README)
DEFAULT_TEMPERATURE = 0.3
DEFAULT_QUANT = "q8"       # 31m-en ships model.q8.gguf; `q8` matches it (verified)

# Model aliases -> Hugging Face repos (issue #130). The 40m-multilingual repo is gated
# (CC BY-NC): access must be accepted on huggingface.co before ptts can fetch it.
MODEL_ALIASES = {
    "31m-en": "hf://gradium/phonon-31m-en",
    "40m-en": "hf://gradium/phonon-40m-en",
    "40m-fr": "hf://gradium/phonon-40m-fr",
    "40m-de": "hf://gradium/phonon-40m-de",
    "40m-es": "hf://gradium/phonon-40m-es",
    "40m-pt": "hf://gradium/phonon-40m-pt",
    "40m-multilingual": "hf://gradium/phonon-40m-multilingual",
}
GATED_MODELS = frozenset({"hf://gradium/phonon-40m-multilingual"})
_MODEL_LANG = re.compile(r"-(en|fr|de|es|pt|ar|hi|ko|pl|sv|fi|no|it|nl|ja)(?:@|$)")
# `default` | `all` | `none` | comma-separated rule names (letters/digits/dots/dashes).
_REWRITES_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:,[A-Za-z0-9._-]+)*$")
_VOICE_PATHISH = (".safetensors", ".wav", ".mp3", ".flac", ".ogg")

# Speed -> duration_delta (ptts conditioner). Measured on ptts 0.10.0 (fixed seed, 4.24 s
# baseline): delta -0.25 -> 3.76 s, -0.5/-1 -> 3.36 s, +0.5/+1 -> 4.80 s, +2 -> 5.12 s.
# Sign: positive delta = longer (slower), negative = shorter (faster). The response is
# soft and saturating (about 0.8x..1.25x around neutral), so the delta is clamped to the
# measured responsive band and the README documents that speed is a nudge, not a clock.
DELTA_MIN, DELTA_MAX = -0.5, 2.0


class PhononError(RuntimeError):
    """A ptts invocation failed, or a setting/voice is unusable."""


def venv_python() -> Path:
    """Sidecar Python: $PHONON_PYTHON, else <hermes home>/phonon-venv/bin/python.

    The home resolves through Hermes' contextvar override first
    (``hermes_constants.get_hermes_home()``): the WebUI scopes a request
    via that override only, leaving the HERMES_HOME env var at the
    launch home. Env var / ~/.hermes are fallbacks for standalone use.
    """
    override = os.environ.get("PHONON_PYTHON")
    if override:
        return Path(override).expanduser()
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home()).expanduser()
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()
    return home / "phonon-venv" / "bin" / "python"


def sidecar_script() -> Path:
    return Path(__file__).resolve().parent / "sidecar.py"


def resolve_model(model: Optional[str]) -> str:
    """Settings/per-call model -> a value ptts accepts (alias expanded, rest verbatim)."""
    raw = (model or "").strip() or DEFAULT_MODEL
    if raw in MODEL_ALIASES:
        return MODEL_ALIASES[raw]
    if raw.startswith("hf://") or "/" in raw or raw.startswith(".") or Path(raw).is_dir():
        return raw  # an HF repo (hf://owner/name[@rev]) or a local checkpoint directory
    raise PhononError(f"unknown Phonon model {model!r}: use an alias "
                      f"({', '.join(sorted(MODEL_ALIASES))}), an hf:// repo, or a local directory")


def auto_lang(model: str, configured: Optional[str]) -> str:
    """``--lang`` is required by ptts: explicit setting wins, else the model name's language
    suffix (phonon-40m-fr -> fr), else ``en``. ``none`` passes through (raw tokenizer text)."""
    explicit = (configured or "").strip()
    if explicit:
        return explicit
    repo = (model.split("/")[-1]).split("@")[0]
    match = _MODEL_LANG.search(repo)
    return match.group(1) if match else "en"


def resolve_rewrites(value: Optional[str]) -> str:
    raw = (value or "").strip() or DEFAULT_REWRITES
    if not _REWRITES_RE.match(raw):
        raise PhononError(f"invalid Phonon rewrites {value!r}: use 'default', 'all', 'none', "
                          "or comma-separated rule names (e.g. 'numbers,times')")
    return raw


def duration_delta(speed: Optional[float]) -> Optional[float]:
    """Map a speed multiplier onto ptts' ``duration_delta`` conditioner (None = leave default).

    A speed of *s* means "aim for 1/s of the duration", so the requested relative duration
    change is ``1/s - 1``. Verified sign: negative delta shortens, positive lengthens; the
    effect saturates, hence the clamp (see DELTA_MIN/DELTA_MAX note above)."""
    if speed is None:
        return None
    try:
        value = float(speed)
    except (TypeError, ValueError):
        return None
    if value <= 0 or abs(value - 1.0) < 1e-9:
        return None
    delta = (1.0 / value) - 1.0
    return round(max(DELTA_MIN, min(DELTA_MAX, delta)), 3)


def parse_voice_string(value: str) -> list[dict[str, object]]:
    """``"Brooklyn"`` -> single; ``"Brooklyn:0.7+Zoey:0.3"`` -> weighted blend;
    bare names default to weight 1.0 (``"Brooklyn+Zoey"`` = 50/50)."""
    entries: list[dict[str, object]] = []
    for part in value.split("+"):
        part = part.strip()
        if not part:
            continue
        name, _, weight = part.partition(":")
        entries.append({"voice": name.strip(),
                        "weight": float(weight) if weight.strip() else 1.0})
    if not entries:
        raise PhononError(f"empty voice string {value!r}")
    return entries


def _voice_pathish(chosen: str) -> bool:
    return chosen.endswith(_VOICE_PATHISH) or "/" in chosen


class PhononTTSProvider(TTSProvider):
    """``tts.provider: phonon``. Settings live under ``plugins.entries.phonon-tts.settings``.

    The checkpoint setting is named ``checkpoint`` (ptts' own term) because Hermes plugin settings
    reserve the bare key ``model`` (`_PLUGIN_SETTING_RESERVED_ROOTS`).

    Precedence: per-call kwargs (``tts.voice`` / ``tts.model`` / ``tts.speed`` from
    ``speech.synthesis.plugins._plugin_voice_kwargs``) > plugin settings > defaults."""

    REPLY_TIMEOUT = 60  # s, bound on the COMPLETE reply frame per attempt (F1)

    def __init__(self, setting: Setting):
        self._setting = setting
        self._cache_generation = 0  # F2: bumped by release(); stale in-flight cache writes are dropped
        self._voice_cache: Optional[list[dict[str, Any]]] = None
        self._voice_cache_key: Optional[str] = None
        self._lock = threading.RLock()
        self._worker = None
        self._worker_py: Optional[Path] = None  # interpreter the live worker was spawned with
        self._worker_lock = threading.Lock()
        self._resolve_cache: dict = {}
        self._warming = False
        self._warm_lock = threading.Lock()

    # ---- identity ---------------------------------------------------------------------------
    @property
    def name(self) -> str:
        return "phonon"

    @property
    def display_name(self) -> str:
        return "Phonon (local, ptts)"

    # ---- availability -------------------------------------------------------------------------
    def is_available(self) -> bool:
        """Sidecar venv importable (ptts+numpy+safetensors+huggingface_hub).

        Runs a stdlib ``-c`` import probe in the venv Python; no model load,
        no network, picker-safe. A partial venv (interpreter present, deps
        missing) reports False.
        """
        py = venv_python()
        if not py.is_file():
            return False
        try:
            return subprocess.run(
                [str(py), "-c", "import ptts, numpy, safetensors, huggingface_hub"],
                capture_output=True, timeout=10, check=False,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}).returncode == 0
        except Exception:
            return False

    # ---- settings resolution ------------------------------------------------------------------
    def _model(self, model: Optional[str] = None) -> str:
        return resolve_model(model or self._setting("checkpoint", None))

    def default_voice(self) -> Optional[str]:
        return str(self._setting("voice", None) or DEFAULT_VOICE)

    def _catalog(self):
        raise PhononError("catalog resolution lives in the sidecar")

    def _voice(self, voice: Optional[str] = None, *, catalog=None) -> str:
        chosen = (voice or self._setting("voice", None) or DEFAULT_VOICE).strip()
        if "+" in chosen or ":" in chosen:
            entries = parse_voice_string(chosen)
            if len(entries) > 1:
                return chosen  # blend resolved by the sidecar
            chosen = str(entries[0]["voice"])
        if chosen.endswith(".safetensors") and Path(chosen).is_file():
            return chosen  # direct path: no catalog/Hub lookup
        if catalog is not None:
            if catalog.repo:
                if (chosen != DEFAULT_VOICE and not chosen.endswith(_VOICE_PATHISH)
                        and "/" not in chosen and chosen not in catalog.manifest):
                    raise PhononError(f"unknown Phonon voice {chosen!r}: not in pinned "
                                      f"catalog {catalog.pinned} and not the checkpoint's "
                                      f"'{DEFAULT_VOICE}' voice")
            elif (chosen != DEFAULT_VOICE and not chosen.endswith(_VOICE_PATHISH)
                    and "/" not in chosen and chosen not in catalog.index):
                raise PhononError(f"unknown Phonon voice {chosen!r}: not in local "
                                  f"catalog {catalog.forward!r} (missing or escaping child)")
            return chosen
        catalog_entries = self.list_voices()
        if (catalog_entries and chosen != DEFAULT_VOICE and not chosen.endswith(_VOICE_PATHISH)
                and "/" not in chosen
                and chosen not in {e["id"] for e in catalog_entries}
                and chosen not in {e["voice_id"] for e in catalog_entries}):
            raise PhononError(f"unknown Phonon voice {chosen!r}: not a catalog voice name or id "
                              f"({len(catalog_entries)} in the catalog) and not the checkpoint's "
                              f"'{DEFAULT_VOICE}' voice; `ptts.catalog_voices()` lists them")
        # Path-like or checkpoint-bundled names pass through; ptts validates at run time.
        return chosen

    def _rewrites(self) -> str:
        return resolve_rewrites(self._setting("rewrites", None))

    def _temperature(self) -> float:
        try:
            value = float(self._setting("temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError):
            return DEFAULT_TEMPERATURE
        return value if value > 0 else DEFAULT_TEMPERATURE

    def _seed(self) -> Optional[int]:
        try:
            value = int(self._setting("seed", 0) or 0)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _resolve_voice(self, voice: Optional[str] = None):
        """Voice string -> (voice for sidecar, is_blend, forward_catalog).

        Non-trivial resolution (catalog validation, blends) runs in the
        sidecar; direct paths and the checkpoint `default` need none.
        """
        raw = (voice or self._setting("voice", None) or DEFAULT_VOICE).strip()
        entries = parse_voice_string(raw) if ("+" in raw or ":" in raw) else None
        if entries and len(entries) > 1:
            is_direct = all(str(e["voice"]).endswith(".safetensors") and Path(str(e["voice"])).is_file() for e in entries)
            if not is_direct:
                return self._sidecar_resolve(raw)
            return raw, True, None
        if entries:
            v = str(entries[0]["voice"])
            if v.endswith(".safetensors") and Path(v).is_file():
                return v, False, None
            if v == DEFAULT_VOICE:
                # Explicit catalog: preflight-pin it via sidecar resolve so a
                # mutable catalog is validated/pinned before synth; implicit
                # default (no catalog) needs none.
                return self._sidecar_resolve(raw) if self._voice_catalog() else (v, False, None)
            return self._sidecar_resolve(raw)
        if _voice_pathish(raw):
            return raw, False, None
        if raw == DEFAULT_VOICE:
            return self._sidecar_resolve(raw) if self._voice_catalog() else (raw, False, None)
        return self._sidecar_resolve(raw)

    def _sidecar_resolve(self, raw: str):
        # F2: one catalog snapshot for key + payload (no second read); lease-scoped
        # cache: reuse within a lease, release() clears it. Generation check +
        # publish are atomic under _lock, the same lock release() bumps/clears
        # under, so a publication completing after release() is dropped.
        catalog = self._voice_catalog()
        key = (raw, catalog)
        with self._lock:
            if key in self._resolve_cache:
                return self._resolve_cache[key]
            generation = self._cache_generation
        result = self._run_sidecar("resolve", {"voice": raw, "voice_catalog": catalog})
        resolved = (result["voice"], bool(result["is_blend"]), result.get("forward"))
        with self._lock:
            if generation == self._cache_generation:
                self._resolve_cache[key] = resolved
        return resolved

    def _retire_worker(self) -> None:
        """Kill + reap the current worker (unusable: broken framing/EOF)."""
        worker, self._worker = self._worker, None
        self._worker_py = None
        if worker is None or worker.poll() is not None:
            return
        try:
            worker.terminate(); worker.wait(timeout=5)
        except Exception:
            try: worker.kill()
            except Exception: pass
            try: worker.wait(timeout=5)
            except Exception: pass

    def _read_frame(self, stdout, op: str) -> str:
        """Read one newline-terminated reply, bounding the COMPLETE frame (F1).

        Deadline is monotonic and starts after the request flush, per attempt.
        EOF with a partial (newline-less) line is accepted, as before; EOF with
        no data returns "" (broken worker). Non-fd streams (test doubles) fall
        back to plain readline, preserving their existing behaviour.
        """
        try:
            fd = stdout.fileno()
        except Exception:
            raw = stdout.readline()
            if isinstance(raw, bytes):
                try:
                    return raw.decode("utf-8")  # strict: corrupt bytes retire the worker
                except UnicodeDecodeError as exc:
                    raise PhononError(f"sidecar {op}: reply is not valid UTF-8") from exc
            return raw
        deadline = time.monotonic() + self.REPLY_TIMEOUT
        buf = bytearray()
        try:
            poller = select.poll()
            poller.register(fd, select.POLLIN)
        except (OSError, ValueError) as exc:
            raise PhononError(f"sidecar {op} timed out after {self.REPLY_TIMEOUT} s") from exc
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PhononError(f"sidecar {op} timed out after {self.REPLY_TIMEOUT} s")
            try:
                events = poller.poll(int(remaining * 1000))
            except (OSError, ValueError) as exc:
                raise PhononError(f"sidecar {op} timed out after {self.REPLY_TIMEOUT} s") from exc
            if not events:
                raise PhononError(f"sidecar {op} timed out after {self.REPLY_TIMEOUT} s")
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                if buf:
                    break
                raise
            if not chunk:  # EOF: partial line (if any) is a complete reply
                break
            buf.extend(chunk)
            nl = buf.find(b"\n")
            if nl >= 0:
                try:
                    return bytes(buf[:nl + 1]).decode("utf-8")  # strict
                except UnicodeDecodeError as exc:
                    raise PhononError(f"sidecar {op}: reply is not valid UTF-8") from exc
        try:
            return bytes(buf).decode("utf-8")  # strict
        except UnicodeDecodeError as exc:
            raise PhononError(f"sidecar {op}: reply is not valid UTF-8") from exc

    def _run_sidecar(self, op: str, payload: dict) -> dict:
        """One request to the long-lived worker.

        Broken-worker failures (EOF/BrokenPipe) retry once on a fresh worker.
        A valid ``ok:false`` application reply is NOT retried: the healthy
        worker is kept and the caller sees the error (no A->B catalog replay).
        stderr is drained on a daemon thread so a chatty worker cannot fill
        the pipe and deadlock stdout.
        """
        py = venv_python()
        if not py.is_file():
            raise PhononError(f"phonon sidecar venv missing: run `hermes phonon install` ({py})")
        with self._worker_lock:
            # A live worker spawned under a different interpreter (e.g. a
            # warm-up under the launch home) must be replaced, not reused.
            if self._worker is not None and self._worker.poll() is None and self._worker_py != py:
                try:
                    self._worker.terminate(); self._worker.wait(timeout=5)
                except Exception:
                    try: self._worker.kill()
                    except Exception: pass
                self._worker = None
            for attempt in range(2):
                stderr_tail: list[str] = []
                app_error = False
                try:
                    if self._worker is None or self._worker.poll() is not None:
                        self._worker = subprocess.Popen(
                            [str(py), str(sidecar_script()), "--worker"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
                        self._worker_py = py
                        def _drain() -> None:
                            try:
                                for line in self._worker.stderr:  # type: ignore[union-attr]
                                    stderr_tail.append(line.rstrip())
                                    del stderr_tail[:-20]
                            except Exception:
                                pass
                        threading.Thread(target=_drain, name="phonon-stderr", daemon=True).start()
                    self._worker.stdin.write(json.dumps({"op": op, "payload": payload}) + "\n")
                    self._worker.stdin.flush()
                    line = self._read_frame(self._worker.stdout, op)
                    if not line:  # broken worker: retry once below
                        raise PhononError("\n".join(stderr_tail[-5:]).strip() or f"sidecar {op} failed")
                    resp = json.loads(line)
                    if not isinstance(resp, dict) or not isinstance(resp.get("ok"), bool):
                        raise ValueError(f"sidecar {op}: malformed envelope {resp!r}")
                    if not resp["ok"]:
                        if not isinstance(resp.get("error"), str) or not resp["error"]:
                            raise ValueError(f"sidecar {op}: malformed error envelope {resp!r}")
                        app_error = True  # healthy worker: do not retry / restart
                        raise PhononError(resp["error"])
                    if not isinstance(resp.get("result"), dict):
                        raise ValueError(f"sidecar {op}: malformed result envelope {resp!r}")
                    return resp["result"]
                except PhononError:
                    if app_error:
                        raise
                    self._retire_worker()  # retire even on last attempt
                    if attempt:
                        raise
                except (BrokenPipeError, ValueError, OSError):
                    self._retire_worker()  # retire even on last attempt
                    if attempt:
                        raise PhononError(f"sidecar {op} failed")
            raise PhononError(f"sidecar {op} failed")

    def _cfg_coef(self, voice: str, *, precomputed: bool = False) -> Optional[float]:
        """Only forwarded when configured (0/empty = leave ptts' own default). ptts 0.10.0
        rejects cfg != 1.0 for precomputed-embedding voices (catalog names and the
        checkpoint's `default` voice): they need the voice's source audio. So a
        non-1.0 cfg is forwarded only for path-like voices (a `.safetensors` or
        audio clone file); for catalog/checkpoint voices any non-1.0 value is
        silently dropped (1.0 disables CFG anyway) instead of killing the render."""
        try:
            value = float(self._setting("cfg_coef", 0) or 0)
        except (TypeError, ValueError):
            return None
        if not value or value == 1.0:
            return None
        if precomputed or not (voice.endswith(_VOICE_PATHISH) or "/" in voice):
            return None
        return value

    def _quant(self) -> Optional[str]:
        raw = str(self._setting("quant", DEFAULT_QUANT) or "").strip()
        return raw if raw and raw.lower() != "none" else None

    def _threads(self) -> Optional[int]:
        try:
            value = int(self._setting("threads", 0) or 0)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _device(self) -> Optional[str]:
        raw = str(self._setting("device", "") or "").strip()
        return raw or None

    def _voice_catalog(self) -> Optional[str]:
        raw = str(self._setting("voice_catalog", "") or "").strip()
        return raw or None

    @property
    def voice_compatible(self) -> bool:
        """Opt in to voice-bubble delivery (gateway converts the WAV to Opus) via the setting."""
        return bool(self._setting("voice_compatible", False))

    # ---- catalogs ------------------------------------------------------------------------------
    def list_voices(self) -> list[dict[str, Any]]:
        """Voice catalog via the sidecar's ``ptts.catalog_voices()`` (lease-scoped cache).

        F2: cache is cleared by release() and reused only within a lease;
        failures are NOT cached (a transient picker failure must retry next call),
        and a publication completing after release() is dropped by the generation guard.
        """
        key = self._voice_catalog() or ""
        with self._lock:
            if self._voice_cache is not None and self._voice_cache_key == key:
                return self._voice_cache
            generation = self._cache_generation
        try:
            entries = self._run_sidecar("voices", {"voice_catalog": key})["entries"]
        except Exception as exc:
            logger.warning("phonon-tts: voice catalog unavailable (%s)", exc)
            return []
        with self._lock:
            if generation == self._cache_generation:
                self._voice_cache, self._voice_cache_key = entries, key
        return entries

    def list_models(self) -> list[dict[str, Any]]:
        gated = " (gated: CC BY-NC, accept terms on HF)"
        return [{"id": alias,
                 "display": alias + (gated if MODEL_ALIASES[alias] in GATED_MODELS else "")}
                for alias in MODEL_ALIASES]

    def default_model(self) -> Optional[str]:
        return str(self._setting("checkpoint", None) or DEFAULT_MODEL)

    # ---- synthesis --------------------------------------------------------------------------
    def _speed(self) -> float:
        """Persistent speed setting (default 1.0); per-call ``tts.speed`` wins at call sites."""
        try:
            value = float(self._setting("speed", 1.0))
        except (TypeError, ValueError):
            return 1.0
        return value if value > 0 else 1.0

    def synth_kwargs(self, *, voice: Optional[str] = None, model: Optional[str] = None,
                     speed: Optional[float] = None, precomputed: bool = False,
                     catalog=None, _catalog_resolved: bool = False) -> dict[str, Any]:
        """(TTS constructor kwargs, synth kwargs) for one render (pure apart from settings)."""
        chosen_model = self._model(model)
        if speed is None:
            speed = self._speed()
        delta = duration_delta(speed)
        ctor: dict[str, Any] = {"model": chosen_model,
                                "lang": auto_lang(chosen_model, self._setting("lang", None)),
                                "rewrites": self._rewrites()}
        quant = self._quant()  # S4: read once
        if quant:
            ctor["quant"] = quant
        device = self._device()
        if device:
            ctor["device"] = device
        resolved = voice or self._setting("voice", None) or DEFAULT_VOICE
        if "+" not in resolved and ":" not in resolved and not _catalog_resolved:
            resolved = self._voice(resolved)  # validates named voices via list_voices()
        kwargs: dict[str, Any] = {"voice": resolved,
                                  "temperature": self._temperature()}
        seed = self._seed()  # S4: read once
        if seed is not None:
            kwargs["seed"] = seed
        cfg = self._cfg_coef(resolved, precomputed=precomputed)
        if cfg is not None:
            kwargs["cfg_coef"] = cfg
        if delta is not None:
            ctor["conditions"] = {"duration_delta": delta}
        return ctor, kwargs

    def synthesize(self, text: str, output_path: str, *, voice: Optional[str] = None,
                   model: Optional[str] = None, speed: Optional[float] = None,
                   format: str = "mp3", **extra: Any) -> str:
        """One ``synth()`` call writing a 24 kHz mono int16 WAV (per the provider
        contract the returned path carries the real extension; Hermes converts)."""
        if not self.is_available():
            raise PhononError("phonon sidecar venv missing — run `hermes phonon install`")
        if len(text) > MAX_TEXT_HINT:
            logger.debug("phonon-tts: %d chars in one render (Hermes normally pre-chunks TTS text)", len(text))
        path = Path(output_path)
        if path.suffix.lower() != ".wav":
            path = path.with_suffix(".wav")
        # Single effective catalog, forwarded in the payload; the sidecar
        # validates it (and materializes blends) before any engine work.
        raw_voice = (voice or self._setting("voice", None) or DEFAULT_VOICE).strip()
        entries = parse_voice_string(raw_voice) if ("+" in raw_voice or ":" in raw_voice) else None
        is_blend = bool(entries and len(entries) > 1)
        ctor, kwargs = self.synth_kwargs(voice=raw_voice, model=model, speed=speed,
                                         precomputed=is_blend, _catalog_resolved=True)
        # Pin once: resolve voice + catalog (mutable @main -> sha) before synth,
        # so an app-error retry/replay reuses the same identity.
        catalog_value = self._voice_catalog()
        # Fail closed: a PhononError from _resolve_voice propagates; never
        # swallow it and synth with the raw (mutable) voice/catalog.
        resolved_voice, _is_blend, forward = self._resolve_voice(raw_voice)
        if forward:
            catalog_value = forward
        if not is_blend and resolved_voice != raw_voice:
            kwargs["voice"] = resolved_voice
        payload = {"text": text, "output": str(path), "ctor": ctor, "kwargs": kwargs,
                   "voice": raw_voice if is_blend else resolved_voice, "is_blend": is_blend,
                   "voice_catalog": catalog_value, "threads": self._threads()}
        try:
            result = self._run_sidecar("synth", payload)
        except PhononError as exc:
            if "gated" in str(exc).lower() or "GatedRepo" in str(exc):
                repo = (self._model(model) or "").removeprefix("hf://")
                raise PhononError(
                    f"Phonon model {repo} is gated on Hugging Face: accept its terms at "
                    f"https://huggingface.co/{repo.split('@')[0]} with the signed-in account "
                    f"(`hf auth whoami`), run `hf auth login` (or set HF_TOKEN), then retry.") from None
            raise PhononError(f"ptts synth failed: {exc}") from None
        if Path(result["path"]).stat().st_size <= 44:
            raise PhononError("ptts produced no audio")
        return result["path"]

    def release(self) -> None:
        """Last lease released: kill the long-lived sidecar worker (and engines).

        F2: always clear both catalog caches and bump the generation, even
        with no live worker, so the next lease re-resolves against the current
        Hub snapshot instead of reusing a stale pin.
        """
        with self._lock:  # same lock as cache check+publish: clear+bump is atomic vs publish
            self._cache_generation += 1
            self._resolve_cache.clear()
            self._voice_cache, self._voice_cache_key = None, None
        with self._worker_lock:
            worker, self._worker = self._worker, None
            self._worker_py = None
        if worker is None or worker.poll() is not None:
            return
        try:
            worker.terminate()
            worker.wait(timeout=5)
        except Exception:
            try: worker.kill()
            except Exception: pass
            try: worker.wait(timeout=5)
            except Exception: pass

    def warm(self) -> None:
        """Pre-materialize the model/voice caches in the background so the first reply does not
        pay the one-time download (weights land in the shared Hugging Face cache)."""
        if not self.is_available():
            return

        with self._warm_lock:
            if self._warming:
                return
            self._warming = True

        def _prime() -> None:
            # The warm thread runs outside the caller's profile scope
            # (contextvars do not cross threads), so capture the
            # resolved interpreter now and pin the whole prime to it.
            py = venv_python()
            try:
                with tempfile.TemporaryDirectory(prefix="phonon-tts-warm-") as tmp:
                    self.synthesize("Hello.", str(Path(tmp) / "warm.wav"), _py=py)
            except Exception as exc:  # warm is best-effort by contract
                logger.debug("phonon-tts: warm render failed: %s", exc)
            finally:
                with self._warm_lock:
                    self._warming = False
        try:
            threading.Thread(target=_prime, name="phonon-warm", daemon=True).start()
        except Exception:
            with self._warm_lock:
                self._warming = False
            raise
