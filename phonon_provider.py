"""Hermes TTS provider through the ``ptts`` Python API (Phonon, by Gradium).

One cached ``ptts.TTS`` instance per (model, lang, rewrites, quant, device); each
chunk calls ``synth()`` and the float32 waveform is written as a 24 kHz mono
int16 WAV (same output shape as the CLI). Model weights download on first use
into the shared Hugging Face cache; inference is local.

API shape (ptts 0.10.0): ``ptts.TTS(model, lang=..., rewrites=..., quant=...,
device=...)``; ``synth(text, voice=..., temperature=..., seed=..., cfg_coef=...)``
-> float32 ndarray; ``set_conditions({"duration_delta": ...})`` for speed;
``ptts.catalog_voices()`` for the voice catalog.
"""

from __future__ import annotations

import logging
import re
import wave
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from agent.tts_provider import TTSProvider
from .blend import BlendError, Catalog, blend_voices, effective_voice_catalog, resolve_catalog

Setting = Callable[[str, Any], Any]
logger = logging.getLogger(__name__)

MAX_TEXT_HINT = 4000       # Hermes pre-chunks; this only guards against pathological input

DEFAULT_MODEL = "hf://gradium/phonon-31m-en"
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

    def __init__(self, setting: Setting):
        self._setting = setting
        self._voice_cache: Optional[list[dict[str, Any]]] = None
        self._voice_cache_key: Optional[str] = None
        self._lock = threading.RLock()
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
        """Pickers call this on every paint: import check only, no model load, no network."""
        try:
            import ptts  # noqa: F401
            return True
        except ImportError:
            return False

    # ---- settings resolution ------------------------------------------------------------------
    def _model(self, model: Optional[str] = None) -> str:
        return resolve_model(model or self._setting("checkpoint", None))

    def default_voice(self) -> Optional[str]:
        return str(self._setting("voice", None) or DEFAULT_VOICE)

    def _catalog(self) -> Catalog:
        try:
            return resolve_catalog(self._voice_catalog())
        except BlendError as exc:
            raise PhononError(str(exc)) from None

    def _voice(self, voice: Optional[str] = None, *, catalog: Catalog | None = None) -> str:
        chosen = (voice or self._setting("voice", None) or DEFAULT_VOICE).strip()
        if "+" in chosen or (":" in chosen and not chosen.startswith(".")):
            entries = parse_voice_string(chosen)
            if len(entries) > 1:
                try:
                    return str(blend_voices(entries, catalog=catalog))
                except BlendError as exc:
                    raise PhononError(str(exc)) from None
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

    def _resolve_voice(self, voice: Optional[str] = None) -> tuple[str, bool]:
        """Voice string -> (synth ``voice`` kwarg, is_blend). A single entry is a plain
        voice; 2+ entries blend into a cached .safetensors (still precomputed,
        so CFG stays 1.0-only — see _cfg_coef)."""
        raw = (voice or self._setting("voice", None) or DEFAULT_VOICE).strip()
        entries = parse_voice_string(raw) if ("+" in raw or (":" in raw and not raw.startswith("."))) else None
        # One classification decides catalog resolution: direct .safetensors paths
        # and the checkpoint `default` need no catalog; everything else does.
        # An explicit voice_catalog still resolves for named voices.
        if entries and len(entries) > 1:
            is_direct = all(
                str(e["voice"]).endswith(".safetensors") and Path(str(e["voice"])).is_file()
                for e in entries)
            needs_catalog = not is_direct
        elif entries:
            is_direct = str(entries[0]["voice"]).endswith(".safetensors") \
                and Path(str(entries[0]["voice"])).is_file()
            needs_catalog = not is_direct and str(entries[0]["voice"]) != DEFAULT_VOICE
        else:
            is_direct = _voice_pathish(raw)
            needs_catalog = not is_direct and raw != DEFAULT_VOICE
        cat = self._catalog() if needs_catalog or (self._voice_catalog() and not is_direct) else None
        if "+" not in raw and ":" not in raw:
            return self._voice(raw, catalog=cat), False, cat
        if entries is None:
            entries = parse_voice_string(raw)
        if len(entries) == 1:
            return self._voice(entries[0]["voice"], catalog=cat), False, cat
        try:
            return str(blend_voices(entries, catalog=cat)), True, cat
        except BlendError as exc:
            raise PhononError(str(exc)) from None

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
        """Voice catalog via ``ptts.catalog_voices()`` (cached; empty on failure)."""
        key = self._voice_catalog() or ""
        if self._voice_cache is not None and self._voice_cache_key == key:
            return self._voice_cache
        entries: list[dict[str, Any]] = []
        try:
            import ptts
            try:
                pinned = effective_voice_catalog(key) if key else None
            except Exception:
                pinned = None
            kwargs = {"catalog": pinned or key or ptts.DEFAULT_VOICE_CATALOG}
            try:
                raw = ptts.catalog_voices(**kwargs)
            except TypeError:
                raw = ptts.catalog_voices()
            entries = [{"id": v["name"], "display": v["name"], "language": v.get("language"),
                        "voice_id": v.get("voice_id"), "description": v.get("description")}
                       for v in raw]
        except Exception as exc:
            logger.warning("phonon-tts: voice catalog unavailable (%s)", exc)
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
                     catalog: Catalog | None = None, _catalog_resolved: bool = False) -> dict[str, Any]:
        """(TTS constructor kwargs, synth kwargs) for one render (pure apart from settings)."""
        chosen_model = self._model(model)
        if speed is None:
            speed = self._speed()
        delta = duration_delta(speed)
        ctor: dict[str, Any] = {"model": chosen_model,
                                "lang": auto_lang(chosen_model, self._setting("lang", None)),
                                "rewrites": self._rewrites()}
        if self._quant():
            ctor["quant"] = self._quant()
        if self._device():
            ctor["device"] = self._device()
        cat = catalog
        if self._voice_catalog() and not _catalog_resolved:
            cat = self._catalog()  # fatal on failure: never a floating hf:// catalog
        if cat is not None and cat.forward:
            ctor["voice_catalog"] = cat.forward
        kwargs: dict[str, Any] = {"voice": self._voice(voice, catalog=cat),
                                  "temperature": self._temperature()}
        if self._seed() is not None:
            kwargs["seed"] = self._seed()
        cfg = self._cfg_coef(self._voice(voice, catalog=cat), precomputed=precomputed)
        if cfg is not None:
            kwargs["cfg_coef"] = cfg
        if delta is not None:
            ctor["conditions"] = {"duration_delta": delta}
        return ctor, kwargs

    def _tts(self, ctor: dict[str, Any]):
        """Cached ptts.TTS keyed by constructor kwargs (model load is the slow part)."""
        key = tuple(sorted((k, str(v)) for k, v in ctor.items() if k != "conditions"))
        if getattr(self, "_tts_cache_key", None) == key and getattr(self, "_tts_obj", None) is not None:
            # set_conditions replaces; neutral renders must clear a prior delta.
            self._tts_obj.set_conditions(ctor.get("conditions") or {})
            return self._tts_obj
        import ptts
        if self._threads():
            ptts.set_num_threads(self._threads())
        conditions = ctor.pop("conditions", None)
        model = ctor.pop("model")
        tts = ptts.TTS(model, **ctor)
        if conditions:
            tts.set_conditions(conditions)
        self._tts_cache_key, self._tts_obj = key, tts
        return tts

    def synthesize(self, text: str, output_path: str, *, voice: Optional[str] = None,
                   model: Optional[str] = None, speed: Optional[float] = None,
                   format: str = "mp3", **extra: Any) -> str:
        """One ``synth()`` call writing a 24 kHz mono int16 WAV (per the provider
        contract the returned path carries the real extension; Hermes converts)."""
        if not self.is_available():
            raise PhononError("ptts Python API not installed — `pip install ptts`")
        if len(text) > MAX_TEXT_HINT:
            logger.debug("phonon-tts: %d chars in one render (Hermes normally pre-chunks TTS text)", len(text))
        path = Path(output_path)
        if path.suffix.lower() != ".wav":
            path = path.with_suffix(".wav")
        chosen_voice, is_blend, cat = self._resolve_voice(voice)
        ctor, kwargs = self.synth_kwargs(voice=chosen_voice, model=model, speed=speed,
                                         precomputed=is_blend, catalog=cat,
                                         _catalog_resolved=True)
        try:
            with self._lock:
                tts = self._tts(ctor)
                if is_blend:
                    name = Path(chosen_voice).stem  # blend-<hash> (unique per cache key)
                    tts.add_voice(name, chosen_voice)
                    kwargs["voice"] = name
                wave_f32 = tts.synth(text, **kwargs)
        except Exception as exc:
            if "gated" in str(exc).lower() or "GatedRepo" in str(exc):
                repo = (self._model(model) or "").removeprefix("hf://")
                raise PhononError(
                    f"Phonon model {repo} is gated on Hugging Face: accept its terms at "
                    f"https://huggingface.co/{repo.split('@')[0]} with the signed-in account "
                    f"(`hf auth whoami`), run `hf auth login` (or set HF_TOKEN), then retry.") from None
            raise PhononError(f"ptts synth failed: {exc}") from None
        import numpy as np
        pcm = np.clip(wave_f32, -1.0, 1.0)
        pcm = (pcm * 32767).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
            wf.writeframes(pcm.tobytes())
        if path.stat().st_size <= 44:
            raise PhononError("ptts produced no audio")
        return str(path)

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
            try:
                with tempfile.TemporaryDirectory(prefix="phonon-tts-warm-") as tmp:
                    self.synthesize("Hello.", str(Path(tmp) / "warm.wav"))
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
