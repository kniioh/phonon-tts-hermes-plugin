"""Dynamic voice blend for phonon-tts.

A voice ``.safetensors`` is a single tensor ``speaker_wavs`` of shape
``[1, 512, 125]`` F32, so a blend is a weighted average of tensors. This module
resolves each entry to its ``.safetensors`` file (by catalog name, voice id, or
direct path), weighted-averages them, and caches the result by a hash of the
resolved voice ids + weights.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from safetensors.numpy import load_file, save_file


class BlendError(RuntimeError):
    """A blend entry could not be resolved, loaded, or averaged."""


def _catalog_index(catalog_root: Path) -> dict[str, Path]:
    """Map name and voice_id -> .safetensors path from a voices.jsonl + voices/ dir."""
    index: dict[str, Path] = {}
    jsonl = catalog_root / "voices.jsonl"
    if not jsonl.is_file():
        return index
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        path = catalog_root / entry.get("filename", "")
        if path.is_file():
            for key in (entry.get("name"), entry.get("voice_id")):
                if key:
                    index[str(key)] = path
    return index


def default_catalog_roots() -> list[Path]:
    """HF-cache snapshots of gradium/phonon-voices, newest first."""
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--gradium--phonon-voices"
    roots = sorted((hub / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if (hub / "snapshots").is_dir() else []
    return [r for r in roots if (r / "voices.jsonl").is_file()]


def catalog_roots_for(voice_catalog: str | None) -> list[Path] | None:
    """Catalog roots for the configured ``voice_catalog``, or ``None`` for the ptts default.

    ``hf://owner/name[@rev]`` maps to the HF-cache snapshot for that exact repo
    revision; a local path is used directly. ``None`` keeps the existing
    default-cache scan (``default_catalog_roots``).
    """
    raw = (voice_catalog or "").strip()
    if not raw:
        return None
    if raw.startswith("hf://"):
        repo, _, rev = raw.removeprefix("hf://").partition("@")
        hub = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}"
        snaps = hub / "snapshots"
        if not snaps.is_dir():
            return []
        candidates = [snaps / rev] if rev else sorted(snaps.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [p for p in candidates if (p / "voices.jsonl").is_file()]
    path = Path(raw)
    return [path] if (path / "voices.jsonl").is_file() else []


def _download_embedding(root: Path, entry: dict, repo: str | None, rev: str | None) -> Path:
    """Fetch one missing embedding into the snapshot's voices/ dir (atomic publish)."""
    dest = root / entry.get("filename", "")
    if not repo or dest.parent.name != "voices":
        raise BlendError(f"cannot download blend embedding for {entry.get('name')!r} (no HF repo)")
    url = f"https://huggingface.co/{repo}/resolve/{rev or 'main'}/{entry['filename']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:
            fh.write(resp.read())
    except Exception as exc:
        raise BlendError(f"blend voice {entry.get('name')!r} download failed from {url}: {exc}") from None
    tmp.replace(dest)
    return dest


def resolve_voice(voice: str, *, catalog_roots: Iterable[Path] | None = None,
                  voice_catalog: str | None = None) -> Path:
    """Resolve a blend entry's voice to a .safetensors path (path, name, or id).

    Downloads a missing embedding from the selected catalog's HF repo when the
    entry is listed in voices.jsonl but its file is not yet cached.
    """
    if voice.endswith(".safetensors") and Path(voice).is_file():
        return Path(voice)
    roots = catalog_roots if catalog_roots is not None else default_catalog_roots()
    for root in roots:
        path = _catalog_index(root).get(voice)
        if path:
            return path
    if voice_catalog and voice_catalog.startswith("hf://"):
        repo, _, rev = voice_catalog.removeprefix("hf://").partition("@")
        for root in roots:
            jsonl = root / "voices.jsonl"
            if not jsonl.is_file():
                continue
            for line in jsonl.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if voice in (entry.get("name"), entry.get("voice_id")):
                    return _download_embedding(root, entry, repo, rev or None)
    raise BlendError(f"blend voice {voice!r} not found: not a .safetensors path and "
                     f"not in any phonon-voices catalog (voices.jsonl)")


def _blend_key(resolved: list[tuple[Path, float]]) -> str:
    payload = json.dumps([[str(p), round(w, 6)] for p, w in resolved], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def blend_voices(entries: Iterable[Mapping[str, object]], *, cache_dir: Path | None = None,
                 catalog_roots: Iterable[Path] | None = None,
                 voice_catalog: str | None = None) -> Path:
    """Weighted-average ``speaker_wavs`` over ``[{voice, weight}, ...]`` -> cached .safetensors.

    Weights are normalized to sum 1. Cache key hashes resolved paths + weights,
    so identical blends reuse the file and changed weights rebuild it.
    """
    parsed: list[tuple[str, float]] = []
    for entry in entries:
        voice = str(entry.get("voice", "")).strip()
        if not voice:
            raise BlendError(f"blend entry missing voice: {entry!r}")
        try:
            weight = float(entry.get("weight", 0))
        except (TypeError, ValueError):
            raise BlendError(f"blend entry has non-numeric weight: {entry!r}") from None
        if weight < 0:
            raise BlendError(f"blend weight must be >= 0: {entry!r}")
        parsed.append((voice, weight))
    if not parsed or sum(w for _, w in parsed) <= 0:
        raise BlendError("blend needs at least one entry with weight > 0")

    resolved = [(resolve_voice(v, catalog_roots=catalog_roots, voice_catalog=voice_catalog), w) for v, w in parsed]
    total = sum(w for _, w in resolved)
    resolved = [(p, w / total) for p, w in resolved]

    cache_dir = cache_dir or Path.home() / ".cache" / "hermes" / "phonon-blends"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"blend-{_blend_key(resolved)}.safetensors"
    if out.is_file():
        return out

    acc: np.ndarray | None = None
    for path, weight in resolved:
        tensors = load_file(str(path))
        if "speaker_wavs" not in tensors:
            raise BlendError(f"{path} has no speaker_waves tensor")
        tensor = tensors["speaker_wavs"].astype(np.float32)
        if acc is None:
            acc = np.zeros_like(tensor)
        elif tensor.shape != acc.shape:
            raise BlendError(f"speaker_wavs shape mismatch: {path} {tensor.shape} vs {acc.shape}")
        acc += weight * tensor
    save_file({"speaker_wavs": acc.astype(np.float32)}, str(out.with_suffix(".safetensors.part")),
              metadata={"format": "pt"})
    out.with_suffix(".safetensors.part").replace(out)
    return out
