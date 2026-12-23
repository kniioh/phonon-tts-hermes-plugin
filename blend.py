"""Dynamic voice blend for phonon-tts.

A voice ``.safetensors`` is a single tensor ``speaker_wavs`` of shape
``[1, 512, 125]`` F32, so a blend is a weighted average of tensors. This module
resolves each entry to its ``.safetensors`` file (by catalog name, voice id, or
direct path), weighted-averages them, and caches the result by a hash of the
resolved files' content hashes + weights.

Cold catalogs: the default catalog is ``ptts.DEFAULT_VOICE_CATALOG`` (exact
pinned ``repo@rev``); missing ``voices.jsonl`` / embeddings are fetched with
``huggingface_hub.hf_hub_download`` (Hub-cache resident, offline-honouring),
never by scanning the cache by mtime or writing into it manually. Custom
``hf://owner/name[@branch|tag|rev]`` catalogs resolve branch/tag to an
immutable commit sha first. Local catalogs are a JSONL file or a directory
containing one; entry filenames are relative to the JSONL's parent and
confined to it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from safetensors.numpy import load_file, save_file


class BlendError(RuntimeError):
    """A blend entry could not be resolved, loaded, or averaged."""


_HEX_REV = re.compile(r"^[0-9a-f]{40}$")


def _confined(parent: Path, filename: str) -> Path | None:
    """``filename`` resolved under ``parent``; None if absolute or escaping it."""
    if not filename or Path(filename).is_absolute():
        return None
    # Absolute only: snapshot entries are symlinks into blobs/, so resolve()
    # would falsely escape. Lexical confinement is what matters here.
    dest = Path(os.path.normpath(parent.absolute() / filename))
    if os.path.commonpath([dest, parent.absolute()]) != str(parent.absolute()):
        return None
    return dest


def _jsonl_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix == ".jsonl" else []
    if root.is_dir():
        named = root / "voices.jsonl"
        return [named] if named.is_file() else sorted(root.glob("*.jsonl"))
    return []


def _entries(jsonl: Path) -> list[tuple[dict, Path]]:
    text = jsonl.read_text()
    # Real catalog is a stream of pretty-printed JSON objects despite the
    # .jsonl name; parse consecutive values with raw_decode.
    dec, raw, i = json.JSONDecoder(), [], 0
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text):
            break
        try:
            value, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        raw.extend(value if isinstance(value, list) else [value])
    out = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        dest = _confined(jsonl.parent, entry.get("filename", ""))
        if dest is not None:
            out.append((entry, dest))
    return out


def _catalog_index(root: Path) -> dict[str, Path]:
    """Map name and voice_id -> .safetensors path for every JSONL under ``root``."""
    index: dict[str, Path] = {}
    for jsonl in _jsonl_files(root):
        for entry, dest in _entries(jsonl):
            if dest.is_file():
                for key in (entry.get("name"), entry.get("voice_id")):
                    if key:
                        index[str(key)] = dest
    return index


def _parse_hf(raw: str) -> tuple[str, str | None]:
    repo, _, rev = raw.removeprefix("hf://").partition("@")
    return repo, rev or None


def resolve_rev(repo: str, rev: str | None) -> str:
    """Immutable commit sha for ``rev`` (hex passes through; branch/tag resolved)."""
    if rev and _HEX_REV.match(rev):
        return rev
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(repo)
    for ref in (*refs.branches, *refs.tags):
        if ref.name == rev:
            return ref.commit_id
    raise BlendError(f"unknown revision {rev!r} for {repo!r}")


def _hf_download(repo: str, rev: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=filename, revision=rev))


def _hf_root(repo: str, rev: str) -> Path:
    """Snapshot dir for ``repo@rev`` via the Hub cache (downloads only voices.jsonl)."""
    return _hf_download(repo, rev, "voices.jsonl").parent


def default_catalog_roots() -> list[Path]:
    """Default catalog root from ``ptts.DEFAULT_VOICE_CATALOG`` (pinned repo@rev)."""
    import ptts

    repo, rev = _parse_hf(ptts.DEFAULT_VOICE_CATALOG)
    return [_hf_root(repo, resolve_rev(repo, rev))]


def catalog_roots_for(voice_catalog: str | None) -> list[Path]:
    """Catalog roots for ``voice_catalog``; ``None``/empty = ptts pinned default."""
    raw = (voice_catalog or "").strip()
    if not raw:
        return default_catalog_roots()
    if raw.startswith("hf://"):
        repo, rev = _parse_hf(raw)
        return [_hf_root(repo, resolve_rev(repo, rev))]
    path = Path(raw).expanduser()
    return [path] if _jsonl_files(path) else []


def _download_embedding(root: Path, entry: dict, repo: str, rev: str) -> Path:
    """Fetch one missing embedding via ``hf_hub_download`` (Hub cache owns the write)."""
    dest = _confined(root, entry.get("filename", ""))
    if dest is None:
        raise BlendError(f"blend voice {entry.get('name')!r} has escaping filename")
    return _hf_download(repo, rev, entry["filename"])


def resolve_voice(voice: str, *, catalog_roots: Iterable[Path] | None = None,
                  voice_catalog: str | None = None) -> Path:
    """Resolve a blend entry's voice to a .safetensors path (path, name, or id).

    Downloads a missing embedding from the selected catalog's HF repo when the
    entry is listed in a JSONL but its file is not yet cached. Roots default
    to the ptts pinned default catalog (``voice_catalog``) or the explicit
    ``catalog_roots``.
    """
    if voice.endswith(".safetensors") and Path(voice).is_file():
        return Path(voice)
    if catalog_roots is not None:
        roots = list(catalog_roots)
    elif voice_catalog:
        roots = catalog_roots_for(voice_catalog)
    else:
        roots = default_catalog_roots()
    for root in roots:
        path = _catalog_index(root).get(voice)
        if path:
            return path
    if voice_catalog and voice_catalog.startswith("hf://"):
        repo, rev = _parse_hf(voice_catalog)
    else:
        import ptts
        repo, rev = _parse_hf(ptts.DEFAULT_VOICE_CATALOG)
    if repo:
        rev = resolve_rev(repo, rev)
        for root in roots:
            for jsonl in _jsonl_files(root):
                for entry, dest in _entries(jsonl):
                    if voice in (entry.get("name"), entry.get("voice_id")) and not dest.is_file():
                        return _download_embedding(root, entry, repo, rev)
    raise BlendError(f"blend voice {voice!r} not found: not a .safetensors path and "
                     f"not in any phonon-voices catalog (voices.jsonl)")


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _blend_key(resolved: list[tuple[Path, float]]) -> str:
    payload = json.dumps([[_file_hash(p), round(w, 6)] for p, w in resolved], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def blend_voices(entries: Iterable[Mapping[str, object]], *, cache_dir: Path | None = None,
                 catalog_roots: Iterable[Path] | None = None,
                 voice_catalog: str | None = None) -> Path:
    """Weighted-average ``speaker_wavs`` over ``[{voice, weight}, ...]`` -> cached .safetensors.

    Weights are normalized to sum 1. Cache key hashes resolved file *contents*
    + weights, so identical blends reuse the file and changed inputs rebuild
    it. Publish is atomic: unique mkstemp in the destination dir, cleaned on
    exception, ``os.replace`` last.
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
    fd, tmp = tempfile.mkstemp(dir=cache_dir, prefix=out.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        save_file({"speaker_wavs": acc.astype(np.float32)}, tmp, metadata={"format": "pt"})
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return out
