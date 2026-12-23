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
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
from safetensors.numpy import load_file, save_file


class BlendError(RuntimeError):
    """A blend entry could not be resolved, loaded, or averaged."""


_HEX_REV = re.compile(r"^[0-9a-f]{40}$")


def _confined(parent: Path, filename: str, *, strict: bool = False) -> Path | None:
    """``filename`` under ``parent``; None if absolute or escaping it.

    ``strict`` (local catalogs): resolve symlinks and require the *real*
    target inside the real parent. Non-strict (Hub snapshots): lexical only,
    because snapshot entries are symlinks into ``blobs/`` managed by the Hub.
    """
    if not filename or Path(filename).is_absolute():
        return None
    if strict:
        base = parent.resolve()
        dest = (base / filename).resolve()
        if os.path.commonpath([dest, base]) != str(base):
            return None
        return dest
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


def _entries(jsonl: Path, *, strict: bool = False) -> list[tuple[dict, Path]]:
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
        dest = _confined(jsonl.parent, entry.get("filename", ""), strict=strict)
        if dest is not None:
            out.append((entry, dest))
    return out


def _validate_jsonl(jsonl: Path) -> None:
    """Raise BlendError unless every JSON value is a catalog record object
    (or a list of such objects) and >=1 record exists. Parseable non-objects
    (``null``, strings, numbers, lists of non-objects) are malformed: the SDK
    rejects them, so they must fail before any engine work."""
    text = jsonl.read_text()
    dec, i, count = json.JSONDecoder(), 0, 0
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i >= len(text):
            break
        try:
            value, i = dec.raw_decode(text, i)
        except json.JSONDecodeError as exc:
            raise BlendError(f"malformed voice catalog {jsonl}: {exc}") from exc
        records = value if isinstance(value, list) else [value]
        if not records or not all(isinstance(r, dict) for r in records):
            raise BlendError(f"malformed voice catalog {jsonl}: non-object catalog entry {value!r}")
        for record in records:
            if "filename" in record and not isinstance(record["filename"], str):
                raise BlendError(f"malformed voice catalog {jsonl}: non-string filename {record['filename']!r}")
        count += len(records)
    if not count:
        raise BlendError(f"malformed voice catalog {jsonl}: no JSON entries")


def _catalog_index(root: Path, *, strict: bool = False) -> dict[str, Path]:
    """Map name and voice_id -> .safetensors path for every JSONL under ``root``."""
    index: dict[str, Path] = {}
    for jsonl in _jsonl_files(root):
        for entry, dest in _entries(jsonl, strict=strict):
            if dest.is_file():
                for key in (entry.get("name"), entry.get("voice_id")):
                    if key:
                        index[str(key)] = dest
    return index


def _parse_hf(raw: str) -> tuple[str, str | None]:
    repo, _, rev = raw.removeprefix("hf://").partition("@")
    return repo, rev or None


def resolve_rev(repo: str, rev: str | None) -> str:
    """Immutable commit sha for ``rev`` (hex passes through; branch/tag/None resolved).

    Cache-aware: a ``local_files_only`` Hub download of ``voices.jsonl`` at
    ``rev`` first — a cached snapshot yields its ``snapshots/<sha>/`` identity
    with no network call. Only then ``HfApi.repo_info`` (network) for the
    immutable ``sha_id``. ``rev=None`` uses the Hub default branch.
    """
    if rev and _HEX_REV.match(rev):
        return rev
    from huggingface_hub import hf_hub_download
    try:
        cached = Path(hf_hub_download(repo_id=repo, filename="voices.jsonl",
                                      revision=rev, local_files_only=True))
        parts = list(cached.parts)
        if "snapshots" in parts:
            # Last snapshots/ component: the actual snapshot boundary of the
            # returned file (a nested cache may contain an outer snapshots/).
            sha = parts[len(parts) - parts[::-1].index("snapshots")]
            if _HEX_REV.match(sha):
                return sha
    except Exception:
        pass
    from huggingface_hub import HfApi
    try:
        info = HfApi().repo_info(repo, revision=rev)
    except Exception as exc:
        raise BlendError(f"cannot resolve revision {rev!r} for {repo!r} "
                         f"(offline or missing?): {exc}") from exc
    sha = getattr(info, "sha_id", None) or getattr(info, "sha", None)
    if not sha or not _HEX_REV.match(str(sha)):
        raise BlendError(f"unknown revision {rev!r} for {repo!r}")
    return str(sha)


def _hf_download(repo: str, rev: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo_id=repo, filename=filename, revision=rev))
    except Exception as exc:
        raise BlendError(f"cannot download {filename!r} from {repo!r}@{rev} "
                         f"(offline or missing?): {exc}") from exc


def _hf_root(repo: str, rev: str) -> Path:
    """Snapshot dir for ``repo@rev`` via the Hub cache (downloads only voices.jsonl)."""
    return _hf_download(repo, rev, "voices.jsonl").parent


@dataclass
class Catalog:
    """One request-local, immutable resolution of a voice catalog."""
    roots: list[Path]
    repo: str | None = None
    sha: str | None = None
    _index: dict[str, Path] | None = None

    @property
    def is_local(self) -> bool:
        return self.repo is None

    @property
    def pinned(self) -> str | None:
        return f"hf://{self.repo}@{self.sha}" if self.repo and self.sha else None

    @property
    def forward(self) -> str | None:
        """Value to pass as ``voice_catalog`` to the TTS ctor: pinned HF URI,
        or the explicit local path (file or dir) — never dropped."""
        if self.pinned:
            return self.pinned
        if self.roots:
            return str(self.roots[0])
        return None

    @property
    def manifest(self) -> set[str]:
        """Names/ids declared in the pinned manifest, regardless of whether
        the embedding file is already on disk (cold-catalog validation)."""
        names: set[str] = set()
        for root in self.roots:
            for jsonl in _jsonl_files(root):
                for entry, _dest in _entries(jsonl, strict=self.is_local):
                    for key in (entry.get("name"), entry.get("voice_id")):
                        if key:
                            names.add(str(key))
        return names

    @property
    def index(self) -> dict[str, Path]:
        if self._index is None:
            idx: dict[str, Path] = {}
            for root in self.roots:
                idx.update(_catalog_index(root, strict=self.is_local))
            self._index = idx
        return self._index

    def resolve(self, voice: str) -> Path:
        if voice.endswith(".safetensors") and Path(voice).is_file():
            return Path(voice)
        hit = self.index.get(voice)
        if hit:
            return hit
        if self.repo and self.sha:
            for root in self.roots:
                for jsonl in _jsonl_files(root):
                    for entry, dest in _entries(jsonl):
                        if voice in (entry.get("name"), entry.get("voice_id")) and not dest.is_file():
                            return _download_embedding(root, entry, self.repo, self.sha)
        if self.is_local:
            raise BlendError(f"blend voice {voice!r} not found in local catalog "
                             f"(no Hub fallback for local catalogs)")
        raise BlendError(f"blend voice {voice!r} not found: not a .safetensors path and "
                         f"not in any phonon-voices catalog (voices.jsonl)")


def resolve_catalog(voice_catalog: str | None = None, *,
                    catalog_roots: Iterable[Path] | None = None) -> Catalog:
    """Resolve a catalog ONCE. HF: one sha for every lookup. Local: Hub-free."""
    if catalog_roots is not None:
        roots = list(catalog_roots)  # materialize once: generators are single-use
        for root in roots:
            for f in _jsonl_files(Path(root)):
                _validate_jsonl(f)
        return Catalog(roots=roots)
    raw = (voice_catalog or "").strip()
    if not raw:
        import ptts
        raw = ptts.DEFAULT_VOICE_CATALOG
    if raw.startswith("hf://"):
        repo, rev = _parse_hf(raw)
        sha = resolve_rev(repo, rev)
        root = _hf_root(repo, sha)
        _validate_jsonl(root / "voices.jsonl")
        return Catalog(roots=[root], repo=repo, sha=sha)
    path = Path(raw).expanduser()
    files = _jsonl_files(path)
    if not files:
        raise BlendError(f"local voice catalog {raw!r} has no .jsonl file")
    for f in files:
        _validate_jsonl(f)
    return Catalog(roots=[path])


def _catalog_spec(voice_catalog: str | None):
    """(roots, hf_repo, hf_sha) — HF metadata resolved exactly once here.

    Local paths: ``(roots, None, None)`` and never touch the Hub. ``None`` /
    empty: the ptts pinned default (already a hex sha, so resolution is
    network-free). The returned sha is the single immutable identity used
    for every component download in the request.
    """
    cat = resolve_catalog(voice_catalog)
    return cat.roots, cat.repo, cat.sha


def default_catalog_roots() -> list[Path]:
    """Default catalog root from ``ptts.DEFAULT_VOICE_CATALOG`` (pinned repo@rev)."""
    roots, _, _ = _catalog_spec(None)
    return roots


def catalog_roots_for(voice_catalog: str | None) -> list[Path]:
    """Catalog roots for ``voice_catalog``; ``None``/empty = ptts pinned default."""
    if not (voice_catalog or "").strip():
        return default_catalog_roots()
    roots, _, _ = _catalog_spec(voice_catalog)
    return roots


def effective_voice_catalog(voice_catalog: str | None) -> str | None:
    """Pinned ``hf://repo@sha`` for HF catalogs (same identity for synthesis);
    local/empty values pass through unchanged."""
    raw = (voice_catalog or "").strip()
    if raw.startswith("hf://"):
        return resolve_catalog(raw).pinned
    return raw or None


def _download_embedding(root: Path, entry: dict, repo: str, rev: str) -> Path:
    """Fetch one missing embedding via ``hf_hub_download`` (Hub cache owns the write)."""
    dest = _confined(root, entry.get("filename", ""), strict=True)
    if dest is None:
        raise BlendError(f"blend voice {entry.get('name')!r} has escaping filename")
    return _hf_download(repo, rev, entry["filename"])


def resolve_voice(voice: str, *, catalog_roots: Iterable[Path] | None = None,
                  voice_catalog: str | None = None, catalog: Catalog | None = None) -> Path:
    """Resolve a blend entry's voice to a .safetensors path (path, name, or id).

    HF catalogs: metadata (``voices.jsonl``) and any missing embedding are
    fetched at one immutable sha resolved once. Local catalogs (explicit
    ``catalog_roots`` or a local ``voice_catalog``) never fall back to the
    Hub: a listed-but-missing file fails with no Hub call.
    """
    if voice.endswith(".safetensors") and Path(voice).is_file():
        return Path(voice)  # direct path: no catalog resolution / Hub call
    if catalog is not None:
        return catalog.resolve(voice)
    return resolve_catalog(voice_catalog, catalog_roots=catalog_roots).resolve(voice)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _blend_key(resolved: list[tuple[Path, float]]) -> str:
    payload = json.dumps([[_file_hash(p), round(w, 6)] for p, w in resolved], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def blend_voices(entries: Iterable[Mapping[str, object]], *, cache_dir: Path | None = None,
                 catalog_roots: Iterable[Path] | None = None,
                 voice_catalog: str | None = None, catalog: Catalog | None = None) -> Path:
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

    if all(v.endswith(".safetensors") and Path(v).is_file() for v, _w in parsed):
        resolved = [(Path(v), w) for v, w in parsed]  # direct-only: defer catalog/Hub
    else:
        cat = catalog or resolve_catalog(voice_catalog, catalog_roots=catalog_roots)
        resolved = [(cat.resolve(v), w) for v, w in parsed]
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
