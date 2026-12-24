# phonon-tts — local Phonon speech for Hermes Agent

Hermes TTS plugin for [Phonon](https://huggingface.co/gradium) via the
[`ptts`](https://github.com/gradium-ai) Python API. Local inference only:
165 catalog voices, 15 languages, rewrites that read numbers, times,
dates and phone numbers aloud, per-profile model/voice/seed settings.

Why a plugin: the built-in local providers (KittenTTS, Kokoro) speak
the text as written — "3:30 pm" and "0800 555 1234" come out as
characters, not as a time and a phone number. Phonon rewrites the text
first, so agent replies (which are full of times, dates, codes and
phone numbers) are read the way they were meant to be heard.

## Default voice comparison

Same sentence through three defaults, measured on this machine
(macOS arm64, Python 3.14):

> "Default voice comparison: 3:30 pm, call 0800 555 1234, five dollars."

| Provider | Default | Render | Local? | Notes | Listen |
|---|---|---|---|---|---|
| KittenTTS (Hermes-native, local) | `kitten-tts-nano-0.8-int8`, voice `Jasper`, 24 kHz WAV | 7.7 s, 370 KB | Yes | The local built-in on Python 3.14 (NeuTTS is gated to < 3.14). `clean_text` tidies numbers, but times/phones are read as written. | [🎵](https://cdn.jsdelivr.net/gh/kniioh/phonon-tts-hermes-plugin@main/examples/default-voice-comparison/kitten-tts-jasper.mp3) |
| Kokoro | `af_heart`, 24 kHz WAV | 8.2 s, 394 KB | Yes | No rewrites: "3:30 pm" and "0800 555 1234" are read as written. | [🎵](https://cdn.jsdelivr.net/gh/kniioh/phonon-tts-hermes-plugin@main/examples/default-voice-comparison/kokoro-af-heart.mp3) |
| Phonon (this plugin) | `31m-en` / `default`, 24 kHz WAV, rewrites `all` | 9.3 s, 445 KB | Yes | Rewrites read the time and phone number aloud. | [🎵](https://cdn.jsdelivr.net/gh/kniioh/phonon-tts-hermes-plugin@main/examples/default-voice-comparison/phonon-31m-en-default.mp3) |

Clips are MP3 (96 kbps) in `examples/default-voice-comparison/`. GitHub
strips `<audio>` tags from Markdown, so the Listen links use jsDelivr
(CDN `content-type: audio/mpeg`, no `content-disposition`) — a click
plays the browser's media player instead of downloading. The links
resolve once this branch is on `main`.

## Install

The daemon is a single always-on service (one venv, one engine cache),
shared by every profile — install it once, not per profile:

1. Put this folder at `~/.hermes/plugins/phonon-tts/` (survives
   `hermes update`; no git repo needed). For a named profile, link it in:

   ```bash
   ln -sfn ~/.hermes/plugins/phonon-tts ~/.hermes/profiles/<profile>/plugins/phonon-tts
   ```

2. Enable it:

   ```bash
   hermes plugins enable phonon-tts
   ```

3. Build the daemon environment and start the service (ptts 0.10.0 +
   numpy + safetensors + huggingface_hub in the service venv; nothing
   is imported inside the Hermes process):

   ```bash
   hermes phonon install
   hermes phonon status
   ```

4. Opt in, per profile (`~/.hermes/profiles/<profile>/config.yaml`, or
   `~/.hermes/config.yaml` for the default profile):

   ```yaml
   plugins:
     enabled:
       - phonon-tts
     entries:
       phonon-tts:
         settings:
           voice: Zoey          # catalog voice name or id (see "Voices")
   tts:
     provider: phonon           # opt-in switch
   ```

   **First use of a voice may take a moment.** Weights (~100 MB) and
   voice data download once into the shared Hugging Face cache, at one
   fixed catalog revision per request. A first render waits up to 60
   seconds for the download, then retries once; Hermes' warm-up only
   gets the configured voice ready. To avoid the wait, use the voice
   once after installing, before the first real reply. Local catalogs
   (JSONL/folder) never fall back to the Hub.

## Install (Git URL)

```bash
hermes plugins install https://github.com/kniioh/phonon-tts-hermes-plugin --enable
hermes phonon install
hermes phonon status
```

Then opt in as above (`tts.provider: phonon`). The Git install places
the plugin under the profile's plugins directory; `hermes phonon
install` builds the shared daemon service (one venv, shared by all
profiles). No Hermes-venv packages are installed.

## Provisional catalog install

Draft catalog entry: `plugin-catalog/phonon-tts.yaml` (DRAFT ONLY —
not submitted, tagged, or released). A provisional catalog install
installs the exact Git pin in that draft, then needs the same steps
above: enable, `hermes phonon install`, opt in with
`tts.provider: phonon`. Catalog install alone does not build the
daemon service (`python_runtime: external`).

## Daemon dependencies

`requirements.txt` is the sole daemon dependency declaration:

| Package | Constraint | Tested resolved (macOS arm64, Python 3.12) |
|---|---|---|
| ptts | `==0.10.0` | 0.10.0 |
| numpy | `>=2.0,<3` | 2.5.5 |
| safetensors | `>=0.4,<1` | 0.8.0 |
| huggingface_hub | `>=0.24,<3` | 2.8.0 |

Wheels come from PyPI via `uv pip install -r requirements.txt` into
the service venv under `~/Library/Application Support/hermes-phonon-tts/.venv`
(macOS) or `~/.local/share/hermes-phonon-tts/.venv` (Linux) (Python 3.12).
No `pyproject.toml`, no `python_dependencies`, nothing installed into
the Hermes venv.
`hermes plugins validate PATH --install-deps` proves the external/uv
check only; it does not install these packages. The fresh-install
proof is `hermes phonon install` followed by `hermes phonon status`.

## Disclosure

- Inference is local, in a single always-on daemon (HTTP loopback on
  8771). The plugin spawns only argv-only `uv` and daemon-Python
  subprocesses (no shell); no ptts/numpy/safetensors/huggingface_hub
  import happens in the Hermes process.
- First use lazily downloads, from Hugging Face, model weights,
  voice-catalog metadata (`voices.jsonl`), and missing voice
  embeddings into the shared HF cache. Later renders reuse the
  cache. Local voice files (`.safetensors`, ~10 s audio) are read
  locally; blend embeddings are cached under
  `~/.cache/hermes/phonon-blends/`, keyed by content hash.
- The default public model (`gradium/phonon-31m-en`) needs no
  credentials. Gated checkpoints (e.g. `40m-multilingual`, CC BY-NC)
  are **not part of the catalog-supported set**: the daemon reads the
  user's own Hugging Face credential store (`$HF_HOME/token`, written
  by `hf auth login`) via huggingface_hub's native lookup — no
  plugin-owned credential config. Until a Hermes Hub credential route
  exists, use a public checkpoint for catalog installs; gated use is a
  user-side `hf auth login`
  outside Hermes routing, documented here only as a limitation, not
  a catalog-supported path.
- Blend caches and voice-catalog caches are per-lease; `release()`
  clears the in-memory caches. The daemon Python is the service venv
  (`~/Library/Application Support/hermes-phonon-tts/.venv`, macOS).
- Limitations: validated on macOS arm64 (Python 3.12, Hermes v1.1.0);
  Linux path untested in this build (service layout is code-only). `speed` is a soft, saturating
  conditioner, not a clock. Streaming is opted in (one HTTP request
  per sentence, raw PCM).

## SDK registration

The plugin declares `plugin = Plugin()` with `plugin.speech` and
`plugin.cli_command` entries (`hermes_sdk`), and `requires_hermes:
>=1.1.0`. `hermes plugins manifest` and
`hermes plugins validate --install-deps --require-sdk` pass on
Hermes v1.1.0.

## Voices

`ptts.catalog_voices()` lists the current catalog (165 voices at the
ptts-pinned default catalog revision). For a playable reference, see
[gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices)
— every voice with an inline sample, voice ID, and locale. `tts.voice` or
`settings.voice` accepts a catalog **name** (`Zoey`, `Maeve`,
`Easton`…), a catalog **voice id**, the checkpoint's own `default`
voice (the default), or a full file path to a `.safetensors` voice
or a ~10 s audio file (`.wav`, `.mp3`, `.flac`, `.ogg`) to clone.
Bare filenames do not resolve — use an absolute or relative path
that exists on disk. An unknown name fails loudly with the catalog
count instead of silently falling back:

```
unknown Phonon voice 'Nobody999': not a catalog voice name or id (165 in the catalog) and
not the checkpoint's 'default' voice; `ptts.catalog_voices()` lists them
```

## Rewrites

`TTS(rewrites=…)` controls which normalization rules run before
tokenizing (numbers, currency, codes, emails, urls, abbreviations,
elongations, local-dates…). `default` runs those; **`all` also reads
out phones, times and dates** (`"3:30 pm"`, `"0800 555 1234"`,
`"5/11"`) — the plugin's default, because agent replies are full of
them; `none` (or `lang: none`) hands raw text to the tokenizer.
Comma-separated rule names pass through verbatim. This is not
cosmetic: the same sentence renders byte-differently with `all` vs
`default` vs `none` (verified on ptts 0.10.0).

## Settings (`plugins.entries.phonon-tts.settings`)

| Key | Default | What it does |
|---|---|---|
| `checkpoint` | `31m-en` | Which model to use. Short names like `31m-en`, `40m-fr`, or any `hf://owner/name[@rev]` repo or local folder. Called `checkpoint` because Hermes reserves the key `model`. |
| `voice` | `default` | Which voice (see **Voices**). A file path must be full: `/path/to/voice.wav` (`.safetensors`, `.wav`, `.mp3`, `.flac`, `.ogg`). |
| `rewrites` | `all` | How text is tidied before speaking (see **Rewrites**). |
| `speed` | `1.0` | How fast to speak. A nudge, not a clock — see **Speed**. Per-reply `tts.speed` wins. |
| `temperature` | `0.3` | How steady vs expressive. Lower = steadier, higher = more expressive. |
| `seed` | `0` (= off) | A fixed seed makes renders repeatable: same text + settings ⇒ same duration, sound within ≤1 LSB of identical (not guaranteed byte-identical). |
| `cfg_coef` | `0` (= off) | Only sent when non-zero. For catalog/default voices, ptts needs the voice's source audio, so use this only with cloned voices. |
| `quant` | `q8` | Which weight format to use. `q8` (default) and `q4k` run on CPU; `none` uses the standard weights (for GPU). `q4k` steady-state latency is equal to `q8` and its disk footprint is only ~15% smaller, so `q8` stays the default. |
| `lang` | `""` (auto) | Which language the text is in. Blank guesses from the model name (`phonon-40m-fr` → French, otherwise English). `none` = speak the text exactly as written (disables rewrites). |
| `threads` | `4` | CPU threads for the model (daemon-wide, pinned on first render). `0` = native (one per logical core). |
| `voice_catalog` | `""` (ptts default) | Where to look up voices: an `hf://owner/name[@rev]` catalog or a local JSONL/folder. Blank uses ptts' pinned default (165 voices). |
| `device` | `""` (= auto) | Where to run: `auto`, `cpu`, `metal`, `cuda`, `vulkan`. Blank = automatic. |
| `voice_compatible` | `false` | On: the gateway turns renders into voice bubbles (Telegram-style) instead of audio attachments. |
| `idle_evict_seconds` | `900` | Daemon idle eviction: a background sweeper evicts all resident engines after this many seconds with no render (timer sweep, up to 60 s granularity, only while engines are resident). `0` keeps engines warm (~250 MB each); `>0` trades ~1 s reload after idle for lower RSS. |
| `prune_caches` | `false` | Opt in to a deterministic cache prune on `hermes phonon install` / `restart`, before the daemon starts: `blend-*.safetensors` in the blend cache older than `prune_caches_max_age_days` by mtime, plus stale non-current HF hub snapshots of Phonon-owned repos only (`gradium/phonon-*` under the HF hub root; current `refs/*` revisions and unrelated repos are never touched). Hub removals report snapshot paths + links dropped (blob bytes are freed only when the last hardlink goes), blend removals report paths + bytes. Never touches the venv or a healthy daemon's loaded weights. Default off. |
| `prune_caches_max_age_days` | `30` | Only used when `prune_caches` is true. Blend files older than this many days are removed. |

Larger `40m` checkpoints trade memory for quality: each resident engine
costs roughly the same per-engine runtime regardless of weight size, so
the daemon keeps at most 2 engines resident (daemon env
`PHONON_MAX_ENGINES`, default 2) and evicts the least-recently-used one.

### Idle eviction

Per-engine runtime dominates memory — each resident engine costs roughly
250 MB regardless of weight size, while steady-state renders take
0.10–0.12 s and a reload after idle takes ~1 s warm (~3 s cold). So after
`idle_evict_seconds` (default 900 s) with no render, a background
sweeper evicts **all** resident engines (including the most-recently-used
one) — no render needed. After eviction the daemon attempts
`malloc_trim(0)` on
glibc/Linux; on macOS RSS may stay at its high-water mark. Set it to `0` to
keep engines warm all day at ~250 MB each, or override with the daemon
env `PHONON_IDLE_EVICT_SECONDS`. Engines mid-render are never closed.

Per-reply overrides (top-level `tts.voice` / `tts.model` /
`tts.speed`) win over the settings.

## Gated models

The `40m-multilingual` checkpoint is CC BY-NC and gated on the Hub.
Until access is accepted it fails with an actionable message
(verified):

```
Phonon model gradium/phonon-40m-multilingual is gated on Hugging Face: accept its terms at
https://huggingface.co/gradium/phonon-40m-multilingual with the signed-in account
(`hf auth whoami`), run `hf auth login`, then retry.
```

## Speed

Phonon has no speed parameter. The persistent settings `speed`
(default `1.0`) maps onto the `duration_delta` conditioner as
`delta = clamp(1/speed − 1, −0.5, +2.0)`; per-reply `tts.speed`
still wins over the settings value. Measured on ptts 0.10.0: the
sign is right (faster → shorter) but the conditioner is **soft and
saturating** — a `speed: 2.0` reply came out ≈20 % shorter (3.28 s
→ 2.64 s), not half. Treat it as a nudge, not a clock; `speed: 1.0`
sends no flag at all; on the reused engine it calls
`set_conditions({})`, clearing any prior duration_delta
conditioning.

## Voice blends

The `voice` setting can blend catalog voices:

```yaml
voice: "Brooklyn:0.7+Zoey:0.3"   # weighted blend, weights normalize to 1
voice: "Brooklyn+Zoey"           # bare names = weight 1.0 each -> 50/50
voice: "Brooklyn"                # single voice, unchanged
```

Blends weighted-average the `speaker_wavs` `[1, 512, 125]` F32
tensors from the effective catalog (the `voice_catalog` setting,
or the ptts-pinned default — resolved once, at an immutable sha
for HF catalogs) (entries resolve by catalog **name or voice_id**,
or a `.safetensors` path), write a cached `.safetensors` under
`~/.cache/hermes/phonon-blends/` keyed by a content hash of the
resolved files' bytes + normalized weights (not voice names), and
register it with `TTS.add_voice("blend-<hash>", path)` (the stem
of the cached file, unique per blend). CFG caveat: a blend is a
precomputed embedding, so `cfg_coef` ≠ 1.0 is dropped for blends
(same as catalog voices).

## Engine notes (ptts 0.10.0)

* The daemon (`phonon_server.py`, HTTP loopback on 8771) holds one cached
  `ptts.TTS(model, lang=…, rewrites=…, quant=…, device=…, voice_catalog=…)`
  instance per (model, lang, rewrites, quant, device, voice_catalog) —
  the same engine is reused across renders, including the 1.5×→1.0×→0.5×→1.0×
  speed sequence (only `set_conditions` changes per render). Each chunk
  calls `synth(text, voice=…, temperature=…, seed=…, cfg_coef=…)` and
  returns a 24 kHz mono int16 WAV; per the Hermes provider contract the
  plugin returns the `.wav` path and Hermes converts for MP3/Opus.
* `is_available()` is a daemon health check (no model load, no network,
  picker-safe); `hermes phonon status` reports the launchd/systemd unit
  plus daemon health.
* Streaming (`streams_pcm`) is opted in: one HTTP request per sentence
  returns raw PCM.

## Tests

Unit tests mock the daemon (no live model, no network):

```bash
cd ~/.hermes/plugins/phonon-tts && uv run --with-requirements requirements.txt --with pytest --with pydantic python -m pytest tests/
```

Tests: settings resolution/precedence, rewrites forwarding, voice
resolution, model aliases, speed→duration mapping, gated-error
mapping, catalog parsing, synthesize temp-file handling,
engine-cache condition reset, catalog-root resolution.
