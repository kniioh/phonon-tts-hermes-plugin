# phonon-tts — local Phonon speech for Hermes Agent (ptts Python API)

Hermes TTS plugin for [Phonon](https://huggingface.co/gradium) via the [`ptts`](https://github.com/gradium-ai)
Python API: fully local inference, 165 catalog voices across 15 languages, word rewrites that read
numbers, times, dates and phone numbers aloud, per-profile model/voice/seed settings.

## Install

Per target `HERMES_HOME` (the sidecar venv lives at `$HERMES_HOME/phonon-venv`,
so each profile home needs its own install):

1. Put this directory at `~/.hermes/plugins/phonon-tts/` (survives `hermes update`; no git
   repo required). For a named profile, link it into that profile's home:

   ```bash
   ln -sfn ~/.hermes/plugins/phonon-tts ~/.hermes/profiles/<profile>/plugins/phonon-tts
   ```

2. Enable the plugin:

   ```bash
   hermes plugins enable phonon-tts
   ```

3. Build the external sidecar venv (ptts 0.10.0 + numpy + safetensors + huggingface_hub
   in `~/.hermes/phonon-venv`; nothing is imported inside the Hermes process):

   ```bash
   hermes phonon install
   ```

4. Opt in, per profile (`~/.hermes/profiles/<profile>/config.yaml`, or `~/.hermes/config.yaml`
   for the default profile):

   ```yaml
   plugins:
     enabled:
       - phonon-tts
     entries:
       phonon-tts:
         settings:
           voice: Zoey          # catalog voice name or id (see "Voices")
   tts:
     provider: phonon           # this is the opt-in switch
   ```

   Model weights (31M, ~100 MB) download automatically into the shared Hugging Face cache on
   first use; the first render pays that, later ones load in ~1–2 s. Voice-catalog
   metadata (`voices.jsonl`) and any missing voice embeddings download the same
   way, at one immutable catalog revision resolved once per request (HF
   branch/tag/empty revision → pinned commit sha), so a moving branch cannot
   mix metadata and embeddings from different revisions. Local catalogs
   (JSONL/folder) never fall back to the Hub.

   **Cold load waits, up to a point.** The first render with a new voice or
   blend waits on the download (60 s per attempt, one retry), so a slow
   first render usually succeeds once the cache is warm. A download that
   exceeds the deadline or fails (offline, gated, bad revision) fails that
   render instead of waiting indefinitely. Hermes' `warm()` pre-render primes
   the *configured* voice only — per-call voice overrides still pay their
   first download. To prime a blend ahead of time, do one throwaway render
   with it after `hermes phonon install`.

## Install (Git URL)

```bash
hermes plugins install https://github.com/kniioh/phonon-tts-hermes-plugin --enable
hermes phonon install
hermes phonon status
```

Then opt in as above (`tts.provider: phonon`). The Git install places the plugin
under the profile's plugins directory; `hermes phonon install` still builds the
sidecar venv per `HERMES_HOME`. No Hermes-venv packages are installed.

## Provisional catalog install

A draft catalog entry is at `plugin-catalog/phonon-tts.yaml` (DRAFT ONLY — not
submitted, tagged, or released). A provisional catalog install is expected to
install the exact Git pin in that draft, then require the same steps above:
enable the plugin, run `hermes phonon install`, and opt in with
`tts.provider: phonon`. Catalog install alone does not build the sidecar venv
because the plugin uses `python_runtime: external`.

## Sidecar dependencies

`requirements.txt` is the sole sidecar dependency declaration:

| Package | Constraint | Tested resolved (macOS arm64, Python 3.12) |
|---|---|---|
| ptts | `==0.10.0` | 0.10.0 |
| numpy | `>=2.0,<3` | 2.5.5 |
| safetensors | `>=0.4,<1` | 0.8.0 |
| huggingface_hub | `>=0.24,<3` | 2.8.0 |

Wheels come from PyPI via `uv pip install -r requirements.txt` into
`$HERMES_HOME/phonon-venv` (Python 3.12). There is no `pyproject.toml`, no
`python_dependencies`, and nothing is installed into the Hermes venv.
`hermes plugins validate PATH --install-deps` on an external-runtime plugin
proves the external/uv check only; it does not install these packages. The
fresh-install proof is `hermes phonon install` followed by `hermes phonon status`.

## Disclosure

- Inference is local, in a long-lived sidecar worker. The plugin spawns only
  argv-only `uv` and sidecar-Python subprocesses (no shell); no ptts/numpy/
  safetensors/huggingface_hub import happens in the Hermes process.
- First use lazily downloads, from Hugging Face, model weights, voice-catalog
  metadata (`voices.jsonl`), and missing voice embeddings into the shared HF
  cache. Later renders reuse the cache. Local voice files (`.safetensors`,
  ~10 s audio) are read locally; blend embeddings are cached under
  `~/.cache/hermes/phonon-blends/`, keyed by content hash.
- The default public model (`gradium/phonon-31m-en`) needs no credentials.
  Gated checkpoints (e.g. `40m-multilingual`, CC BY-NC) are **not part of the
  catalog-supported set**: Hermes has no Hugging Face credential route, and
  the plugin reads no credential store itself (the sidecar's
  `huggingface_hub` performs the implicit Hub credential-store / `HF_TOKEN`
  lookup any Hub client would). Until a Hermes Hub credential route exists,
  use a public checkpoint for catalog installs; gated use is a user-side
  `hf auth login` outside Hermes routing, documented here only as a
  limitation, not a catalog-supported path.
- Blend caches and voice-catalog caches are per-lease; `release()` clears the
  in-memory caches. `PHONON_PYTHON` overrides the sidecar Python; without it,
  `$HERMES_HOME/phonon-venv/bin/python` is used.
- Limitations: tested on macOS arm64 (Python 3.12, Hermes v1.0.8); Linux
  untested in this build. `speed` is a soft, saturating conditioner, not a
  clock. Streaming is not opted into.

## SDK / legacy registration

The plugin still uses the legacy `register(ctx)` entry point and
`requires_hermes: >=0.22.2`. The installed Hermes release has no importable
`hermes_sdk` and no `hermes plugins manifest` / `validate --require-sdk`, so an
SDK migration is not possible yet. The upstream SDK grace period is a catalog
CI policy (warn, then reject), not an installed-runtime guarantee. Recheck the
released SDK at submission time; migrate in its own card only if `hermes_sdk`
imports and the validator supports it.

## Voices

`ptts.catalog_voices()` lists the current catalog (165 voices at the ptts-pinned default catalog
revision). `tts.voice`
or `settings.voice` accepts a catalog **name** (`Zoey`, `Maeve`, `Easton`…), a catalog **voice
id**, the checkpoint's own `default` voice (the default), or a path to a `.safetensors` voice or
a ~10 s audio file to clone. An unknown name fails loudly with the catalog count instead of
silently falling back:

```
unknown Phonon voice 'Nobody999': not a catalog voice name or id (165 in the catalog) and
not the checkpoint's 'default' voice; `ptts.catalog_voices()` lists them
```

## Rewrites

`TTS(rewrites=…)` controls which normalization rules run before tokenizing (numbers, currency,
codes, emails, urls, abbreviations, elongations, local-dates…). `default` runs those; **`all`
also reads out phones, times and dates** (`"3:30 pm"`, `"0800 555 1234"`, `"5/11"`) — the
plugin's default is `all` because agent replies are full of them; `none` (or `lang: none`)
hands raw text to the tokenizer. Comma-separated rule names pass through verbatim. This is not
cosmetic: the same sentence renders byte-differently with `all` vs `default` vs `none`
(verified on ptts 0.10.0).

## Settings (`plugins.entries.phonon-tts.settings`)

| Key | Default | ptts API | Notes |
|---|---|---|---|
| `checkpoint` | `hf://gradium/phonon-31m-en` | `TTS(model, …)` | Aliases: `31m-en`, `40m-en`, `40m-fr/-de/-es/-pt`, `40m-multilingual`; or any `hf://owner/name[@rev]` repo or local directory. Named `checkpoint` because Hermes plugin settings reserve the key `model`. |
| `voice` | `default` | `synth(voice=…)` | See **Voices**. |
| `rewrites` | `all` | `TTS(rewrites=…)` | See **Rewrites**. |
| `speed` | `1.0` | `set_conditions({duration_delta: …})` | Persistent speed multiplier; see **Speed**. Per-call `tts.speed` wins. |
| `temperature` | `0.3` | `synth(temperature=…)` | |
| `seed` | `0` (= off) | `synth(seed=…)` | Non-zero pins the sampler: same text + settings ⇒ same duration and PCM within ≤1 LSB observed (not guaranteed byte-identical). |
| `cfg_coef` | `0` (= off) | `synth(cfg_coef=…)` | Only sent when non-zero. ptts 0.10.0 rejects CFG≠1.0 for precomputed-embedding voices (checkpoint `default` + catalog voices): it needs the voice's source audio, so set this only with cloned voices. |
| `quant` | `q8` | `TTS(quant=…)` | `q8` matches the `model.q8.gguf` shipped in the gradium repos (`q4k` also ships). CPU-only and pins CPU — still faster than Metal at these model sizes (RTF ≈ 0.03 warm). Set `none` for standard weights on GPU. |
| `lang` | `""` (auto) | `TTS(lang=…)` | ptts requires a language: explicit wins, else derived from the checkpoint name (`phonon-40m-fr` → `fr`, otherwise `en`). `none` = raw tokenizer text (disables rewrites). |
| `threads` | `0` (= ptts default) | `ptts.set_num_threads(…)` | Only sent when non-zero. |
| `voice_catalog` | `""` (ptts default) | `TTS(voice_catalog=…)` | `hf://owner/name[@rev]` or local JSONL/folder. |
| `device` | `""` (= auto) | `TTS(device=…)` | |
| `voice_compatible` | `false` | — | Opt-in: gateway converts renders to Opus for Telegram-style voice bubbles. |

Per-call overrides (top-level `tts.voice` / `tts.model` / `tts.speed`) win over the settings.

## Gated models

The `40m-multilingual` checkpoint is CC BY-NC and gated on the Hub. Until access is accepted it
fails with an actionable message (verified):

```
Phonon model gradium/phonon-40m-multilingual is gated on Hugging Face: accept its terms at
https://huggingface.co/gradium/phonon-40m-multilingual with the signed-in account
(`hf auth whoami`), run `hf auth login` (or set HF_TOKEN), then retry.
```

## Speed

Phonon has no speed parameter. The persistent settings `speed` (default `1.0`) maps onto the
`duration_delta` conditioner as `delta = clamp(1/speed − 1, −0.5, +2.0)`; per-call `tts.speed`
still wins over the settings value. Measured on ptts 0.10.0: the sign is right
(faster → shorter) but the conditioner is **soft and saturating** — a `speed: 2.0` reply came out
≈20 % shorter (3.28 s → 2.64 s), not half. Treat it as a nudge, not a clock; `speed: 1.0` sends no flag at all; on the reused engine it calls `set_conditions({})`, clearing any prior duration_delta conditioning.

## Voice blends

The `voice` setting is a single string that can blend catalog voices:

```yaml
voice: "Brooklyn:0.7+Zoey:0.3"   # weighted blend, weights normalize to 1
voice: "Brooklyn+Zoey"           # bare names = weight 1.0 each -> 50/50
voice: "Brooklyn"                # single voice, unchanged
```

Blends weighted-average the `speaker_wavs` `[1, 512, 125]` F32 tensors from the
effective catalog (the `voice_catalog` setting, or the ptts-pinned default —
resolved once, at an immutable sha for HF catalogs) (entries resolve by
catalog **name or voice_id**, or a `.safetensors` path), write a cached
`.safetensors` under `~/.cache/hermes/phonon-blends/` keyed by a content hash
of the resolved files' bytes + normalized weights (not voice names), and register
it with `TTS.add_voice("blend-<hash>", path)` (the stem of the cached file, unique per blend). CFG caveat: a blend is a precomputed
embedding, so `cfg_coef` ≠ 1.0 is dropped for blends (same as catalog voices).

## Engine notes (ptts 0.10.0)

* A long-lived sidecar worker (`sidecar.py --worker`) holds one cached
  `ptts.TTS(model, lang=…, rewrites=…, quant=…, device=…, voice_catalog=…)` instance
  per (model, lang, rewrites, quant, device, voice_catalog) — the same engine
  is reused across renders, including the 1.5×→1.0×→0.5×→1.0× speed sequence
  (only `set_conditions` changes per render). Each chunk calls
  `synth(text, voice=…, temperature=…, seed=…, cfg_coef=…)` and the float32
  waveform is written as a 24 kHz mono int16 WAV; per the Hermes provider
  contract the plugin returns the `.wav` path and Hermes converts for MP3/Opus.
* `is_available()` and `hermes phonon status` import-check ptts, numpy,
  safetensors and huggingface_hub in the venv Python — a partial venv reports
  not-ready (non-zero) — no model load, no network, picker-safe.
* Streaming (`streams_pcm`) is not opted into in v1: per-sentence synthesis covers it.

## Tests

Unit tests mock the sidecar (no live model, no network):

```bash
cd ~/.hermes/plugins/phonon-tts && uv run --with-requirements requirements.txt --with pytest python -m pytest tests/
```

Tests: settings resolution/precedence, rewrites forwarding, voice resolution, model aliases,
speed→duration mapping, gated-error mapping, catalog parsing, synthesize temp-file handling,
engine-cache condition reset, catalog-root resolution.
