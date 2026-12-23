# phonon-tts — local Phonon speech for Hermes Agent

A Hermes voice plugin that speaks replies using
[Phonon](https://huggingface.co/gradium), through the
[`ptts`](https://github.com/gradium-ai) Python API. Everything runs on your
machine — no cloud, no account. You get 165 voices across 15 languages,
numbers and times read aloud ("3:30 pm", not "three thirty pm" spelled out
as digits), and per-profile model, voice and seed settings.

## Install

Each profile needs its own install, because the plugin's own Python
environment lives in that profile's home (`$HERMES_HOME/phonon-venv`).

1. Put this folder at `~/.hermes/plugins/phonon-tts/` (it survives
   `hermes update`; no git repo needed). For a named profile, link it in:

   ```bash
   ln -sfn ~/.hermes/plugins/phonon-tts ~/.hermes/profiles/<profile>/plugins/phonon-tts
   ```

2. Enable it:

   ```bash
   hermes plugins enable phonon-tts
   ```

3. Set up the plugin's own environment (ptts 0.10.0 and friends — nothing
   goes into Hermes' own Python):

   ```bash
   hermes phonon install
   ```

4. Turn it on for a profile (`~/.hermes/profiles/<profile>/config.yaml`, or
   `~/.hermes/config.yaml` for the default profile):

   ```yaml
   plugins:
     enabled:
       - phonon-tts
     entries:
       phonon-tts:
         settings:
           voice: Zoey          # a voice name or id (see "Voices")
   tts:
     provider: phonon           # this is the switch that turns it on
   ```

   **First time you use a voice, it may take a moment.** The voice
   downloads once, then it's ready. If the first try is slow or fails,
   just try again — the next one will be quick. To avoid the wait, use
   the voice once after installing, before your first real reply.
   (Under the hood: a first render waits up to 60 seconds for the
   download, then retries once; Hermes' warm-up only gets the
   configured voice ready, so a voice picked for one reply still
   downloads the first time it's used.)

   Model weights (~100 MB) and voice data download automatically into
   the shared Hugging Face cache on first use, at one fixed catalog
   revision per request, so a moving branch can't mix versions.
   Local voice catalogs never fall back to the Hub.

## Install (Git URL)

```bash
hermes plugins install https://github.com/kniioh/phonon-tts-hermes-plugin --enable
hermes phonon install
hermes phonon status
```

Then opt in as above (`tts.provider: phonon`). The Git install places the
plugin under the profile's plugins directory; `hermes phonon install`
still sets up the environment per `HERMES_HOME`. No Hermes-venv packages
are installed.

## Provisional catalog install

A draft catalog entry is at `plugin-catalog/phonon-tts.yaml` (draft only —
not submitted, tagged, or released). A provisional catalog install is
expected to install the exact Git pin in that draft, then needs the same
steps above: enable the plugin, run `hermes phonon install`, and opt in
with `tts.provider: phonon`. Catalog install alone doesn't set up the
environment, because this plugin runs outside Hermes' Python
(`python_runtime: external`).

## What the plugin installs

`requirements.txt` is the one list of what the plugin's own environment
needs:

| Package | Constraint | Tested on (macOS arm64, Python 3.12) |
|---|---|---|
| ptts | `==0.10.0` | 0.10.0 |
| numpy | `>=2.0,<3` | 2.5.5 |
| safetensors | `>=0.4,<1` | 0.8.0 |
| huggingface_hub | `>=0.24,<3` | 2.8.0 |

They come from PyPI via `uv`, into `$HERMES_HOME/phonon-venv` (Python
3.12). There is no `pyproject.toml` and nothing lands in the Hermes venv.
To check a fresh install worked, run `hermes phonon install` followed by
`hermes phonon status`.

## How it works (and what leaves the machine)

- Speech is made locally, in a sidecar worker. The plugin only starts
  `uv` and the sidecar's Python, one at a time — no shell, and nothing
  from ptts or its friends is imported inside Hermes itself.
- The first time, model weights, voice-catalog data, and any missing
  voice sounds download from Hugging Face into the shared cache.
  Later renders reuse the cache. Local voice files (`.safetensors`,
  or a ~10 s audio clip) are read from your disk; blended voices are
  cached under `~/.cache/hermes/phonon-blends/`.
- The default model needs no account or key. Some larger models are
  "gated" — you have to accept their terms on Hugging Face first (and
  the multilingual one is non-commercial only). Those are **not part
  of the catalog-supported set**: Hermes has no Hugging Face sign-in
  route, and the plugin doesn't read your credentials itself. For
  catalog installs, use a public model; gated use means signing in
  with `hf auth login` yourself, outside Hermes.
- Tested on macOS arm64 (Python 3.12, Hermes v1.0.8). Linux is not
  tested in this build yet.

## SDK / legacy registration

The plugin still uses the legacy `register(ctx)` entry point and
`requires_hermes: >=0.22.2`. The installed Hermes release has no
importable `hermes_sdk` and no `hermes plugins manifest` /
`validate --require-sdk`, so an SDK migration isn't possible yet.
The upstream SDK grace period is a catalog CI policy (warn, then
reject), not a runtime guarantee. Recheck the released SDK at
submission time; migrate in its own step only if `hermes_sdk`
imports and the validator supports it.

## Voices

`ptts.catalog_voices()` lists the current catalog (165 voices at the
ptts-pinned default catalog revision). `tts.voice` or `settings.voice`
accepts a catalog **name** (`Zoey`, `Maeve`, `Easton`…), a catalog
**voice id**, the checkpoint's own `default` voice (the default), or a
path to a `.safetensors` voice or a ~10 s audio file to clone. An
unknown name fails loudly with the catalog count instead of silently
falling back:

```
unknown Phonon voice 'Nobody999': not a catalog voice name or id (165 in the catalog) and
not the checkpoint's 'default' voice; `ptts.catalog_voices()` lists them
```

## Rewrites

`TTS(rewrites=…)` controls how text is tidied before it becomes speech
(numbers, currency, codes, emails, abbreviations, and so on).
`default` tidies those; **`all` also reads out phones, times and
dates** (`"3:30 pm"`, `"0800 555 1234"`, `"5/11"`) — the plugin's
default, because agent replies are full of them; `none` (or
`lang: none`) leaves the text exactly as written. Comma-separated
rule names pass through as given. This is not cosmetic: the same
sentence renders byte-differently with `all` vs `default` vs `none`
(verified on ptts 0.10.0).

## Settings (`plugins.entries.phonon-tts.settings`)

| Key | Default | What it does |
|---|---|---|
| `checkpoint` | `hf://gradium/phonon-31m-en` | Which model to use. Short names like `31m-en`, `40m-fr`, or any `hf://owner/name[@rev]` repo or local folder. Called `checkpoint` because Hermes reserves the key `model`. |
| `voice` | `default` | Which voice (see **Voices**). |
| `rewrites` | `all` | How text is tidied before speaking (see **Rewrites**). |
| `speed` | `1.0` | How fast to speak. A nudge, not a clock — see **Speed**. Per-reply `tts.speed` wins. |
| `temperature` | `0.3` | How steady vs expressive. Lower = steadier, higher = more expressive. |
| `seed` | `0` (= off) | A fixed seed makes renders repeatable: same text + settings ⇒ same duration, sound within ≤1 LSB of identical (not guaranteed byte-identical). |
| `cfg_coef` | `0` (= off) | Only sent when non-zero. For catalog/default voices, ptts needs the voice's source audio, so use this only with cloned voices. |
| `quant` | `q8` | Which weight format to use. `q8` (default) and `q4k` run on CPU; `none` uses the standard weights (for GPU). |
| `lang` | `""` (auto) | Which language the text is in. Blank guesses from the model name (`phonon-40m-fr` → French, otherwise English). `none` = speak the text exactly as written (disables rewrites). |
| `threads` | `0` (= default) | CPU threads for the model. |
| `voice_catalog` | `""` (ptts default) | Where to look up voices: an `hf://owner/name[@rev]` catalog or a local JSONL/folder. Blank uses ptts' pinned default (165 voices). |
| `device` | `""` (= auto) | Where to run: `auto`, `cpu`, `metal`, `cuda`, `vulkan`. Blank = automatic. |
| `voice_compatible` | `false` | On: the gateway turns renders into voice bubbles (Telegram-style) instead of audio attachments. |

Per-reply overrides (top-level `tts.voice` / `tts.model` / `tts.speed`)
win over the settings.

## Gated models

The `40m-multilingual` model is CC BY-NC and gated on the Hub. Until
you accept its terms it fails with a helpful message (verified):

```
Phonon model gradium/phonon-40m-multilingual is gated on Hugging Face: accept its terms at
https://huggingface.co/gradium/phonon-40m-multilingual with the signed-in account
(`hf auth whoami`), run `hf auth login` (or set HF_TOKEN), then retry.
```

## Speed

Phonon has no speed knob, so the plugin nudges it instead: `speed`
(default `1.0`) maps onto a duration conditioner. Measured on ptts
0.10.0, the direction is right (faster → shorter) but it's **soft and
saturating** — `speed: 2.0` came out ≈20 % shorter (3.28 s → 2.64 s),
not half. Treat it as a nudge, not a clock. `speed: 1.0` sends no flag
at all; on the reused engine it clears any earlier speed setting.

## Voice blends

The `voice` setting can mix voices together:

```yaml
voice: "Brooklyn:0.7+Zoey:0.3"   # weighted blend, weights add up to 1
voice: "Brooklyn+Zoey"           # plain names = equal weight, 50/50
voice: "Brooklyn"                # a single voice, unchanged
```

Each blend is pre-computed once and cached under
`~/.cache/hermes/phonon-blends/`, keyed by the actual voice files and
weights (not just the names), so the same blend always reuses the same
cached sound. Because a blend is a pre-computed voice, `cfg_coef` ≠ 1.0
is dropped for blends (same as catalog voices).

## Under the hood (ptts 0.10.0)

* A long-lived sidecar worker (`sidecar.py --worker`) keeps one cached
  `ptts.TTS(...)` instance per (model, lang, rewrites, quant, device,
  voice_catalog) — reused across renders, including the 1.5×→1.0×→0.5×→1.0×
  speed sequence (only the speed setting changes per render). Each
  chunk calls `synth(...)` and the float32 waveform is written as a
  24 kHz mono int16 WAV; per the Hermes provider contract the plugin
  returns the `.wav` path and Hermes converts for MP3/Opus.
* `is_available()` and `hermes phonon status` just check that ptts,
  numpy, safetensors and huggingface_hub import in the venv Python —
  a partial venv reports not-ready. No model load, no network.
* Streaming (`streams_pcm`) is not opted into in v1: per-sentence
  synthesis covers it.

## Tests

Unit tests mock the sidecar (no live model, no network):

```bash
cd ~/.hermes/plugins/phonon-tts && uv run --with-requirements requirements.txt --with pytest python -m pytest tests/
```

Tests: settings resolution/precedence, rewrites forwarding, voice
resolution, model aliases, speed→duration mapping, gated-error
mapping, catalog parsing, synthesize temp-file handling, engine-cache
condition reset, catalog-root resolution.
