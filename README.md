# phonon-tts — local Phonon speech for Hermes Agent (ptts subprocess)

Hermes TTS plugin for [Phonon](https://huggingface.co/gradium) via the [`ptts`](https://github.com/gradium-ai)
CLI: fully local inference, 165 catalog voices across 15 languages, word rewrites that read
numbers, times, dates and phone numbers aloud, per-profile model/voice/seed settings.

`Kokoro-MLX stays the Hermes default`; this plugin is opt-in per profile.

## Install

1. Install the engine (macOS):

   ```bash
   brew install gradium-ai/tap/ptts   # verified against ptts 0.10.0
   ptts --version
   ```

2. Put this directory at `~/.hermes/plugins/phonon-tts/` (survives `hermes update`; no git
   repo required). For a named profile, link it into that profile's home:

   ```bash
   ln -sfn ~/.hermes/plugins/phonon-tts ~/.hermes/profiles/<profile>/plugins/phonon-tts
   ```

3. Enable + opt in, per profile (`~/.hermes/profiles/<profile>/config.yaml`, or `~/.hermes/config.yaml`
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
   first use; the first render pays that, later ones load in ~1–2 s.

## Voices

`ptts --list-voices` prints the current catalog (165 voices at the ptts-pinned default catalog
revision; `language` column, tab-separated `name / lang / voice_id / description`). `tts.voice`
or `settings.voice` accepts a catalog **name** (`Zoey`, `Maeve`, `Easton`…), a catalog **voice
id**, the checkpoint's own `default` voice (the default), or a path to a `.safetensors` voice or
a ~10 s audio file to clone. An unknown name fails loudly with the catalog count instead of
silently falling back:

```
unknown Phonon voice 'Nobody999': not a catalog voice name or id (165 in the catalog) and
not the checkpoint's 'default' voice; `ptts --list-voices` lists them
```

## Rewrites

`--rewrites` controls which normalization rules run before tokenizing (numbers, currency,
codes, emails, urls, abbreviations, elongations, local-dates…). `default` runs those; **`all`
also reads out phones, times and dates** (`"3:30 pm"`, `"0800 555 1234"`, `"5/11"`) — the
plugin's default is `all` because agent replies are full of them; `none` (or `lang: none`)
hands raw text to the tokenizer. Comma-separated rule names pass through verbatim. This is not
cosmetic: the same sentence renders byte-differently with `all` vs `default` vs `none`
(verified on ptts 0.10.0 — see issue #130 evidence).

## Settings (`plugins.entries.phonon-tts.settings`)

| Key | Default | ptts flag | Notes |
|---|---|---|---|
| `checkpoint` | `hf://gradium/phonon-31m-en` | `-m` | Aliases: `31m-en`, `40m-en`, `40m-fr/-de/-es/-pt`, `40m-multilingual`; or any `hf://owner/name[@rev]` repo or local directory. Named `checkpoint` because Hermes plugin settings reserve the key `model`. |
| `voice` | `default` | `-v` | See **Voices**. |
| `rewrites` | `all` | `--rewrites` | See **Rewrites**. |
| `speed` | `1.0` | `--condition duration_delta=` | Persistent speed multiplier; see **Speed**. Per-call `tts.speed` wins. |
| `temperature` | `0.3` | `-t` | |
| `seed` | `0` (= off) | `-s` | Non-zero pins the sampler: same text + settings ⇒ byte-identical WAV. |
| `cfg_coef` | `0` (= off) | `--cfg-coef` | Only sent when non-zero. ptts 0.10.0 rejects CFG≠1.0 for precomputed-embedding voices (checkpoint `default` + catalog voices): it needs the voice's source audio, so set this only with cloned voices. |
| `quant` | `q8` | `--quant` | `q8` matches the `model.q8.gguf` shipped in the gradium repos (`q4k` also ships). CPU-only and pins CPU — still faster than Metal at these model sizes (RTF ≈ 0.03 warm). Set `none` for standard weights on GPU. |
| `lang` | `""` (auto) | `--lang` | ptts requires a language: explicit wins, else derived from the checkpoint name (`phonon-40m-fr` → `fr`, otherwise `en`). `none` = raw tokenizer text (disables rewrites). |
| `threads` | `0` (= ptts default) | `--threads` | |
| `voice_catalog` | `""` (ptts default) | `--voice-catalog` | `hf://owner/name[@rev]` or local JSONL/folder; also used by `--list-voices`. |
| `device` | `""` (= auto) | `--device` | |
| `voice_compatible` | `false` | — | Opt-in: gateway converts renders to Opus for Telegram-style voice bubbles. |

Per-call overrides (top-level `tts.voice` / `tts.model` / `tts.speed`) win over the settings.

## Gated models

The `40m-multilingual` checkpoint is CC BY-NC and gated on the Hub. Until access is accepted it
fails with an actionable message (verified):

```
Phonon model hf://gradium/phonon-40m-multilingual is gated on Hugging Face: accept its terms at
https://huggingface.co/gradium/phonon-40m-multilingual with the signed-in account
(`hf auth whoami`), run `hf auth login` (or set HF_TOKEN), then retry.
```

## Speed

Phonon has no speed parameter. The persistent settings `speed` (default `1.0`) maps onto the
`duration_delta` conditioner as `delta = clamp(1/speed − 1, −0.5, +2.0)`; per-call `tts.speed`
still wins over the settings value. Measured on ptts 0.10.0: the sign is right
(faster → shorter) but the conditioner is **soft and saturating** — a `speed: 2.0` reply came out
≈20 % shorter (3.28 s → 2.64 s), not half. Treat it as a nudge, not a clock; `speed: 1.0` sends
no flag at all.

## Engine notes (ptts 0.10.0)

* One `ptts` subprocess per chunk: `ptts [-m checkpoint] [-v voice] --lang <lang>
  --rewrites <rewrites> [-t temp] [--quant q] [-s seed] [--cfg-coef c] [--threads n]
  [--device d] [--voice-catalog c] [--condition duration_delta=x] -o <out.wav> <text>`.
* ptts writes 24 kHz mono int16 WAV only; per the Hermes provider contract the plugin returns
  the `.wav` path and Hermes converts for MP3/Opus delivery.
* `is_available()` is `shutil.which("ptts")` — no subprocess, no network, picker-safe.
* Streaming (`streams_pcm`) is not opted into in v1: per-sentence synthesis covers it.

## Tests

Unit tests mock the subprocess (no live model, no network):

```bash
cd ~/.hermes/plugins/phonon-tts && uv run --with pytest python -m pytest tests/
```

21 tests: settings resolution/precedence, rewrites forwarding, voice resolution, model aliases,
speed→duration mapping, gated-error mapping, catalog parsing, synthesize temp-file handling.
