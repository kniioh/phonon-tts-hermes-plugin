"""phonon-tts: local Phonon text-to-speech for Hermes Agent through the `ptts` CLI.

Nothing leaves the machine: ptts runs fully local (weights auto-download to the shared
Hugging Face cache on first use). Opt in per profile with ``tts.provider: phonon``.
"""

from __future__ import annotations


def register(ctx) -> None:
    from .phonon_provider import PhononTTSProvider

    def setting(key, default=None):
        value = ctx.get_config(key, default=default)
        return default if value in (None, "") else value

    ctx.register_tts_provider(PhononTTSProvider(setting))
