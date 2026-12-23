"""phonon-tts: local Phonon text-to-speech for Hermes Agent through the `ptts` Python API.

Speech inference is local (weights auto-download to the shared Hugging Face
cache on first use). Opt in per profile with ``tts.provider: phonon``.
"""

from __future__ import annotations


def register(ctx) -> None:
    from .phonon_provider import PhononTTSProvider

    def setting(key, default=None):
        value = ctx.get_config(key, default=default)
        return default if value in (None, "") else value

    ctx.register_tts_provider(PhononTTSProvider(setting))
    from .phonon_cli import make_handler, setup_parser
    ctx.register_cli_command(name="phonon", help="Manage the local Phonon daemon",
        setup_fn=setup_parser, handler_fn=make_handler(setting),
        description="Install/start the always-on phonon daemon used by tts.provider: phonon.")
